#!/usr/bin/env python3
"""
Persistent Depth-Anything-3 (DA3) ground-normal worker.

Protocol-compatible with existing Metric3D worker:
  READY ...
  REQ poseId stampNs imgPath roi_x0 roi_y0 roi_x1 roi_y1 fx fy cx cy
  RES poseId stampNs ok nx ny nz mean_conf pixel_count total_ms [raw_map_path]

Notes:
  - Keep stdout protocol-only. Use stderr for logs.
  - To preserve C++ compatibility, this script keeps Metric3D-style argument names.
  - Raw map format follows M3D1:
      header + [H,W:int32] + normal4(float32, [4,H,W]) + depth_z(float32,[H,W]) + depth_conf(float32,[H,W])
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_TRT_LOGGER = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Keep Metric3D argument names for C++ drop-in compatibility.
    p.add_argument("--metric3d_root", type=str, default="")
    p.add_argument("--cfg_file", type=str, default="da3metric-large")
    p.add_argument("--ckpt_file", type=str, default="depth-anything/DA3METRIC-LARGE")
    p.add_argument("--backend", type=str, default="torch", choices=["torch", "trt", "auto"])
    p.add_argument("--trt_engine_file", type=str, default="")
    p.add_argument("--trt_output_name", type=str, default="depth")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--input_h", type=int, default=616)
    p.add_argument("--input_w", type=int, default=1064)

    # Upper depth bound used before DA3 normal reconstruction.
    p.add_argument("--depth_max_m", type=float, default=120.0)

    # DA3-specific.
    p.add_argument("--da3_model_name", type=str, default="da3metric-large")
    p.add_argument("--default_fov_deg", type=float, default=60.0)
    p.add_argument("--da3_process_res", type=int, default=0,
                   help="0: use max(input_h,input_w), else explicit process_res for DA3 inference.")
    p.add_argument("--da3_process_res_method", type=str, default="upper_bound_resize")
    p.add_argument("--model_conf_scale", type=float, default=10.0)
    p.add_argument("--default_depth_conf", type=float, default=1.0)
    return p.parse_args()


def _resolve_path(path_like: str, *, root: str) -> Path:
    p = Path(path_like).expanduser()
    if p.is_absolute():
        return p.resolve()
    if root:
        return (Path(root).resolve() / p).resolve()
    return p.resolve()


def _resolve_backend(args: argparse.Namespace, *, root: str) -> tuple[str, str]:
    backend = str(args.backend).strip().lower()
    trt_engine = ""
    if str(args.trt_engine_file).strip():
        trt_engine = str(_resolve_path(args.trt_engine_file, root=root))
    if backend == "auto":
        backend = "trt" if (trt_engine and Path(trt_engine).is_file()) else "torch"
    if backend == "trt":
        if not trt_engine:
            raise ValueError("backend=trt requires --trt_engine_file")
        if not Path(trt_engine).is_file():
            raise FileNotFoundError(f"trt_engine_file not found: {trt_engine}")
    return backend, trt_engine


class TrtDa3Runner:
    def __init__(self, *, engine_file: str, device, output_name: str):
        import torch
        import tensorrt as trt

        if device.type != "cuda":
            raise RuntimeError("TensorRT backend requires cuda device")
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT backend requested but CUDA is unavailable")

        self._torch = torch
        self._trt = trt
        global _TRT_LOGGER
        if _TRT_LOGGER is None:
            _TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        self._logger = _TRT_LOGGER
        self._runtime = trt.Runtime(self._logger)
        self._stream = torch.cuda.Stream()
        with open(engine_file, "rb") as f:
            blob = f.read()
        self._engine = self._runtime.deserialize_cuda_engine(blob)
        if self._engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_file}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"failed to create TensorRT execution context: {engine_file}")

        self._input_names = []
        self._output_names = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self._input_names.append(name)
            else:
                self._output_names.append(name)
        if len(self._input_names) != 1:
            raise RuntimeError(f"expected 1 input tensor, got {len(self._input_names)}")
        if len(self._output_names) < 1:
            raise RuntimeError("TensorRT engine has no output tensor")

        self._input_name = self._input_names[0]
        if output_name and output_name in self._output_names:
            self._out_name = output_name
        else:
            self._out_name = self._output_names[0]

    def _torch_dtype_from_trt(self, trt_dtype):
        torch = self._torch
        trt = self._trt
        if trt_dtype == trt.float32:
            return torch.float32
        if trt_dtype == trt.float16:
            return torch.float16
        if trt_dtype == trt.int32:
            return torch.int32
        if trt_dtype == trt.int8:
            return torch.int8
        if hasattr(trt, "bool") and trt_dtype == trt.bool:
            return torch.bool
        raise RuntimeError(f"unsupported TensorRT dtype: {trt_dtype}")

    def inference(self, image_5d: np.ndarray) -> np.ndarray:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(image_5d)).to(device="cuda")
        if x.ndim != 5:
            raise RuntimeError(f"input must be [1,1,3,H,W], got {tuple(x.shape)}")
        x = x.contiguous()
        inp_dtype = self._torch_dtype_from_trt(self._engine.get_tensor_dtype(self._input_name))
        if x.dtype != inp_dtype:
            x = x.to(dtype=inp_dtype)
        x_shape = tuple(int(v) for v in x.shape)
        if not self._context.set_input_shape(self._input_name, x_shape):
            raise RuntimeError(f"failed to set input shape: {x_shape}")

        outputs = {}
        for name in self._output_names:
            shape = tuple(int(v) for v in self._context.get_tensor_shape(name))
            dtype = self._torch_dtype_from_trt(self._engine.get_tensor_dtype(name))
            outputs[name] = torch.empty(shape, device="cuda", dtype=dtype)

        self._context.set_tensor_address(self._input_name, int(x.data_ptr()))
        for name, ten in outputs.items():
            self._context.set_tensor_address(name, int(ten.data_ptr()))
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        self._stream.synchronize()
        return outputs[self._out_name].detach().float().cpu().numpy()


def _intrinsics_from_fov(new_fov: float, h: int, w: int) -> np.ndarray:
    f = (max(h, w) / 2.0) / np.tan(np.deg2rad(new_fov / 2.0))
    cx = (w / 2.0) - 0.5
    cy = (h / 2.0) - 0.5
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _depth_to_normals(depth_z: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(depth_z, dtype=np.float32)
    h, w = depth.shape

    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)

    valid = np.isfinite(depth) & (depth > 1e-6)
    x = ((uu - cx) / max(fx, 1e-6)) * depth
    y = ((vv - cy) / max(fy, 1e-6)) * depth
    p = np.stack([x, y, depth], axis=-1).astype(np.float32)  # [H,W,3]

    dpdu = np.zeros_like(p, dtype=np.float32)
    dpdv = np.zeros_like(p, dtype=np.float32)
    dpdu[:, 1:-1, :] = p[:, 2:, :] - p[:, :-2, :]
    dpdu[:, 0, :] = p[:, 1, :] - p[:, 0, :]
    dpdu[:, -1, :] = p[:, -1, :] - p[:, -2, :]
    dpdv[1:-1, :, :] = p[2:, :, :] - p[:-2, :, :]
    dpdv[0, :, :] = p[1, :, :] - p[0, :, :]
    dpdv[-1, :, :] = p[-1, :, :] - p[-2, :, :]

    n = np.cross(dpdu, dpdv)  # [H,W,3]
    nn = np.linalg.norm(n, axis=2, keepdims=True)
    good = (nn[..., 0] > 1e-12) & np.isfinite(nn[..., 0]) & valid
    n[good] = n[good] / nn[good]
    n[~good] = np.array([0.0, -1.0, 0.0], dtype=np.float32)

    # Keep a stable hemisphere for ground-facing usage.
    flip = n[..., 1] > 0.0
    n[flip] *= -1.0
    n = np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0)

    return np.transpose(n, (2, 0, 1)).astype(np.float32), good.astype(np.bool_)


def _dump_raw_maps(
    out_path: str,
    normal3: np.ndarray,  # [3,H,W]
    normal_conf: np.ndarray,  # [H,W]
    depth_z: np.ndarray,  # [H,W]
    depth_conf: np.ndarray,  # [H,W]
) -> Tuple[str, int, int]:
    normal3 = np.asarray(normal3, dtype=np.float32)
    if normal3.ndim != 3 or normal3.shape[0] != 3:
        raise RuntimeError(f"normal3 shape must be [3,H,W], got {normal3.shape}")
    h, w = int(normal3.shape[1]), int(normal3.shape[2])

    normal_conf = np.asarray(normal_conf, dtype=np.float32)
    depth_z = np.asarray(depth_z, dtype=np.float32)
    depth_conf = np.asarray(depth_conf, dtype=np.float32)
    if normal_conf.shape != (h, w):
        raise RuntimeError(f"normal_conf shape mismatch: {normal_conf.shape} vs {(h, w)}")
    if depth_z.shape != (h, w):
        raise RuntimeError(f"depth_z shape mismatch: {depth_z.shape} vs {(h, w)}")
    if depth_conf.shape != (h, w):
        raise RuntimeError(f"depth_conf shape mismatch: {depth_conf.shape} vs {(h, w)}")

    normal4 = np.concatenate([normal3, normal_conf[None, ...]], axis=0).astype(np.float32)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"M3D1")
        np.array([h, w], dtype=np.int32).tofile(f)
        np.ascontiguousarray(normal4).tofile(f)
        np.ascontiguousarray(depth_z).tofile(f)
        np.ascontiguousarray(depth_conf).tofile(f)
    return out_path, h, w


def _load_da3_model(args: argparse.Namespace, device):
    from depth_anything_3.api import DepthAnything3

    cfg_spec = str(args.cfg_file).strip()
    ckpt_spec = str(args.ckpt_file).strip()
    model_name = str(args.da3_model_name).strip().lower()
    if cfg_spec and cfg_spec.lower().startswith("da3"):
        model_name = cfg_spec.lower()

    if not model_name.startswith("da3"):
        model_name = "da3metric-large"

    source_desc = ""
    if ckpt_spec:
        ckpt_path = _resolve_path(ckpt_spec, root=str(args.metric3d_root).strip())
        if ckpt_path.exists():
            # local HF snapshot dir or local exported checkpoint dir.
            model = DepthAnything3.from_pretrained(str(ckpt_path))
            source_desc = str(ckpt_path)
        else:
            # HF repo id, e.g. depth-anything/DA3METRIC-LARGE
            model = DepthAnything3.from_pretrained(ckpt_spec)
            source_desc = ckpt_spec
    else:
        # fallback to local preset with random init is not useful; keep explicit failure.
        raise ValueError("ckpt_file is empty. Expected HF repo id or local pretrained directory.")

    model = model.to(device=device)
    model.eval()
    return model, model_name, source_desc


def main() -> int:
    args = parse_args()

    # Optional source-root injection for local editable tree.
    root = str(args.metric3d_root).strip()
    if root:
        root_p = Path(root).expanduser().resolve()
        if root_p.exists() and str(root_p) not in sys.path:
            sys.path.insert(0, str(root_p))

    import cv2
    import torch

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    backend, trt_engine_file = _resolve_backend(args, root=str(args.metric3d_root).strip())
    model = None
    trt_runner = None
    model_name = str(args.da3_model_name).strip().lower() or "da3metric-large"
    if str(args.cfg_file).strip().lower().startswith("da3"):
        model_name = str(args.cfg_file).strip().lower()
    source_desc = ""
    with contextlib.redirect_stdout(sys.stderr):
        if backend == "torch":
            model, model_name, source_desc = _load_da3_model(args, device)
        else:
            trt_runner = TrtDa3Runner(
                engine_file=trt_engine_file,
                device=device,
                output_name=str(args.trt_output_name).strip(),
            )
            source_desc = trt_engine_file
        print(
            f"[DA3] INFO: backend={backend} model_name={model_name} source={source_desc} device={device.type}",
            file=sys.stderr,
            flush=True,
        )

    print(
        f"READY backend={backend} variant={model_name} device={device.type} "
        f"input_h={int(args.input_h)} input_w={int(args.input_w)}",
        flush=True,
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break

        toks = line.split()
        if toks[0] != "REQ":
            print(f"[DA3] WARN: bad request line: {line}", file=sys.stderr, flush=True)
            continue
        if len(toks) != 12:
            # Close stdout so the C++ reader observes EOF instead of waiting for RES.
            print(f"[DA3] ERROR: expected 12 request tokens, got {len(toks)}", file=sys.stderr, flush=True)
            return 1

        pose_id = int(toks[1])
        stamp_ns = int(toks[2])
        img_path = toks[3]
        roi_x0 = float(toks[4])
        roi_y0 = float(toks[5])
        roi_x1 = float(toks[6])
        roi_y1 = float(toks[7])

        fx = float(toks[8])
        fy = float(toks[9])
        cx = float(toks[10])
        cy = float(toks[11])

        ok = 0
        n = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        mean_conf = 0.0
        pixel_count = 0
        raw_map_path = ""
        infer_ms = 0.0
        post_ms = 0.0
        total_ms = 0.0

        try:
            bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"cv2.imread failed: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])

            if fx > 1e-6 and fy > 1e-6:
                k_in = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
            else:
                k_in = _intrinsics_from_fov(float(args.default_fov_deg), orig_h, orig_w)

            if backend == "torch":
                process_res = int(args.da3_process_res) if int(args.da3_process_res) > 0 else max(
                    int(args.input_h), int(args.input_w), 14
                )
                process_method = str(args.da3_process_res_method).strip() or "upper_bound_resize"
                t0 = time.perf_counter()
                # DA3 prints progress/info logs; keep protocol stdout clean.
                with contextlib.redirect_stdout(sys.stderr):
                    pred = model.inference(
                        [rgb],
                        intrinsics=np.asarray([k_in], dtype=np.float32),
                        process_res=process_res,
                        process_res_method=process_method,
                        export_dir=None,
                        export_format="mini_npz",
                        export_kwargs={},
                        align_to_input_ext_scale=True,
                        use_ray_pose=False,
                        ref_view_strategy="saddle_balanced",
                        infer_gs=False,
                    )
                t1 = time.perf_counter()
                infer_ms = (t1 - t0) * 1000.0

                depth_raw = np.asarray(pred.depth[0], dtype=np.float32)  # [H,W], DA3 native scale
                h, w = int(depth_raw.shape[0]), int(depth_raw.shape[1])
                if h <= 0 or w <= 0:
                    raise RuntimeError(f"invalid_depth_shape: {depth_raw.shape}")

                if pred.intrinsics is not None and len(pred.intrinsics) >= 1:
                    k_out = np.asarray(pred.intrinsics[0], dtype=np.float32)
                else:
                    sx = float(w) / float(max(orig_w, 1))
                    sy = float(h) / float(max(orig_h, 1))
                    k_out = np.array(
                        [[k_in[0, 0] * sx, 0.0, k_in[0, 2] * sx],
                         [0.0, k_in[1, 1] * sy, k_in[1, 2] * sy],
                         [0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    )
            else:
                net_h = int(args.input_h)
                net_w = int(args.input_w)
                if net_h <= 0 or net_w <= 0:
                    raise RuntimeError("input_h/input_w must be positive for trt backend")
                rgb_net = cv2.resize(rgb, (net_w, net_h), interpolation=cv2.INTER_LINEAR)
                img_np = (rgb_net.astype(np.float32) / 255.0).transpose(2, 0, 1)
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
                img_np = (img_np - mean) / std
                img_5d = img_np[None, None, ...]  # [1,1,3,H,W]

                t0 = time.perf_counter()
                out_np = trt_runner.inference(img_5d)
                t1 = time.perf_counter()
                infer_ms = (t1 - t0) * 1000.0
                if out_np.ndim == 4:
                    depth_raw = np.asarray(out_np[0, 0], dtype=np.float32)
                elif out_np.ndim == 3:
                    depth_raw = np.asarray(out_np[0], dtype=np.float32)
                elif out_np.ndim == 2:
                    depth_raw = np.asarray(out_np, dtype=np.float32)
                else:
                    raise RuntimeError(f"unexpected trt output shape: {out_np.shape}")
                h, w = int(depth_raw.shape[0]), int(depth_raw.shape[1])
                sx = float(w) / float(max(orig_w, 1))
                sy = float(h) / float(max(orig_h, 1))
                if fx > 1e-6 and fy > 1e-6:
                    k_out = np.array(
                        [[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    )
                else:
                    k_out = _intrinsics_from_fov(float(args.default_fov_deg), h, w)

            focal_px = float(0.5 * (k_out[0, 0] + k_out[1, 1]))
            model_id_l = (str(args.ckpt_file).strip() + " " + model_name).lower()
            if "da3metric" in model_id_l:
                depth_m = depth_raw * (focal_px / 300.0)
            else:
                depth_m = depth_raw

            depth_m = np.asarray(depth_m, dtype=np.float32)
            depth_m = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
            depth_m = np.clip(depth_m, 0.0, float(args.depth_max_m))

            conf_raw = None
            if backend == "torch" and pred.conf is not None and len(pred.conf) >= 1:
                conf_raw = np.asarray(pred.conf[0], dtype=np.float32)
                if conf_raw.shape != (h, w):
                    conf_raw = None

            if conf_raw is not None:
                depth_conf = np.clip(conf_raw * float(args.model_conf_scale), 1e-6, 1e6).astype(np.float32)
            else:
                depth_conf = np.full((h, w), float(args.default_depth_conf), dtype=np.float32)

            normal3, good_normal = _depth_to_normals(
                depth_m,
                fx=float(k_out[0, 0]),
                fy=float(k_out[1, 1]),
                cx=float(k_out[0, 2]),
                cy=float(k_out[1, 2]),
            )

            normal_conf = depth_conf.copy()
            normal_conf[~good_normal] = 0.0
            depth_conf[~np.isfinite(depth_m) | (depth_m <= 0.0)] = 0.0

            t2 = time.perf_counter()
            raw_map_path = os.path.splitext(img_path)[0] + ".m3d.bin"
            _dump_raw_maps(raw_map_path, normal3, normal_conf, depth_m, depth_conf)

            x0 = int(np.clip(roi_x0, 0.0, 1.0) * w)
            x1 = int(np.clip(roi_x1, 0.0, 1.0) * w)
            y0 = int(np.clip(roi_y0, 0.0, 1.0) * h)
            y1 = int(np.clip(roi_y1, 0.0, 1.0) * h)
            x0 = max(0, min(w, x0))
            x1 = max(0, min(w, x1))
            y0 = max(0, min(h, y0))
            y1 = max(0, min(h, y1))
            if not (x0 < x1 and y0 < y1):
                raise RuntimeError("empty_roi")

            xc = max(0, min(w - 1, int(0.5 * (x0 + x1))))
            yc = max(0, min(h - 1, int(0.5 * (y0 + y1))))
            n = normal3[:, yc, xc].astype(np.float64)
            nn = float(np.linalg.norm(n))
            if nn < 1e-12 or not np.isfinite(nn):
                raise RuntimeError("degenerate_center_normal")
            n /= nn
            if n[1] > 0.0:
                n = -n

            roi_conf = normal_conf[y0:y1, x0:x1]
            mean_conf = float(np.mean(roi_conf)) if roi_conf.size > 0 else 0.0
            pixel_count = int((x1 - x0) * (y1 - y0))

            t3 = time.perf_counter()
            post_ms = (t3 - t2) * 1000.0
            total_ms = infer_ms + post_ms
            ok = 1
        except Exception as e:
            ok = 0
            if raw_map_path:
                try:
                    if os.path.exists(raw_map_path):
                        os.remove(raw_map_path)
                except Exception:
                    pass
                raw_map_path = ""
            print(f"[DA3] ERROR: {e}", file=sys.stderr, flush=True)

        if raw_map_path:
            out = (
                f"RES {pose_id} {stamp_ns} {ok} "
                f"{n[0]:.12g} {n[1]:.12g} {n[2]:.12g} "
                f"{mean_conf:.6g} {pixel_count:d} "
                f"{total_ms:.6g} "
                f"{raw_map_path}"
            )
        else:
            out = (
                f"RES {pose_id} {stamp_ns} {ok} "
                f"{n[0]:.12g} {n[1]:.12g} {n[2]:.12g} "
                f"{mean_conf:.6g} {pixel_count:d} "
                f"{total_ms:.6g}"
            )
        print(out, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
