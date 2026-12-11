#!/usr/bin/env python3
"""
Persistent Metric3D ground-normal worker.
Uses a line-based stdin/stdout protocol.

Protocol (stdin/stdout):
  - Ready:
      READY variant=<name> device=<cpu|cuda> input_h=<H> input_w=<W>
  - Request:
      REQ poseId stampNs imgPath roi_x0 roi_y0 roi_x1 roi_y1 fx fy cx cy
    where roi_* are ratios in [0,1] in the Metric3D input resolution (after preprocessing).
  - Response:
      RES poseId stampNs ok nx ny nz mean_conf pixel_count total_ms raw_map_path

Notes:
  - This script is expected to run inside an environment where Metric3D is importable.
  - It keeps stdout clean for the protocol; all logs go to stderr.
  - This worker performs inference only. All patch/hard-gate/uncertainty/delta_s computation runs in C++.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # How to import Metric3D
    p.add_argument("--metric3d_root", type=str, default="", help="If set, chdir here before importing Metric3D.")

    # Model
    p.add_argument("--cfg_file", type=str, default="mono/configs/HourglassDecoder/vit.raft5.small.py")
    p.add_argument("--ckpt_file", type=str, default="weight/metric_depth_vit_small_800k.pth")
    p.add_argument(
        "--backend",
        type=str,
        default="torch",
        choices=["torch", "trt", "auto"],
        help="Inference backend. auto: use trt if --trt_engine_file exists, else torch.",
    )
    p.add_argument("--trt_engine_file", type=str, default="")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--input_h", type=int, default=616)
    p.add_argument("--input_w", type=int, default=1064)

    p.add_argument("--canonical_focal", type=float, default=1000.0)
    # Shared launcher argument: consumed by DA3 depth clipping, not Metric3D.
    p.add_argument("--depth_max_m", type=float, default=120.0)
    return p.parse_args()


def _lazy_imports_torch():
    import cv2  # noqa: F401
    import torch  # noqa: F401
    try:
        from mmcv.utils import Config  # noqa: F401
    except Exception:
        from mmengine import Config  # noqa: F401
    from mono.model.monodepth_model import get_configured_monodepth_model  # noqa: F401
    from mono.utils.running import load_ckpt  # noqa: F401
    return True


def _infer_variant_from_path(path_like: str) -> str:
    name = Path(path_like).name.lower()
    if "giant2" in name:
        return "giant2"
    if "large" in name:
        return "large"
    if "small" in name:
        return "small"
    return ""


def _cfg_from_variant(variant: str) -> str:
    return f"mono/configs/HourglassDecoder/vit.raft5.{variant}.py"


def _resolve_path(path_like: str, *, metric3d_root: str) -> Path:
    p = Path(path_like).expanduser()
    if p.is_absolute():
        return p.resolve()
    if metric3d_root.strip():
        return (Path(metric3d_root).resolve() / p).resolve()
    return p.resolve()


def resolve_model_files(args: argparse.Namespace, *, metric3d_root: str) -> tuple[str, str, str]:
    ckpt_raw = str(args.ckpt_file).strip()
    cfg_raw = str(args.cfg_file).strip()
    if not ckpt_raw:
        raise ValueError("ckpt_file is empty")

    # Infer from checkpoint first, then configuration, preserving the default selection.
    variant = _infer_variant_from_path(ckpt_raw) or _infer_variant_from_path(cfg_raw)

    cfg_variant = _infer_variant_from_path(cfg_raw)
    if variant:
        auto_cfg = _cfg_from_variant(variant)
        if not cfg_raw:
            cfg_raw = auto_cfg
            print(f"[Metric3D] INFO: cfg_file is empty, auto-selected {cfg_raw}", file=sys.stderr, flush=True)
        elif cfg_variant and cfg_variant != variant:
            print(
                f"[Metric3D] WARN: cfg/ckpt variant mismatch "
                f"(cfg={cfg_variant}, chosen={variant}); overriding cfg_file to {auto_cfg}",
                file=sys.stderr,
                flush=True,
            )
            cfg_raw = auto_cfg

    if not cfg_raw:
        raise ValueError("cfg_file is empty and model variant could not be inferred")

    cfg_path = _resolve_path(cfg_raw, metric3d_root=metric3d_root)
    ckpt_path = _resolve_path(ckpt_raw, metric3d_root=metric3d_root)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"cfg_file not found: {cfg_path}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ckpt_file not found: {ckpt_path}")

    chosen_variant = variant or _infer_variant_from_path(str(cfg_path)) or "unknown"
    return str(cfg_path), str(ckpt_path), chosen_variant


def resolve_backend(args: argparse.Namespace, *, metric3d_root: str) -> tuple[str, str]:
    backend = str(args.backend).strip().lower()
    trt_engine_raw = str(args.trt_engine_file).strip()
    trt_engine_path = ""
    if trt_engine_raw:
        trt_engine_path = str(_resolve_path(trt_engine_raw, metric3d_root=metric3d_root))

    if backend == "auto":
        backend = "trt" if (trt_engine_path and Path(trt_engine_path).is_file()) else "torch"

    if backend == "trt":
        if not trt_engine_path:
            raise ValueError("backend=trt requires --trt_engine_file")
        if not Path(trt_engine_path).is_file():
            raise FileNotFoundError(f"trt_engine_file not found: {trt_engine_path}")

    return backend, trt_engine_path


class TorchMetric3DRunner:
    def __init__(self, *, cfg_file: str, ckpt_file: str, device):
        import torch
        try:
            from mmcv.utils import Config
        except Exception:
            from mmengine import Config
        from mono.model.monodepth_model import get_configured_monodepth_model
        from mono.utils.running import load_ckpt

        cfg = Config.fromfile(cfg_file)
        cfg.distributed = False
        base_model = get_configured_monodepth_model(cfg)
        if device.type == "cuda":
            dp_model = torch.nn.DataParallel(base_model).to(device)
        else:
            dp_model = torch.nn.DataParallel(base_model)
        dp_model, _, _, _ = load_ckpt(ckpt_file, dp_model, strict_match=False)
        self.model = dp_model.module
        self.model.eval()

    def inference(self, rgb_t):
        import torch
        with torch.no_grad():
            _, _, output_dict = self.model.inference({"input": rgb_t})
        return output_dict


class TrtMetric3DRunner:
    def __init__(self, *, engine_file: str, device):
        import torch
        import tensorrt as trt

        if device.type != "cuda":
            raise RuntimeError("TensorRT backend requires cuda device")
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT backend requested but CUDA is unavailable")

        self._trt = trt
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)

        with open(engine_file, "rb") as f:
            engine_blob = f.read()
        self._engine = self._runtime.deserialize_cuda_engine(engine_blob)
        if self._engine is None:
            raise RuntimeError(f"failed to deserialize TensorRT engine: {engine_file}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f"failed to create TensorRT execution context: {engine_file}")

        input_names = []
        output_names = []
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                input_names.append(name)
            else:
                output_names.append(name)
        if len(input_names) != 1:
            raise RuntimeError(f"expected 1 input tensor, got {len(input_names)}")
        self._input_name = input_names[0]
        self._output_names = output_names

    def _torch_dtype_from_trt(self, trt_dtype):
        import torch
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

    def inference(self, rgb_t):
        import torch

        x = rgb_t
        if x.device.type != "cuda":
            x = x.to(device="cuda")
        if not x.is_contiguous():
            x = x.contiguous()

        input_dtype = self._torch_dtype_from_trt(self._engine.get_tensor_dtype(self._input_name))
        if x.dtype != input_dtype:
            x = x.to(dtype=input_dtype)

        input_shape = tuple(int(v) for v in x.shape)
        if not self._context.set_input_shape(self._input_name, input_shape):
            raise RuntimeError(f"failed to set input shape: {input_shape}")

        io_tensors = {self._input_name: x}
        for name in self._output_names:
            out_shape = tuple(int(v) for v in self._context.get_tensor_shape(name))
            if any(v < 0 for v in out_shape):
                raise RuntimeError(f"dynamic output shape unresolved for tensor: {name}")
            out_dtype = self._torch_dtype_from_trt(self._engine.get_tensor_dtype(name))
            io_tensors[name] = torch.empty(out_shape, device=x.device, dtype=out_dtype)

        for name, tensor in io_tensors.items():
            self._context.set_tensor_address(name, int(tensor.data_ptr()))

        stream = torch.cuda.current_stream(x.device)
        ok = self._context.execute_async_v3(stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        stream.synchronize()

        return {name: io_tensors[name] for name in self._output_names}


def preprocess_to_metric3d_input(rgb_origin: np.ndarray, input_size_hw: tuple[int, int], device):
    """
    rgb_origin: HxWx3 RGB uint8
    returns: torch tensor [1,3,H,W] on device, normalized as Metric3D expects.
    (ported from the original normal-preprocessing experiment)
    """
    import cv2
    import torch

    input_h, input_w = input_size_hw
    h0, w0 = rgb_origin.shape[:2]

    scale = min(input_h / h0, input_w / w0)
    rgb = cv2.resize(rgb_origin, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR)

    padding_val = [123.675, 116.28, 103.53]
    h, w = rgb.shape[:2]
    pad_h = input_h - h
    pad_w = input_w - w
    pad_h_half = pad_h // 2
    pad_w_half = pad_w // 2
    rgb = cv2.copyMakeBorder(
        rgb,
        pad_h_half,
        pad_h - pad_h_half,
        pad_w_half,
        pad_w - pad_w_half,
        cv2.BORDER_CONSTANT,
        value=padding_val,
    )

    mean = torch.tensor([123.675, 116.28, 103.53], device=device, dtype=torch.float32)[:, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device, dtype=torch.float32)[:, None, None]

    rgb_t = torch.from_numpy(rgb.transpose((2, 0, 1))).to(device=device, dtype=torch.float32)
    rgb_t = (rgb_t - mean) / std
    return rgb_t[None]  # [1,3,H,W]


def _extract_depth_and_conf(output_dict: dict) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    def _as_map(arr):
        if arr is None:
            return None
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        arr = np.asarray(arr)
        if arr.ndim == 4:
            # [B,C,H,W]
            if arr.shape[0] >= 1 and arr.shape[1] >= 1:
                return arr[0, 0].astype(np.float32)
        if arr.ndim == 3:
            if arr.shape[0] == 1:
                return arr[0].astype(np.float32)
            if arr.shape[2] == 1:
                return arr[:, :, 0].astype(np.float32)
        if arr.ndim == 2:
            return arr.astype(np.float32)
        return None

    depth = None
    for key in (
        "prediction_depth",
        "prediction",
        "pred_depth",
        "depth",
        "metric_depth",
        "pred_depth_map",
    ):
        if key in output_dict:
            depth = _as_map(output_dict[key])
            if depth is not None:
                break

    depth_conf = None
    for key in (
        "prediction_conf",
        "prediction_depth_confidence",
        "prediction_confidence",
        "depth_confidence",
        "confidence",
        "prediction_uncertainty",
        "depth_uncertainty",
        "uncertainty",
    ):
        if key in output_dict:
            depth_conf = _as_map(output_dict[key])
            if depth_conf is not None:
                break
    return depth, depth_conf




def _dump_raw_maps(
    out_path: str,
    prediction_normal: np.ndarray,
    prediction_depth_z: np.ndarray,
    prediction_depth_conf: Optional[np.ndarray],
) -> Tuple[str, int, int]:
    normal = np.asarray(prediction_normal, dtype=np.float32)
    if normal.ndim == 4:
        normal = normal[0]
    if normal.ndim != 3 or normal.shape[0] != 4:
        raise RuntimeError("prediction_normal must be [1,4,H,W] or [4,H,W]")
    h, w = int(normal.shape[1]), int(normal.shape[2])

    depth_z = np.asarray(prediction_depth_z, dtype=np.float32)
    if depth_z.shape != (h, w):
        raise RuntimeError(f"depth shape mismatch: {depth_z.shape} vs {(h, w)}")
    if prediction_depth_conf is None:
        depth_conf = np.full((h, w), 1.0, dtype=np.float32)
    else:
        depth_conf = np.asarray(prediction_depth_conf, dtype=np.float32)
        if depth_conf.shape != (h, w):
            depth_conf = np.full((h, w), 1.0, dtype=np.float32)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"M3D1")
        np.array([h, w], dtype=np.int32).tofile(f)
        np.ascontiguousarray(normal).tofile(f)
        np.ascontiguousarray(depth_z).tofile(f)
        np.ascontiguousarray(depth_conf).tofile(f)
    return out_path, h, w


def main() -> int:
    args = parse_args()

    os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")

    metric3d_root = ""
    if args.metric3d_root.strip():
        try:
            metric3d_root = str(Path(args.metric3d_root).resolve())
            # Running as a script sets sys.path[0] to script dir, not CWD.
            if metric3d_root not in sys.path:
                sys.path.insert(0, metric3d_root)
        except Exception as e:
            print(f"[Metric3D] WARN: failed to resolve metric3d_root: {e}", file=sys.stderr, flush=True)

    import cv2
    import torch

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    backend, trt_engine_file = resolve_backend(args, metric3d_root=metric3d_root)
    chosen_variant = "unknown"
    runner = None

    with contextlib.redirect_stdout(sys.stderr):
        if backend == "torch":
            if metric3d_root:
                try:
                    os.chdir(metric3d_root)
                except Exception as e:
                    print(f"[Metric3D] WARN: failed to chdir metric3d_root: {e}", file=sys.stderr, flush=True)
            _lazy_imports_torch()
            cfg_file, ckpt_file, chosen_variant = resolve_model_files(args, metric3d_root=metric3d_root)
            print(
                f"[Metric3D] INFO: backend=torch, variant={chosen_variant}, cfg={cfg_file}, ckpt={ckpt_file}",
                file=sys.stderr,
                flush=True,
            )
            runner = TorchMetric3DRunner(cfg_file=cfg_file, ckpt_file=ckpt_file, device=device)
        else:
            chosen_variant = _infer_variant_from_path(trt_engine_file) or "unknown"
            print(
                f"[Metric3D] INFO: backend=trt, variant={chosen_variant}, engine={trt_engine_file}",
                file=sys.stderr,
                flush=True,
            )
            runner = TrtMetric3DRunner(engine_file=trt_engine_file, device=device)

    input_size_hw = (int(args.input_h), int(args.input_w))
    print(
        f"READY backend={backend} variant={chosen_variant} device={device.type} "
        f"input_h={input_size_hw[0]} input_w={input_size_hw[1]}",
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
            print(f"[Metric3D] WARN: bad request line: {line}", file=sys.stderr, flush=True)
            continue
        if len(toks) != 12:
            # Close stdout so the C++ reader observes EOF instead of waiting for RES.
            print(f"[Metric3D] ERROR: expected 12 request tokens, got {len(toks)}", file=sys.stderr, flush=True)
            return 1

        pose_id = int(toks[1])
        stamp_ns = int(toks[2])
        img_path = toks[3]
        roi_x0 = float(toks[4])
        roi_y0 = float(toks[5])
        roi_x1 = float(toks[6])
        roi_y1 = float(toks[7])

        # Shared request carries all four intrinsics; Metric3D uses fx for metric scale.
        try:
            req_fx = float(toks[8])
        except ValueError:
            req_fx = 0.0

        ok = 0
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        mean_conf = 0.0
        pixel_count = 0
        raw_map_path = ""
        infer_ms = 0.0
        post_ms = 0.0
        total_ms = 0.0

        try:
            bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("cv2.imread failed")
            rgb_origin = bgr[:, :, ::-1]

            rgb_t = preprocess_to_metric3d_input(rgb_origin, input_size_hw=input_size_hw, device=device)

            t0 = time.perf_counter()
            output_dict = runner.inference(rgb_t)
            t1 = time.perf_counter()
            infer_ms = (t1 - t0) * 1000.0

            pred_normal = output_dict.get("prediction_normal", None)
            if pred_normal is None:
                raise RuntimeError("missing_normal_prediction")
            if hasattr(pred_normal, "detach"):
                pred_normal = pred_normal.detach().cpu().numpy()
            pred_normal = np.asarray(pred_normal, dtype=np.float32)
            if pred_normal.ndim == 3:
                pred_normal = pred_normal[None]
            if pred_normal.ndim != 4 or pred_normal.shape[1] < 4:
                raise RuntimeError(f"unexpected normal shape: {pred_normal.shape}")
            pred_normal_out = np.array(pred_normal, copy=True)
            pred_depth_z, pred_depth_conf = _extract_depth_and_conf(output_dict)
            if pred_depth_z is None:
                raise RuntimeError("missing_depth_prediction")
            if req_fx > 1.0:
                # canonical camera space -> real metric (official post-processing step)
                pred_depth_z = pred_depth_z * (req_fx / float(args.canonical_focal))

            t2 = time.perf_counter()
            raw_map_path = os.path.splitext(img_path)[0] + ".m3d.bin"
            _dump_raw_maps(
                raw_map_path,
                pred_normal_out,
                pred_depth_z,
                pred_depth_conf,
            )

            normal_map = np.asarray(pred_normal_out[0], dtype=np.float64)
            _, h, w = normal_map.shape
            x0 = int(np.clip(roi_x0, 0.0, 1.0) * w)
            x1 = int(np.clip(roi_x1, 0.0, 1.0) * w)
            y0 = int(np.clip(roi_y0, 0.0, 1.0) * h)
            y1 = int(np.clip(roi_y1, 0.0, 1.0) * h)
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise RuntimeError("empty_roi")
            xc = int(0.5 * (x0 + x1))
            yc = int(0.5 * (y0 + y1))
            xc = max(0, min(w - 1, xc))
            yc = max(0, min(h - 1, yc))
            n = normal_map[:3, yc, xc]
            nn = float(np.linalg.norm(n))
            if nn < 1e-12:
                raise RuntimeError("degenerate_center_normal")
            n = n / nn
            if n[1] > 0.0:
                n = -n
            mean_conf = float(np.mean(normal_map[3, y0:y1, x0:x1]))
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
            print(f"[Metric3D] ERROR: {e}", file=sys.stderr, flush=True)

        out = (
            f"RES {pose_id} {stamp_ns} {ok} "
            f"{n[0]:.12g} {n[1]:.12g} {n[2]:.12g} "
            f"{mean_conf:.6g} {pixel_count:d} "
            f"{total_ms:.6g} "
            f"{raw_map_path}"
        )
        print(out, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
