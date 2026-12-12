#!/usr/bin/env python3
"""
Export Depth-Anything-3 checkpoint to ONNX for TensorRT build.

Inputs:
  - image: [1,1,3,H,W], float32, ImageNet-normalized

Output:
  - depth: [1,1,H,W]

Note:
  - This exporter targets DA3 metric/mono style depth-only usage in OKVIS workers.
  - Intrinsics are not consumed by this exported path; metric scaling is applied later
    in the worker via focal (depth_m = focal_px * depth / 300 for DA3Metric).
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--metric3d_root", type=str, required=True)
    p.add_argument("--cfg_file", type=str, default="da3metric-large")
    p.add_argument("--ckpt_file", type=str, required=True, help="Verified local checkpoint directory")
    p.add_argument("--output_onnx", type=str, required=True)
    p.add_argument("--input_h", type=int, default=560)
    p.add_argument("--input_w", type=int, default=1280)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--use_legacy_exporter", type=int, default=1)
    return p.parse_args()


class Da3OnnxWrapper(torch.nn.Module):
    def __init__(self, da3_api_model):
        super().__init__()
        # Use the core network object from API model.
        self.core = da3_api_model.model

    def forward(self, image):
        # DINOv2 patch embed requires H,W to be multiples of patch size (14).
        # Pad to nearest valid shape and crop depth back to original H,W.
        h = int(image.shape[-2])
        w = int(image.shape[-1])
        patch = 14
        pad_h = (patch - (h % patch)) % patch
        pad_w = (patch - (w % patch)) % patch

        x = image
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

        out = self.core(x, None, None, [], False, False, "saddle_balanced")
        depth = out["depth"]
        if pad_h > 0 or pad_w > 0:
            depth = depth[..., :h, :w]
        return depth


def main() -> int:
    args = parse_args()

    root = str(args.metric3d_root).strip()
    if root:
        rp = Path(root).expanduser().resolve()
        if rp.exists():
            if str(rp) not in sys.path:
                sys.path.insert(0, str(rp))
            os.chdir(str(rp))

    from depth_anything_3.api import DepthAnything3

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type != "cuda":
        print("[DA3][ONNX] ERROR: CUDA device is required for this exporter path.", file=sys.stderr)
        return 2

    output_onnx = str(Path(args.output_onnx).resolve())
    os.makedirs(os.path.dirname(output_onnx), exist_ok=True)

    model_name = str(args.cfg_file).strip().lower()
    if not model_name.startswith("da3"):
        model_name = "da3metric-large"
    ckpt_spec = str(args.ckpt_file).strip()
    if not ckpt_spec:
        raise ValueError("ckpt_file is empty")

    with contextlib.redirect_stdout(sys.stderr):
        ckpt_path = None
        try:
            ckpt_path = Path(ckpt_spec).expanduser().resolve()
        except Exception:
            ckpt_path = None
        if ckpt_path is not None and ckpt_path.is_dir() and (ckpt_path / 'model.safetensors').is_file() and (ckpt_path / 'config.json').is_file():
            api_model = DepthAnything3.from_pretrained(str(ckpt_path), local_files_only=True)
            source = str(ckpt_path)
        else:
            raise FileNotFoundError('Use a verified local DA3 checkpoint directory; remote fallback is disabled: ' + ckpt_spec)
        api_model = api_model.to(device=device)
        api_model.eval()

    wrapper = Da3OnnxWrapper(api_model).to(device)
    wrapper.eval()

    dummy = torch.randn(1, 1, 3, int(args.input_h), int(args.input_w), device=device, dtype=torch.float32)
    print(
        f"[DA3][ONNX] exporting model={model_name} source={source} -> {output_onnx} "
        f"(H={args.input_h},W={args.input_w},opset={args.opset})",
        file=sys.stderr,
        flush=True,
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            output_onnx,
            input_names=["image"],
            output_names=["depth"],
            opset_version=int(args.opset),
            do_constant_folding=True,
            dynamic_axes=None,
            dynamo=(int(args.use_legacy_exporter) == 0),
        )

    import onnx

    model_onnx = onnx.load(output_onnx)
    try:
        onnx.checker.check_model(model_onnx)
    except ValueError as e:
        if "too large" in str(e).lower():
            onnx.checker.check_model(output_onnx)
        else:
            raise
    print("[DA3][ONNX] export/check done", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
