#!/usr/bin/env python3
"""
Export Metric3D checkpoint to ONNX for TensorRT build.

This exporter targets the same model path used by the OKVIS Metric3D worker:
  input  : image [1,3,H,W] (float32, already preprocessed/padded exactly as worker)
  outputs:
    - prediction_normal [1,4,H,W]
    - prediction_depth  [1,1,H,W]
    - prediction_conf   [1,1,H,W]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--metric3d_root", type=str, required=True)
    p.add_argument("--cfg_file", type=str, required=True)
    p.add_argument("--ckpt_file", type=str, required=True)
    p.add_argument("--output_onnx", type=str, required=True)
    p.add_argument("--input_h", type=int, default=616)
    p.add_argument("--input_w", type=int, default=1064)
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--modify_vit_sampling", type=int, default=1)
    p.add_argument("--normalize_input_inside_model", type=int, default=0)
    p.add_argument("--use_legacy_exporter", type=int, default=1)
    return p.parse_args()


def _resolve_path(path_like: str, *, metric3d_root: str) -> str:
    p = Path(path_like).expanduser()
    if p.is_absolute():
        return str(p.resolve())
    return str((Path(metric3d_root).resolve() / p).resolve())


def _update_vit_sampling(meta_arch):
    """
    For ViT on some TensorRT versions, bicubic interpolation in position encoding
    can be problematic. Switch to bilinear to improve TRT compatibility.
    """
    import math
    import torch.nn as nn

    def interpolate_pos_encoding_bilinear(self, x, w, h):
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos_embed = self.pos_embed.float()
        class_pos_embed = pos_embed[:, 0]
        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w // self.patch_size
        h0 = h // self.patch_size
        w0, h0 = w0 + self.interpolate_offset, h0 + self.interpolate_offset

        sqrt_N = math.sqrt(N)
        sx, sy = float(w0) / sqrt_N, float(h0) / sqrt_N
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(sqrt_N), int(sqrt_N), dim).permute(0, 3, 1, 2),
            scale_factor=(sx, sy),
            mode="bilinear",
            antialias=self.interpolate_antialias,
        )

        assert int(w0) == patch_pos_embed.shape[-2]
        assert int(h0) == patch_pos_embed.shape[-1]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    meta_arch.depth_model.encoder.interpolate_pos_encoding = (
        interpolate_pos_encoding_bilinear.__get__(
            meta_arch.depth_model.encoder, meta_arch.depth_model.encoder.__class__
        )
    )


class Metric3DOnnxWrapper(torch.nn.Module):
    def __init__(self, meta_arch, normalize_inside_model: bool):
        super().__init__()
        self.meta_arch = meta_arch
        self.normalize_inside_model = normalize_inside_model
        if normalize_inside_model:
            self.register_buffer(
                "rgb_mean",
                torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "rgb_std",
                torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).view(1, 3, 1, 1),
            )

    def forward(self, image):
        x = image
        if self.normalize_inside_model:
            x = (x - self.rgb_mean) / self.rgb_std
        pred_depth, pred_conf, out = self.meta_arch.inference({"input": x})
        pred_normal = out["prediction_normal"]
        # Keep explicit names for consistency even if model internals change.
        pred_depth = out.get("prediction", pred_depth)
        pred_conf = out.get("confidence", pred_conf)
        return pred_normal, pred_depth, pred_conf


def main() -> int:
    args = parse_args()

    metric3d_root = str(Path(args.metric3d_root).resolve())
    os.chdir(metric3d_root)
    if metric3d_root not in sys.path:
        sys.path.insert(0, metric3d_root)

    try:
        from mmcv.utils import Config
    except Exception:
        from mmengine import Config
    from mono.model.monodepth_model import get_configured_monodepth_model

    cfg_file = _resolve_path(args.cfg_file, metric3d_root=metric3d_root)
    ckpt_file = _resolve_path(args.ckpt_file, metric3d_root=metric3d_root)
    output_onnx = str(Path(args.output_onnx).resolve())
    os.makedirs(os.path.dirname(output_onnx), exist_ok=True)

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type != "cuda":
        print("[Metric3D][ONNX] ERROR: CUDA device is required for this exporter path.", file=sys.stderr)
        return 2

    print(
        f"[Metric3D][ONNX] loading cfg={cfg_file} ckpt={ckpt_file} device={device}",
        file=sys.stderr,
        flush=True,
    )
    cfg = Config.fromfile(cfg_file)
    cfg.distributed = False
    base_model = get_configured_monodepth_model(cfg)
    dp_model = torch.nn.DataParallel(base_model).to(device)
    checkpoint = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    loaded = dp_model.module.load_state_dict(checkpoint['model_state_dict'], strict=False)
    load_report = {'missing_keys': list(loaded.missing_keys), 'unexpected_keys': list(loaded.unexpected_keys)}
    # The pinned Metric3D inference calls encoder(input) with masks=None.
    # Its training-only mask token is absent from the official small checkpoint.
    allowed_missing = {'depth_model.encoder.mask_token'}
    load_report['unused_mask_token_keys'] = sorted(set(loaded.missing_keys) & allowed_missing)
    Path(output_onnx + '.checkpoint.json').write_text(json.dumps(load_report, indent=2) + '\n')
    del checkpoint
    if set(loaded.missing_keys) - allowed_missing or loaded.unexpected_keys:
        raise RuntimeError('Checkpoint does not exactly match the selected model: ' + json.dumps(load_report))
    model = dp_model.module
    model.eval()

    if int(args.modify_vit_sampling) != 0 and "vit" in os.path.basename(cfg_file).lower():
        with contextlib.suppress(Exception):
            _update_vit_sampling(model)

    wrapper = Metric3DOnnxWrapper(
        model, normalize_inside_model=(int(args.normalize_input_inside_model) != 0)
    ).to(device)
    wrapper.eval()

    dummy = torch.randn(1, 3, int(args.input_h), int(args.input_w), device=device, dtype=torch.float32)
    print(
        f"[Metric3D][ONNX] exporting -> {output_onnx} (H={args.input_h}, W={args.input_w}, opset={args.opset})",
        file=sys.stderr,
        flush=True,
    )
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy,),
            output_onnx,
            input_names=["image"],
            output_names=["prediction_normal", "prediction_depth", "prediction_conf"],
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
        # For very large models (>2GiB), checker requires file path mode.
        if "too large" in str(e).lower():
            onnx.checker.check_model(output_onnx)
        else:
            raise
    print("[Metric3D][ONNX] export/check done", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
