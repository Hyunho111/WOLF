#!/usr/bin/env python3
"""
Build TensorRT engine from ONNX using TensorRT Python API.

This path avoids dependency on system trtexec binary version and is suitable for
newer GPUs when older trtexec cannot build engines.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def parse_shape(shape_text: str) -> tuple[int, ...]:
    vals = [int(x) for x in shape_text.lower().split("x")]
    if len(vals) == 0:
        raise ValueError(f"invalid shape: {shape_text}")
    return tuple(vals)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--engine", type=str, required=True)
    p.add_argument("--workspace_mib", type=int, default=8192)
    p.add_argument("--fp16", type=int, default=1)
    p.add_argument("--timing_cache", type=str, default="")
    p.add_argument("--min_shape", type=str, default="")
    p.add_argument("--opt_shape", type=str, default="")
    p.add_argument("--max_shape", type=str, default="")
    p.add_argument("--verbose", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()

    import tensorrt as trt

    logger_level = trt.Logger.VERBOSE if int(args.verbose) != 0 else trt.Logger.INFO
    logger = trt.Logger(logger_level)

    onnx_path = str(Path(args.onnx).resolve())
    engine_path = str(Path(args.engine).resolve())
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)

    if not os.path.isfile(onnx_path):
        print(f"[TRT] ERROR: onnx not found: {onnx_path}", file=sys.stderr)
        return 2

    builder = trt.Builder(logger)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)

    # parse_from_file lets TensorRT resolve external-data weight files that sit
    # beside the .onnx (required for >2GiB models such as Metric3D ViT-Giant,
    # whose exporter writes each initializer to a sibling file). Parsing from a
    # bytes buffer loses the directory context and fails with
    # "Failed to open file: <tensor name>". Fall back to buffer parse only if
    # parse_from_file is unavailable.
    if hasattr(parser, "parse_from_file"):
        ok = parser.parse_from_file(str(onnx_path))
    else:
        with open(onnx_path, "rb") as f:
            ok = parser.parse(f.read())
    if not ok:
        print("[TRT] ERROR: failed to parse ONNX", file=sys.stderr)
        for i in range(parser.num_errors):
            print(f"[TRT] parse[{i}] {parser.get_error(i)}", file=sys.stderr)
        return 3

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(args.workspace_mib) * (1 << 20))

    if int(args.fp16) != 0:
        config.set_flag(trt.BuilderFlag.FP16)

    # Optional timing cache
    if args.timing_cache:
        cache_path = str(Path(args.timing_cache).resolve())
        cache_data = b""
        if os.path.isfile(cache_path):
            with open(cache_path, "rb") as f:
                cache_data = f.read()
        timing_cache = config.create_timing_cache(cache_data)
        config.set_timing_cache(timing_cache, False)

    # Add optimization profile only when there are dynamic inputs.
    dynamic_inputs = []
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = tuple(inp.shape)
        if any(int(d) < 0 for d in shape):
            dynamic_inputs.append(inp.name)

    if dynamic_inputs:
        if not (args.min_shape and args.opt_shape and args.max_shape):
            print(
                "[TRT] ERROR: dynamic input detected but min/opt/max shape not provided",
                file=sys.stderr,
            )
            return 4
        min_shape = parse_shape(args.min_shape)
        opt_shape = parse_shape(args.opt_shape)
        max_shape = parse_shape(args.max_shape)
        profile = builder.create_optimization_profile()
        for name in dynamic_inputs:
            profile.set_shape(name, min_shape, opt_shape, max_shape)
            print(f"[TRT] dynamic input {name}: min={min_shape} opt={opt_shape} max={max_shape}")
        config.add_optimization_profile(profile)

    print(f"[TRT] building engine from {onnx_path}")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        print("[TRT] ERROR: build_serialized_network returned None", file=sys.stderr)
        return 5

    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"[TRT] engine saved: {engine_path}")

    # Persist timing cache if requested.
    if args.timing_cache:
        cache_path = str(Path(args.timing_cache).resolve())
        timing_cache = config.get_timing_cache()
        if timing_cache is not None:
            blob = timing_cache.serialize()
            with open(cache_path, "wb") as f:
                f.write(bytes(blob))
            print(f"[TRT] timing cache saved: {cache_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
