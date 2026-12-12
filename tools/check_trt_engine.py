#!/usr/bin/env python3
"""Load an engine with the production worker and execute one finite-output probe."""
import argparse
import json
from pathlib import Path


def check(model, engine):
    import numpy as np
    import torch
    import tensorrt as trt
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    device = torch.device('cuda')
    if model.startswith('metric3d-'):
        from metric3d_ground_normal_worker import TrtMetric3DRunner
        runner = TrtMetric3DRunner(engine_file=str(engine), device=device)
        outputs = runner.inference(torch.zeros((1, 3, 616, 1064), device=device))
        if set(outputs) != {'prediction_normal', 'prediction_depth', 'prediction_conf'}:
            raise RuntimeError('Unexpected Metric3D engine outputs: ' + str(list(outputs)))
        expected_hw = (616, 1064)
    else:
        from depth_anything3_ground_normal_worker import TrtDa3Runner
        runner = TrtDa3Runner(engine_file=str(engine), device=device, output_name='depth')
        outputs = {'depth': torch.from_numpy(runner.inference(np.zeros((1, 1, 3, 560, 1280), dtype=np.float32)))}
        expected_hw = (560, 1280)
    shapes = {}
    for name, tensor in outputs.items():
        if tuple(tensor.shape[-2:]) != expected_hw or not torch.isfinite(tensor).all().item():
            raise RuntimeError('Invalid shape or nonfinite output: ' + name)
        shapes[name] = list(tensor.shape)
    return {'model': model, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
            'tensorrt': trt.__version__, 'shapes': shapes, 'finite_outputs': True,
            'scope': 'One zero-input inference using the production worker runner, not accuracy validation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['metric3d-small', 'metric3d-large', 'metric3d-giant2', 'da3-large'])
    parser.add_argument('--engine', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = check(args.model, args.engine)
    text = json.dumps(result, indent=2) + '\n'
    if args.report:
        with args.report.open('x') as stream:
            stream.write(text)
    print(text)


if __name__ == '__main__':
    main()
