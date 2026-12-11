#!/usr/bin/env python3
"""Run a WOLF preset in Docker with read-only inputs and host-owned results."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
from wolf_config import ConfigCatalog


def mount_path(value):
    path = Path(value).expanduser().absolute()
    if ',' in str(path) or any(ord(ch) < 32 for ch in str(path)):
        raise ValueError('Mount paths cannot contain commas or control characters')
    return path


def main():
    catalog = ConfigCatalog(REPO / 'config/wolf')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='wolf:local')
    parser.add_argument('--list-presets', action='store_true')
    parser.add_argument('--preset', choices=sorted(catalog.presets))
    parser.add_argument('--dataset')
    parser.add_argument('--output', help='New output directory; its parent must exist')
    parser.add_argument('--model-root')
    parser.add_argument('--engine-dir')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Validate inside the image; write nothing')
    mode.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if not args.image or args.image.startswith('-') or any(ch.isspace() for ch in args.image):
        parser.error('Invalid image name')
    if args.list_presets:
        for name, spec in sorted(catalog.presets.items()):
            print(f"{name}: {spec['dataset']}; {spec['model'] or 'no model worker'}")
        return 0
    if not all((args.preset, args.dataset, args.output)):
        parser.error('--preset, --dataset and --output are required')
    dataset, output = map(mount_path, (args.dataset, args.output))
    if not (dataset / 'cam0/data.csv').is_file():
        raise ValueError(f'Missing prepared dataset: {dataset / "cam0/data.csv"}')
    if output.exists() or output.is_symlink():
        raise ValueError(f'Refusing existing output: {output}')
    if not output.parent.is_dir() or not re.fullmatch(r'[A-Za-z0-9_.-]+', output.name):
        raise ValueError('Output parent must exist; use a simple new directory name')
    command = ['docker', 'run', '--rm', '--gpus', 'all', '--shm-size=2g',
               '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
               '--mount', f'type=bind,src={dataset},dst=/data,readonly',
               '--mount', f'type=bind,src={output.parent},dst=/results']
    run_args = ['--preset', args.preset, '--dataset', '/data',
                '--output', '/results/' + output.name]
    spec = catalog.presets[args.preset]
    if spec['model']:
        if not args.model_root or not args.engine_dir:
            parser.error('This preset requires --model-root and --engine-dir')
        root, engines = map(mount_path, (args.model_root, args.engine_dir))
        if not root.is_dir() or not (engines / spec['engine']).is_file():
            raise ValueError('Missing model source directory or preset engine file')
        if spec['model'] == 'da3' and not (root / 'src').is_dir():
            raise ValueError('DA3 requires a model-root containing src/')
        model = 'da3' if spec['model'] == 'da3' else 'metric3d'
        command += ['--mount', f'type=bind,src={root},dst=/models/source,readonly',
                    '--mount', f'type=bind,src={engines},dst=/engines,readonly']
        run_args += ['--model-python', f'/opt/wolf-{model}/bin/python',
                     '--model-root', '/models/source', '--engine-dir', '/engines']
    elif args.model_root or args.engine_dir:
        parser.error('Model-free presets do not use model paths')
    if args.dry_run:
        run_args.append('--dry-run')
    if args.prepare_only:
        run_args.append('--prepare-only')
    command += [args.image, *run_args]
    print(shlex.join(command), flush=True)
    result = subprocess.run(command)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(2)
