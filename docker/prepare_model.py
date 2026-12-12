#!/usr/bin/env python3
"""Prepare one model in a new host directory, with offline engine generation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]


def main():
    models = json.loads((REPO / 'environment/model-assets.json').read_text())['models']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(models), default='metric3d-small')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--image', default='wolf:model-tools')
    parser.add_argument('--runtime-image', default='wolf:local')
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error('Choose a new output directory; existing assets are never overwritten')
    if ',' in str(output) or any(ord(x) < 32 for x in str(output)):
        parser.error('Mount paths cannot contain commas or control characters')
    for image in [args.image, args.runtime_image]:
        if not image or image.startswith('-') or any(x.isspace() for x in image):
            parser.error('Invalid image name')
    # Check the image before creating the output directory.
    identities = {}
    for image in [args.image, args.runtime_image]:
        identities[image] = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', image], text=True).strip()
    output.mkdir(parents=True, exist_ok=False)
    base = ['docker', 'run', '--rm', '--user', f'{os.getuid()}:{os.getgid()}',
            '--env', 'HOME=/tmp', '--env', 'PYTHONDONTWRITEBYTECODE=1',
            '--mount', f'type=bind,src={output},dst=/assets']
    for phase in ['download', 'build']:
        options = ['--network', 'bridge'] if phase == 'download' else ['--network', 'none', '--gpus', 'all', '--shm-size=2g']
        command = base + options + [args.image, '--phase', phase, '--model', args.model, '--output', '/assets']
        print(shlex.join(command), flush=True)
        subprocess.run(command, check=True)
    spec = models[args.model]
    command = base + ['--network', 'none', '--gpus', 'all', '--entrypoint',
                      '/opt/wolf-' + spec['family'] + '/bin/python', args.runtime_image,
                      '/opt/WOLF/tools/check_trt_engine.py', '--model', args.model,
                      '--engine', '/assets/engines/' + spec['engine'],
                      '--report', '/assets/runtime-check.json']
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    (output / 'container-images.json').write_text(json.dumps(identities, indent=2) + '\n')
    print('Model source:', output / models[args.model]['directory'])
    print('Engine directory:', output / 'engines')


if __name__ == '__main__':
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        print('ERROR:', error, file=sys.stderr)
        sys.exit(1)
