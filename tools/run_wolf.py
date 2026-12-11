#!/usr/bin/env python3
"""Resolve a WOLF preset into a fresh output directory and run the estimator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from wolf_config import ConfigCatalog

REPO = Path(__file__).resolve().parents[1]


def absolute(value):
    # Keep an explicitly selected venv executable, including its symlink name.
    return Path(os.path.abspath(os.path.expanduser(str(value))))


def file_required(path, executable=False):
    if not path.is_file() or (executable and not os.access(path, os.X_OK)):
        raise ValueError(f"Missing {'executable' if executable else 'file'}: {path}")


def main():
    catalog = ConfigCatalog(REPO / 'config/wolf')
    manifest = catalog.presets
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list-presets', action='store_true')
    parser.add_argument('--preset', choices=sorted(manifest))
    parser.add_argument('--dataset', help='Prepared EuRoC dataset directory')
    parser.add_argument('--output', help='New output directory; existing paths are refused')
    parser.add_argument('--binary', default=str(REPO / 'build/okvis_app_synchronous'))
    parser.add_argument('--model-python', help='Python executable in the selected model environment')
    parser.add_argument('--model-root', help='Metric3D or Depth-Anything-3 repository')
    parser.add_argument('--engine-dir', help='Directory containing existing TensorRT engines')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Validate and print; write nothing')
    mode.add_argument('--prepare-only', action='store_true', help='Write resolved config and command; do not execute')
    args = parser.parse_args()
    if args.list_presets:
        for name, item in sorted(manifest.items()):
            print(f"{name}: {item['dataset']}; {item['model'] or 'no model worker'}")
        return 0
    if not all((args.preset, args.dataset, args.output)):
        parser.error('--preset, --dataset and --output are required')
    spec = manifest[args.preset]
    dataset, output, binary = map(absolute, (args.dataset, args.output, args.binary))
    if output.exists() or output.is_symlink():
        raise ValueError(f'Refusing existing output: {output}')
    if not dataset.is_dir():
        raise ValueError(f'Missing dataset directory: {dataset}')
    file_required(dataset / 'cam0/data.csv')
    file_required(binary, executable=True)
    file_required(binary.parent / 'small_voc.yml.gz')
    template = catalog.yaml(args.preset)
    values = {'REPO': str(REPO), 'OUTPUT': str(output)}
    env = os.environ.copy()
    explicit_env = dict(spec['environment'])
    if spec['model']:
        if not all((args.model_python, args.model_root, args.engine_dir)):
            parser.error('This preset requires --model-python, --model-root and --engine-dir')
        python, root, engines = map(absolute, (args.model_python, args.model_root, args.engine_dir))
        file_required(python, executable=True)
        if not root.is_dir():
            raise ValueError(f'Missing model repository: {root}')
        file_required(engines / spec['engine'])
        values.update(MODEL_PYTHON=str(python), MODEL_ROOT=str(root), ENGINE_DIR=str(engines))
        if spec['model'] == 'da3':
            if not (root / 'src').is_dir():
                raise ValueError(f'Missing DA3 source directory: {root / "src"}')
            explicit_env.update(DA3_PYTHON=str(python), DA3_ROOT=str(root))
            file_required(REPO / 'tools/model_launchers/run_da3.sh')
            file_required(REPO / 'tools/depth_anything3_ground_normal_worker.py')
        else:
            file_required(REPO / 'tools/metric3d_ground_normal_worker.py')
    for value in values.values():
        if any(ord(ch) < 32 for ch in value):
            raise ValueError('Control characters in paths are unsupported')

    def replace(match):
        if match[1] not in values:
            raise ValueError(f'Unresolved template token: {match[0]}')
        return json.dumps(values[match[1]], ensure_ascii=False)[1:-1]

    rendered = re.sub(r'@([A-Z_]+)@', replace, template)
    if re.search(r'@[A-Z_]+@', rendered):
        raise ValueError('Unresolved template token after rendering')
    env.update(explicit_env)
    command = [str(binary), str(output / 'okvis2.yaml'), str(dataset), str(output)]
    record = {
        'preset': args.preset, 'config_sources_sha256': catalog.sources,
        'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
        'config_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
        'command': command, 'cwd': str(REPO), 'environment_overrides': explicit_env,
        'environment_note': 'Explicit overrides are applied; other system/library environment is inherited.',
        'state': 'dry_run' if args.dry_run else 'prepared',
        'validation': 'paths_only; model load and estimator completion not yet checked',
    }
    print(shlex.join(['env', *[f'{k}={v}' for k, v in explicit_env.items()], *command]), flush=True)
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return 0
    output.mkdir(parents=True, exist_ok=False)
    (output / 'worker_tmp').mkdir()
    (output / 'okvis2.yaml').write_text(rendered)
    record_path = output / 'run.json'
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    if args.prepare_only:
        return 0
    record['state'] = 'running'
    record['started_unix'] = time.time()
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    try:
        with (output / 'run.log').open('x') as log:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        record['returncode'] = result.returncode
        record['state'] = 'exited' if result.returncode == 0 else 'failed'
        record['validation'] = 'process_exit_only; inspect outputs and log for completion'
    except BaseException as error:
        record['state'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'launch_error'
        record['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        record['finished_unix'] = time.time()
        record_path.write_text(json.dumps(record, indent=2) + '\n')
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(2)
