#!/usr/bin/env python3
"""Download pinned model assets, then build a TensorRT engine in a separate offline invocation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / 'environment/model-assets.json'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def run(command, log=None, env=None):
    print('Running:', ' '.join(map(str, command)), flush=True)
    if log:
        with Path(log).open('x') as stream:
            process = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, env=env)
            for line in process.stdout:
                stream.write(line)
                print(line, end='', flush=True)
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    else:
        subprocess.run(list(map(str, command)), check=True, env=env)


def verify_weight(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size'] or digest(path) != spec['sha256']:
        raise ValueError('Checkpoint size/SHA256 mismatch: ' + str(path))


def download(spec, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.part')
    for attempt in range(3):
        try:
            request = urllib.request.Request(spec['url'], headers={'User-Agent': 'WOLF-model-preparation'})
            with urllib.request.urlopen(request, timeout=120) as source, temporary.open('wb') as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
            verify_weight(temporary, spec)
            temporary.rename(target)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def verify_source(root, spec):
    head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if head != spec['source']['commit']:
        raise ValueError('Unexpected model source commit')
    expected = spec['source'].get('patched_files_sha256', {})
    changed = subprocess.check_output(['git', '-C', str(root), 'diff', '--name-only', 'HEAD'], text=True).splitlines()
    if set(changed) != set(expected):
        raise ValueError('Unexpected model source modifications: ' + str(changed))
    for name, sha in expected.items():
        if digest(root / name) != sha:
            raise ValueError('Patched source hash mismatch: ' + name)
    # Reject untracked Python overrides while allowing downloaded weight assets.
    untracked = subprocess.check_output(['git', '-C', str(root), 'ls-files', '--others', '--exclude-standard'], text=True).splitlines()
    if any(name.endswith(('.py', '.so', '.pth')) and not name.startswith('weight/') for name in untracked):
        raise ValueError('Unexpected untracked model code')


def fetch_assets(output, model, spec):
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Choose a new empty asset directory: ' + str(output))
    root = output / spec['directory']
    root.mkdir()
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0')
    run(['git', '-C', root, 'init'], env=env)
    run(['git', '-C', root, 'fetch', '--no-tags', '--depth=1', spec['source']['url'], spec['source']['commit']], env=env)
    run(['git', '-C', root, 'checkout', '--detach', 'FETCH_HEAD'], env=env)
    patch = spec['source'].get('tracked_patch')
    if patch:
        path = REPO / patch
        if digest(path) != spec['source']['patch_sha256']:
            raise ValueError('Model patch hash mismatch')
        run(['git', '-C', root, 'apply', '--check', path])
        run(['git', '-C', root, 'apply', path])
    for item in spec['weights']:
        print('Downloading verified checkpoint:', item['path'], flush=True)
        download(item, root / item['path'])
    verify_source(root, spec)
    record = {'model': model, 'manifest_sha256': digest(MANIFEST), 'source': spec['source'],
              'weight_revision': spec['weight_revision'], 'weights': spec['weights']}
    (output / 'prepared.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Download and hashes verified. Next: offline engine build.', flush=True)


def build_engine(output, model, spec, python):
    record = json.loads((output / 'prepared.json').read_text())
    if record['model'] != model or record['manifest_sha256'] != digest(MANIFEST):
        raise ValueError('Preparation does not match this model manifest')
    root = output / spec['directory']
    verify_source(root, spec)
    for item in spec['weights']:
        verify_weight(root / item['path'], item)
    engines = output / 'engines'
    engines.mkdir(exist_ok=False)
    logs = output / 'logs'
    logs.mkdir(exist_ok=False)
    onnx = engines / (Path(spec['engine']).stem + '.onnx')
    engine = engines / spec['engine']
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(output / '.cache/huggingface'), TORCH_HOME=str(output / '.cache/torch'),
               PYTHONDONTWRITEBYTECODE='1')
    if spec['family'] == 'metric3d':
        exporter = 'metric3d_export_onnx.py'
        config = 'mono/configs/HourglassDecoder/vit.raft5.' + spec['variant'] + '.py'
        checkpoint = root / spec['weights'][0]['path']
    else:
        exporter, config, checkpoint = 'depth_anything3_export_onnx.py', 'da3metric-large', root / 'weights'
        if not checkpoint.is_dir() or not (checkpoint / 'model.safetensors').is_file():
            raise FileNotFoundError('Verified DA3 snapshot is missing')
        env['PYTHONPATH'] = str(root / 'src')
    run([python, REPO / 'tools' / exporter, '--metric3d_root', root,
         '--cfg_file', config, '--ckpt_file', checkpoint, '--output_onnx', onnx,
         '--input_h', spec['height'], '--input_w', spec['width'], '--device', 'cuda',
         '--use_legacy_exporter', '1'], logs / 'export.log', env)
    run([python, REPO / 'tools/build_trt_engine_from_onnx.py', '--onnx', onnx, '--engine', engine,
         '--workspace_mib', '8192', '--fp16', '1', '--timing_cache', engines / 'timing.cache'],
        logs / 'build-engine.log', env)
    probe = output / 'engine-check.json'
    run([python, REPO / 'tools/check_trt_engine.py', '--model', model, '--engine', engine,
         '--report', probe], logs / 'check-engine.log', env)
    record.update({'engine': {'file': 'engines/' + spec['engine'], 'sha256': digest(engine),
                   'size': engine.stat().st_size}, 'engine_check': json.loads(probe.read_text()),
                   'exporter_sha256': digest(REPO / 'tools' / exporter),
                   'builder_sha256': digest(REPO / 'tools/build_trt_engine_from_onnx.py')})
    checkpoint_report = Path(str(onnx) + '.checkpoint.json')
    if checkpoint_report.exists():
        record['checkpoint_load'] = json.loads(checkpoint_report.read_text())
    with (output / 'engine-manifest.json').open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    print('Engine prepared and GPU probe passed:', engine, flush=True)


def main():
    models = json.loads(MANIFEST.read_text())['models']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=sorted(models), required=True)
    parser.add_argument('--phase', choices=['download', 'build'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-python', help='Native export environment; Docker selects its matching environment')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    spec = models[args.model]
    if args.phase == 'download':
        fetch_assets(output, args.model, spec)
    else:
        python = args.model_python or '/opt/wolf-' + spec['family'] + '/bin/python'
        build_engine(output, args.model, spec, python)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print('ERROR:', error, file=sys.stderr)
        sys.exit(1)
