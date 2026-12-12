#!/usr/bin/env python3
"""Copy the application and notices; derive installed runtime package owners."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def collect(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'build').mkdir()
    for name in ['okvis_app_synchronous', 'small_voc.yml.gz']:
        shutil.copy2(source / 'build' / name, destination / 'build' / name)
    for name in ['tools', 'config/wolf', 'docker', 'environment', 'licenses', 'patches']:
        shutil.copytree(source / name, destination / name,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ['LICENSE', 'THIRD_PARTY.md', 'README.md', 'README_UPSTREAM.md',
                 'MODEL_ASSETS.md', 'DOCKER.md', 'DATA_PREPARATION.md', 'ENVIRONMENT.md', 'INSTALLATION.md']:
        shutil.copy2(source / name, destination / name)
    for parent in ['external', 'supereight2', 'okvis_ceres', 'okvis_frontend']:
        for path in (source / parent).rglob('*'):
            if path.is_file() and any(word in path.name.lower() for word in ['license', 'copying', 'copyright', 'notice']):
                target = destination / path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    packages, cuda_libraries = set(), set()
    output = subprocess.check_output(['ldd', str(source / 'build/okvis_app_synchronous')], text=True)
    for line in output.splitlines():
        if 'not found' in line:
            if line.split()[0] == 'libcuda.so.1':
                continue
            raise RuntimeError('Unresolved builder dependency: ' + line)
        match = re.search(r'(?:=>\s+)?(/\S+)', line)
        if not match:
            continue
        path = Path(match.group(1))
        if str(path).startswith('/usr/local/cuda'):
            cuda_libraries.add(path.name)
            continue
        owners = None
        for candidate in dict.fromkeys([str(path), str(path.resolve()), str(path).replace('/usr/lib/', '/lib/', 1)]):
            query = subprocess.run(['dpkg-query', '-S', candidate], capture_output=True, text=True)
            if query.returncode == 0:
                owners = query.stdout
                break
        if owners is None:
            raise RuntimeError('No runtime package owns: ' + str(path))
        for owner in owners.splitlines():
            package = owner.rsplit(': ', 1)[0]
            if not re.fullmatch(r'[a-z0-9][a-z0-9+.-]*(?::amd64)?', package) or '-dev' in package:
                raise RuntimeError('Unexpected runtime package owner: ' + owner)
            packages.add(package)
    (destination / 'docker/runtime-packages.txt').write_text('\n'.join(sorted(packages)) + '\n')
    (destination / 'docker/cuda-libraries.json').write_text(json.dumps(sorted(cuda_libraries)) + '\n')
    (destination / 'docker/builder-ldd.txt').write_text(output)


if __name__ == '__main__':
    collect(*sys.argv[1:])
