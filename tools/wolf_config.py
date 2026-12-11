"""Compose shared WOLF settings using only the Python standard library."""
import copy
import hashlib
import json
import math
import re

INPUT_FILES = ('common.json', 'calibrations.json', 'profiles.json', 'sequences.json')
METHODS = ('flat', 'planar', 'rosem')


def merge(destination, source, prefix=''):
    """Combine disjoint settings; reject ambiguous overrides."""
    for key, value in source.items():
        path = prefix + key
        if key not in destination:
            destination[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and isinstance(destination[key], dict):
            merge(destination[key], value, path + '.')
        else:
            raise ValueError(f'Duplicate configuration entry: {path}')


class ConfigCatalog:
    def __init__(self, directory):
        self.sources = {}
        documents = {}
        for name in INPUT_FILES:
            path = directory / name
            content = path.read_bytes()
            self.sources[str(path)] = hashlib.sha256(content).hexdigest()
            documents[name] = json.loads(content)
        self.common = documents['common.json']
        self.calibrations = documents['calibrations.json']
        self.profiles = documents['profiles.json']
        self.sequences = documents['sequences.json']
        self.presets = {}
        for sequence, spec in self.sequences.items():
            if not re.fullmatch(r'[a-z0-9_]+', sequence):
                raise ValueError(f'Invalid sequence name: {sequence}')
            for variant in spec['variants']:
                model_key = 'none' if variant in METHODS else variant
                model = self.profiles['models'][model_key]
                name = sequence + '_' + variant
                if name in self.presets:
                    raise ValueError(f'Duplicate preset: {name}')
                self.presets[name] = {
                    'sequence': sequence, 'variant': variant,
                    'dataset': spec['label'], 'model': model['model'],
                    'engine': model['engine'], 'environment': model['environment'],
                }

    def parameters(self, preset):
        item = self.presets[preset]
        sequence = self.sequences[item['sequence']]
        variant = item['variant']
        method = variant if variant in METHODS else 'wolf'
        model = 'none' if variant in METHODS else variant
        dataset_model = sequence['dataset'] + ('_active' if item['model'] else '_none')
        result = {}
        for part in (
            self.common, self.calibrations[sequence['calibration']],
            self.profiles['datasets'][sequence['dataset']],
            self.profiles['normal'][sequence['normal']],
            self.profiles['methods'][method],
            self.profiles['models'][model]['parameters'],
            self.profiles['dataset_model'][dataset_model],
        ):
            merge(result, part)
        return result

    def yaml(self, preset):
        return '%YAML:1.0\n' + render_yaml(self.parameters(preset))


def scalar(value):
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError('Non-finite configuration value')
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list) and all(not isinstance(v, (dict, list)) for v in value):
        return '[' + ', '.join(scalar(v) for v in value) + ']'
    raise ValueError(f'Unsupported configuration value: {value!r}')


def render_yaml(document, indent=0):
    """Render the mappings, scalar lists and camera records used by OpenCV."""
    lines = []
    for key, value in document.items():
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', key):
            raise ValueError(f'Invalid configuration key: {key}')
        prefix = ' ' * indent + key + ':'
        if isinstance(value, dict):
            lines.extend((prefix + '\n', render_yaml(value, indent + 2)))
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append(prefix + '\n')
            for item in value:
                if not isinstance(item, dict):
                    raise ValueError('Mixed camera record list')
                rendered = render_yaml(item, indent + 4)
                lines.append(' ' * (indent + 2) + '- ' + rendered[indent + 4:])
        else:
            lines.append(prefix + ' ' + scalar(value) + '\n')
    return ''.join(lines)
