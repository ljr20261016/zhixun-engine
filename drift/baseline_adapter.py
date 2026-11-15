"""Adapters around the supplied packages; original sources remain unchanged."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

PACKAGES = {'A': 'cpu-a-guide-20261110-v1', 'B': 'cpu-b-rul-20261110-v1', 'C': 'cpu-c-guide-20261110-v1'}


def digest(path):
    return 'sha256:' + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def feature_name(encoded):
    result = 'inputs'
    for kind, value in json.loads(encoded):
        if kind == 'key':
            result += '.' + value
        elif kind == 'index':
            result += '[%d]' % value
        else:
            raise ValueError('unknown feature path component')
    return result


class BaselineBundle:
    def __init__(self, profile, *, root=None, load_validation=True):
        if profile not in PACKAGES:
            raise ValueError('profile must be A, B or C')
        self.profile = profile
        root = Path(root) if root else Path(__file__).resolve().parents[1] / 'baseline'
        self.path = (root / PACKAGES[profile]).resolve()
        package = self.path / 'baselines'
        if not (package / '__init__.py').is_file():
            raise FileNotFoundError('Extract the official package first: ' + str(self.path))
        # Each package has its own namespace: old B classification code cannot leak
        # from A/C into the independently versioned B-RUL package.
        namespace = '_member3_baseline_' + profile + '_' + hashlib.sha256(str(package).encode()).hexdigest()[:8]
        if namespace not in sys.modules:
            spec = importlib.util.spec_from_file_location(namespace, package / '__init__.py', submodule_search_locations=[str(package)])
            module = importlib.util.module_from_spec(spec)
            sys.modules[namespace] = module
            spec.loader.exec_module(module)
        self.model_module = importlib.import_module(namespace + '.model')
        self.data_module = importlib.import_module(namespace + '.data')
        self.train_module = importlib.import_module(namespace + '.train')
        self.initial_checkpoint = self.path / 'checkpoint.npz'
        self.report = json.loads((self.path / 'training.json').read_text(encoding='utf-8'))
        files = [('checkpoint.npz', self.report['checkpoint_sha256']),
                 ('public/train.jsonl', self.report['train_sha256'])]
        if load_validation:
            files.append(('public/validation.jsonl', self.report['validation_sha256']))
        for name, expected in files:
            if digest(self.path / name) != expected:
                raise ValueError('Original package digest mismatch: ' + name)
        self.initial_model = self.load_model(self.initial_checkpoint)
        meta = self.initial_model.meta
        expected_task = 'classification' if profile == 'A' else 'regression'
        if meta['task'] != expected_task or meta.get('profile') != profile:
            raise ValueError('Wrong baseline task or profile')
        if profile == 'B' and meta.get('target_unit') != 'minutes':
            raise ValueError('Use the new bearing RUL package, not historical classification')
        self.train = self.data_module.read_dataset(self.path / 'public/train.jsonl', meta['task'], meta['classes'], meta['paths'])
        self.validation = self.data_module.read_dataset(self.path / 'public/validation.jsonl', meta['task'], meta['classes'], meta['paths']) if load_validation else None
        if self.validation is not None and set(self.train['ids']).intersection(self.validation['ids']):
            raise ValueError('Training and validation overlap')
        self.feature_names = [feature_name(p) for p in meta['paths']]
        self.train_groups = self._groups('train')
        self.validation_groups = self._groups('validation') if load_validation else set()
        if self.train_groups.intersection(self.validation_groups):
            raise ValueError('A source batch/device crosses train and validation')

    def _groups(self, split):
        groups = set()
        with (self.path / 'public' / (split + '.jsonl')).open(encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                meta = json.loads(line)['meta']
                if self.profile == 'A':
                    groups.add('batch:' + str(meta['source_batch']))
                elif self.profile == 'B':
                    groups.add(meta['bearing'])
                else:
                    groups.add(meta['source_subset'] + ':' + str(meta['unit']))
        if not groups:
            raise ValueError('Missing dataset group metadata')
        return groups

    def load_model(self, checkpoint):
        return self.model_module.Model.load(checkpoint)

    def evaluate(self, model):
        if self.validation is None:
            raise ValueError('Official validation was deliberately not loaded')
        return self.train_module.metrics(model, self.validation)

    def input_matrix(self, rows):
        """Accept records containing inputs only; labels/meta are not feature sources."""
        import numpy as np
        features = []
        for row in rows:
            paths, values = self.data_module.flatten(row['inputs'])
            if paths != self.initial_model.meta['paths']:
                raise ValueError('Feature schema mismatch')
            features.append(values)
        if not features:
            raise ValueError('Empty input batch')
        return np.asarray(features, dtype=np.float64)
