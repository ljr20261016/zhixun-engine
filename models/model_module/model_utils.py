"""Use the supplied native model implementation and checkpoint format."""

from hashlib import sha256
from importlib import import_module, util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

# The model and data modules are byte-identical across the supplied packages.
_CORE_SHA256 = {
    "model.py": "325026d80747eb36f39c8df1be02b640ae21b3cd082827c66aacbdf273dd61c5",
    "data.py": "6099e312829ac3aaf48209ec1f618532c4a8552fedf73f09cf31c8876261db65",
}
_backend = None


def configure_baseline(package_root):
    """Bind the shared runtime from one unpacked development baseline."""
    global _backend
    root = Path(package_root).resolve() / "baselines"
    for filename, expected in _CORE_SHA256.items():
        if sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unrecognized {filename} in {root}; check the baseline package version")
    name = "_zhixun_baselines"
    if name not in sys.modules:
        package = util.module_from_spec(util.spec_from_loader(name, loader=None, is_package=True))
        package.__path__ = [str(root)]
        sys.modules[name] = package
    _backend = SimpleNamespace(model=import_module(name + ".model"), data=import_module(name + ".data"))


def backend(package_hint=None):
    if _backend is None:
        configured = os.environ.get("ZHIXUN_BASELINE_ROOT")
        if configured:
            configure_baseline(configured)
        elif package_hint is not None and (package_hint / "baselines" / "model.py").is_file():
            configure_baseline(package_hint)
        else:
            raise RuntimeError("Call configure_baseline(package_root) with one unpacked baseline ZIP first")
    return _backend


def load_model(path):
    """Restore weights, optimizer, scalers and counters."""
    path = Path(path)
    return backend(path.parent).model.Model.load(path)


def save_model(model, path):
    """Publish a complete native NPZ, preserving any existing version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".checkpoint-", dir=path.parent) as temporary:
        staged = Path(temporary) / "checkpoint.npz"
        model.save(staged)
        if os.name == "nt":
            os.rename(staged, path)
        else:
            os.link(staged, path)
    return str(path)


def checkpoint_digest(path):
    return "sha256:" + sha256(Path(path).read_bytes()).hexdigest()
