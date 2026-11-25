"""Stage the source-only image build context with the verified official SDK."""

import argparse
import hashlib
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory

from contest_submission import TASKS_BY_DATASET


SDK_DIGEST = "c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133"


OFFICIAL_PACKAGES = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1",
                     "C": "cpu-c-guide-20261110-v1"}


def stage(destination, sdk_archive, sdk):
    if hashlib.sha256(sdk_archive.read_bytes()).hexdigest() != SDK_DIGEST:
        raise ValueError("SDK archive checksum does not match the contest announcement")
    source = Path(__file__).resolve().parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    # Extracted SDK files are checked against the original archive before inclusion.
    import tarfile
    with tarfile.open(sdk_archive, "r:gz") as archive:
        sdk_files = [Path("README.md"), Path("pyproject.toml"), Path("template/harness.py")]
        sdk_files.extend(
            Path(name).relative_to("contest-harness-sdk-1.0.2")
            for name in archive.getnames() if name.startswith("contest-harness-sdk-1.0.2/contest_harness/")
            and name.endswith(".py")
        )
        for relative in sdk_files:
            with archive.extractfile(f"contest-harness-sdk-1.0.2/{relative.as_posix()}") as content:
                if content.read() != (sdk / relative).read_bytes():
                    raise ValueError(f"extracted SDK file changed: {relative}")
    with TemporaryDirectory(prefix="image-context-", dir=destination.parent) as temporary:
        context = Path(temporary) / "build"
        app = context / "app"
        app.mkdir(parents=True)
        copy2(source / "Dockerfile", context / "Dockerfile")
        copy2(source / "contest_submission.py", app)
        copy2(sdk / "template/harness.py", app)
        for relative in sdk_files:
            if relative.parts[0] == "template":
                continue
            target = context / "sdk" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(sdk / relative, target)
        drift = app / "drift"
        drift.mkdir()
        (drift / "__init__.py").touch()
        copy2(source / "drift_tools.py", drift / "drift_tools.py")
        (app / "baseline").mkdir()
        (app / "baseline" / "__init__.py").touch()
        for key, (package, _, _) in TASKS_BY_DATASET.items():
            baseline = source.parent / "baseline" / OFFICIAL_PACKAGES[key] / "baselines"
            target = app / "baseline" / package / "baselines"
            (target / "configs").mkdir(parents=True)
            (target.parent / "__init__.py").touch()
            for file in ("__init__.py", "data.py", "model.py", "predict.py", "train.py", f"configs/{key}.json"):
                implementation = source / "engine_model.py" if key == "C" and file == "model.py" else baseline / file
                copy2(implementation, target / file)
        context.rename(destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("sdk_archive", type=Path)
    parser.add_argument("sdk_directory", type=Path)
    options = parser.parse_args()
    stage(options.destination.resolve(), options.sdk_archive.resolve(), options.sdk_directory.resolve())
