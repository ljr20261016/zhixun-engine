r"""Offline environment check, not a training or competition experiment.

From the repository root:
    .venv\Scripts\python.exe -m records.check_swanlab
"""

import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from records.experiment_recorder import swanlab_console


def main():
    import swanlab

    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "local_records"
    logdir = output / "swanlog"
    logdir.mkdir(parents=True, exist_ok=True)
    before = {p.resolve() for p in logdir.rglob("*") if p.is_file()}
    started = time.perf_counter()
    swanlab.init(
        project="zhixun-environment-check",
        experiment_name="offline-setup-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        mode="offline",
        logdir=str(logdir),
        config={
            "purpose": "environment_check_only",
            "is_training_experiment": False,
            "python_version": platform.python_version(),
            "swanlab_version": version("swanlab"),
        },
    )
    try:
        swanlab.log(
            {
                "setup/python_major": sys.version_info.major,
                "setup/python_minor": sys.version_info.minor,
                "setup/elapsed_seconds": time.perf_counter() - started,
                "setup/check_passed": 1,
            },
            step=0,
        )
    finally:
        swanlab.finish()

    created = sorted(
        str(p.relative_to(root))
        for p in logdir.rglob("*")
        if p.is_file() and p.resolve() not in before
    )
    if not created:
        raise RuntimeError("SwanLab did not produce any new offline log files")
    result = {
        "status": "passed",
        "purpose": "environment_check_only",
        "is_training_experiment": False,
        "mode": "offline",
        "python": platform.python_version(),
        "swanlab": version("swanlab"),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "log_directory": str(logdir),
        "new_files": created,
        "cloud_login_verified": False,
    }
    receipt = output / "swanlab_setup_check.json"
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Offline recording check PASSED.")
    print("Result:", receipt)
    print("Local log directory:", logdir)


if __name__ == "__main__":
    with swanlab_console():
        main()
