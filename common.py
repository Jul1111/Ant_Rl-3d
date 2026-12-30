"""Where runs are stored, and how their files are named."""

import fcntl
import re
from pathlib import Path

RUNS_DIR = Path(__file__).parent / "runs"


def run_folder(name: str) -> Path:
    """Folder of a run. Names are restricted so they can never point outside runs/."""
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,39}", name):
        raise ValueError("Use 1 to 40 letters, digits, - or _ for a run name")
    return RUNS_DIR / name


def snapshots(run_dir: Path) -> list[Path]:
    """Complete snapshots of a run, oldest first."""
    return sorted((run_dir / "snapshots").glob("step_*"))


def snapshot_step(path: Path) -> int:
    return int(path.name.removeprefix("step_"))


def lock_run(run_dir: Path):
    """Marks a run as training, or returns None if another process is training it.

    Keep the returned file open: the lock disappears with the process, even after a crash.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    file = (run_dir / "lock").open("a")
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        return None
    return file


def is_training(run_dir: Path) -> bool:
    if not (run_dir / "lock").exists():
        return False
    file = lock_run(run_dir)
    if file is None:
        return True
    file.close()
    return False
