"""Where runs are stored, and how their files are named."""

import fcntl
import json
import re
import shutil
from pathlib import Path

import settings
from courses import TRAINABLE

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


def nearest_snapshot(available: list[Path], step: int | None) -> Path:
    """The snapshot closest to a step, or the newest one if no step is given."""
    if step is None:
        return available[-1]
    return min(available, key=lambda path: abs(snapshot_step(path) - step))


def create_run(
    name: str,
    course: str,
    values: dict[str, float],
    parent: str | None = None,
    parent_step: int | None = None,
) -> Path:
    """Prepares a run. With a parent, it starts from a copy of that run's network.

    The copy is taken at parent_step, or from the newest snapshot.
    """
    folder = run_folder(name)
    if folder.exists():
        raise ValueError(f"{name} already exists. Choose another name")
    if course not in TRAINABLE:
        raise ValueError(f"There is no course called {course}")
    source = None
    if parent is not None:
        trained = snapshots(run_folder(parent))
        if not trained:
            raise ValueError(f"{parent} has not been trained yet")
        source = nearest_snapshot(trained, parent_step)
    folder.mkdir(parents=True)
    settings.write(folder / "settings.json", values)
    (folder / "run.json").write_text(json.dumps({
        "course": course,
        "parent": parent,
        "parent_step": snapshot_step(source) if source else None,
    }))
    if source:
        shutil.copytree(source, folder / "snapshots" / "step_0000000000")
    return folder


def delete_run(run_dir: Path) -> None:
    """Deletes a run for good. The caller checks that nothing is using it."""
    # Renamed first, so that a half-deleted run is never listed or opened.
    doomed = run_dir.with_name(f".deleted-{run_dir.name}")
    run_dir.rename(doomed)
    shutil.rmtree(doomed)


def run_info(run_dir: Path) -> dict:
    """The course a run trains on, and the run it was copied from."""
    try:
        info = json.loads((run_dir / "run.json").read_text())
    except FileNotFoundError:  # made before there were several courses
        info = {}
    course = info.get("course")
    return {
        "course": course if course in TRAINABLE else "open",
        "parent": info.get("parent"),
        "parent_step": info.get("parent_step"),
    }
