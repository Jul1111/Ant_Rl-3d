"""Everything that can be changed while training runs. The app builds its controls from this."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Setting:
    group: str
    label: str
    default: float
    low: float
    high: float
    step: float
    help: str


SETTINGS = {
    "progress": Setting(
        "Rewards", "Progress", 1.0, 0, 3, 0.1, "Points for speed towards the target"
    ),
    "target": Setting("Rewards", "Target reached", 10, 0, 50, 1, "Points for touching a target"),
    "alive": Setting("Rewards", "Staying upright", 0.5, 0, 2, 0.1, "Points per step on its feet"),
    "energy": Setting("Rewards", "Energy cost", 0.25, 0, 2, 0.05, "Points lost for hard pushes"),
    "fall": Setting(
        "Rewards", "Fall penalty", 20, 0, 100, 5, "Points lost for falling off or flipping over"
    ),
    "learning_rate": Setting(
        "Learning", "Learning rate", 3e-4, 1e-5, 1e-3, 1e-5, "Size of each update to the network"
    ),
    "exploration": Setting(
        "Learning", "Exploration", 0.0, 0, 0.02, 0.001, "Bonus for trying varied movements"
    ),
    "leg_length": Setting(
        "Body and world", "Leg length", 1.0, 0.6, 1.6, 0.05, "1 is the standard ant"
    ),
    "arena_size": Setting("Body and world", "Platform width", 14, 8, 24, 1, "In metres"),
    "gravity": Setting("Body and world", "Gravity", 9.81, 1.5, 20, 0.1, "In m/s²; the Moon is 1.6"),
}

DEFAULTS = {name: s.default for name, s in SETTINGS.items()}


def validate(values: object) -> dict[str, float]:
    """Keeps known settings only, as finite numbers inside their allowed range."""
    clean = {}
    for name, value in (values.items() if isinstance(values, dict) else ()):
        if name not in SETTINGS or isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if math.isfinite(value):
            clean[name] = float(min(max(value, SETTINGS[name].low), SETTINGS[name].high))
    return clean


def read(path: Path) -> dict[str, float]:
    try:
        return DEFAULTS | validate(json.loads(path.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return dict(DEFAULTS)


def write(path: Path, values: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2))
    os.replace(tmp, path)
