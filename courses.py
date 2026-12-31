"""The courses an ant can be trained or tested on.

Every course is described to the ant with the same 33 numbers, so any trained network can be
tried on any of them.
"""

from dataclasses import dataclass, field

import numpy as np

PILLAR_RADIUS = 0.45
PILLAR_HEIGHT = 1.6


@dataclass(frozen=True)
class Course:
    label: str
    help: str
    stretch: tuple[float, float] = (1.0, 1.0)  # platform size, relative to the width setting
    fixed_width: float | None = None  # replaces the second side, in metres
    pillars: int = 0
    slabs: int = 0
    friction: float = 1.0
    target_speed: float = 0.0


COURSES = {
    "open": Course("Open platform", "Flat ground. The best place to learn to walk"),
    "beam": Course("Beam", "A long, narrow walkway", stretch=(1.6, 1), fixed_width=3.0),
    "pillars": Course("Pillars", "Columns block the way", pillars=9),
    "rough": Course("Rough ground", "Slabs up to 14 cm high to climb over", slabs=45),
    "ice": Course("Ice", "Feet slip and turning takes longer", friction=0.25),
    "chase": Course("Moving target", "The target runs away at 1 m/s", target_speed=1.0),
}
EVERY = "all"  # to train on every course, a random one for each episode
TRAINABLE = (*COURSES, EVERY)


@dataclass
class Layout:
    """A course at a given size: half the platform's sides, and what stands on it."""

    half: np.ndarray
    pillars: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # x, y
    slabs: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))  # x, y, angle, half sides


def lay_out(name: str, width: float) -> Layout:
    course = COURSES[name]
    half = np.array(course.stretch) * width / 2
    if course.fixed_width:
        half[1] = course.fixed_width / 2
    rng = np.random.default_rng(7)  # the same course every time, so that scores compare
    layout = Layout(half)

    pillars: list[np.ndarray] = []
    for _ in range(2000):
        if len(pillars) == course.pillars:
            break
        xy = rng.uniform(-1, 1, 2) * (half - 1.8)
        # Leaves gaps an ant can walk through.
        if all(np.linalg.norm(xy - other) > 3 for other in pillars):
            pillars.append(xy)
    if pillars:
        layout.pillars = np.array(pillars)

    if course.slabs:
        layout.slabs = np.column_stack([
            rng.uniform(-1, 1, (course.slabs, 2)) * (half - 1),
            rng.uniform(0, np.pi, course.slabs),
            rng.uniform(0.3, 0.8, (course.slabs, 2)),
            rng.uniform(0.02, 0.07, course.slabs),
        ])
    return layout
