"""The world: an ant on a finite platform above a void, walking from target to target."""

import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from courses import COURSES, PILLAR_HEIGHT, PILLAR_RADIUS, Layout, lay_out
from settings import DEFAULTS, validate

ANT_XML = Path(gym.__file__).parent / "envs/mujoco/assets/ant.xml"
PLATFORM_THICKNESS = 0.6
TARGET_RADIUS = 0.8
EDGE_MARGIN = 1.0  # targets stay this far from the edge
FALL_DEPTH = 4.0  # the episode ends this far below the platform
FRAME_SKIP = 5
MAX_STEPS = 1000


def build_model(leg_length: float, layout: Layout, friction: float = 1.0) -> mujoco.MjModel:
    """Gymnasium's ant, with resized legs, on a solid box instead of an endless plane."""
    root = ET.parse(ANT_XML).getroot()
    world = root.find("worldbody")

    # A MuJoCo plane is infinite whatever its drawn size. Only a box has edges to fall from.
    floor = world.find("geom[@name='floor']")
    floor.set("type", "box")
    floor.set("size", f"{layout.half[0]} {layout.half[1]} {PLATFORM_THICKNESS / 2}")
    floor.set("pos", f"0 0 {-PLATFORM_THICKNESS / 2}")

    # By default MuJoCo uses the grippier of two surfaces: priority makes the ground decide.
    ground = {"conaffinity": "1", "condim": "3", "priority": "1", "friction": f"{friction} .5 .5"}
    floor.attrib.update(ground)
    for x, y in layout.pillars:
        ET.SubElement(world, "geom", ground | {
            "type": "capsule", "size": str(PILLAR_RADIUS),
            "fromto": f"{x} {y} 0 {x} {y} {PILLAR_HEIGHT}",
        })
    for x, y, angle, *sides in layout.slabs:
        ET.SubElement(world, "geom", ground | {
            "type": "box", "size": " ".join(map(str, sides)), "pos": f"{x} {y} {sides[2]}",
            "quat": f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}",
        })

    def scale(element: ET.Element, attribute: str) -> None:
        if element.get(attribute):
            numbers = [float(n) * leg_length for n in element.get(attribute).split()]
            element.set(attribute, " ".join(map(str, numbers)))

    torso = world.find("body[@name='torso']")
    for body in torso.findall(".//body"):
        scale(body, "pos")
    for geom in torso.iter("geom"):
        scale(geom, "fromto")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class AntArena(gym.Env):
    """
    Observation (33): height, tilt, joints and velocities (26), direction and distance of the
    target (3), free ground ahead, to the left, behind and to the right (4).
    Action (8): torque on each joint, from -1 to 1.
    """

    metadata = {"render_modes": []}

    def __init__(self, settings: dict[str, float] | None = None, course: str = "open"):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (33,), np.float64)
        self.action_space = gym.spaces.Box(-1, 1, (8,), np.float32)
        self.settings = dict(DEFAULTS)
        self.course = course
        self.target = np.zeros(2)
        self.target_velocity = np.zeros(2)
        self._built = None
        self.configure(settings or {})
        self._rebuild()

    def configure(self, settings: dict[str, float]) -> None:
        """Rewards and gravity change at once; body and platform at the next reset."""
        self.settings |= validate(settings)
        if self._built:
            self.model.opt.gravity[2] = -self.settings["gravity"]

    @property
    def _shape(self) -> tuple[float, float, str]:
        return self.settings["leg_length"], self.settings["arena_size"], self.course

    @property
    def needs_rebuild(self) -> bool:
        return self._shape != self._built

    def _rebuild(self) -> None:
        if not self.needs_rebuild:
            return
        self.layout = lay_out(self.course, self.settings["arena_size"])
        self.model = build_model(
            self.settings["leg_length"], self.layout, COURSES[self.course].friction
        )
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * FRAME_SKIP
        self._built = self._shape
        self.model.opt.gravity[2] = -self.settings["gravity"]

    @property
    def half_size(self) -> np.ndarray:
        """Half the sides of the platform the ant is on now."""
        return self.layout.half

    @property
    def position(self) -> np.ndarray:
        return self.data.qpos[:2].copy()

    @property
    def off_platform(self) -> bool:
        return bool(self.data.qpos[2] < 0)

    def upright(self) -> bool:
        x, y = self.data.qpos[4:6]
        return 1 - 2 * (x * x + y * y) > 0  # the torso's up axis points up

    def place_target(self, xy) -> None:
        limit = self.half_size - EDGE_MARGIN
        self.target = np.clip(np.asarray(xy, dtype=float), -limit, limit)

    def _new_target(self) -> None:
        limit = self.half_size - EDGE_MARGIN
        angle = self.np_random.uniform(-np.pi, np.pi)
        speed = COURSES[self.course].target_speed
        self.target_velocity = speed * np.array([np.cos(angle), np.sin(angle)])
        while True:
            xy = self.np_random.uniform(-limit, limit)
            if np.linalg.norm(xy - self.position) > 2.5 and self._clear_of_pillars(xy, 0.9):
                return self.place_target(xy)

    def _clear_of_pillars(self, xy: np.ndarray, distance: float) -> bool:
        gaps = np.linalg.norm(self.layout.pillars - xy, axis=1) - PILLAR_RADIUS
        return bool((gaps > distance).all())

    def _move_target(self) -> None:
        limit = self.half_size - EDGE_MARGIN
        self.target = self.target + self.target_velocity * self.dt
        outside = np.abs(self.target) > limit
        self.target_velocity[outside] = -np.abs(self.target_velocity[outside]) * np.sign(
            self.target[outside]
        )
        self.target = np.clip(self.target, -limit, limit)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rebuild()
        mujoco.mj_resetData(self.model, self.data)
        rng = self.np_random
        yaw = rng.uniform(-np.pi, np.pi)
        limit = np.minimum(self.half_size * 0.5, self.half_size - 1.3)
        while True:
            start = rng.uniform(-limit, limit)
            if self._clear_of_pillars(start, 1.0):
                break
        self.data.qpos[:2] = start
        self.data.qpos[2] = 0.75 * max(1.0, self.settings["leg_length"])
        self.data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[7:] += rng.uniform(-0.1, 0.1, 8)
        self.data.qvel[:] = rng.normal(0, 0.1, 14)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.targets_reached = 0
        self._new_target()
        return self._observe(), {}

    def _observe(self) -> np.ndarray:
        # Everything is seen from the ant's own heading. In world directions, it would have to
        # learn to walk again for each way it can face.
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, self.data.qpos[3:7])
        rotation = turn.reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        forward = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-forward[1], forward[0]])

        to_target = self.target - self.position
        distance = np.linalg.norm(to_target)
        velocity = self.data.qvel[:2]
        free = [self._free_ground(d) for d in (forward, left, -forward, -left)]
        return np.concatenate([
            self.data.qpos[2:3],
            rotation[2],  # which way is up, for the ant
            self.data.qpos[7:],
            [velocity @ forward, velocity @ left],
            self.data.qvel[2:],
            [to_target @ forward / max(distance, 1e-6), to_target @ left / max(distance, 1e-6)],
            [min(distance, 5) / 5],
            np.clip(free, -1, 3) / 3,
        ])

    def _free_ground(self, direction: np.ndarray) -> float:
        """Metres to the edge or to a pillar in a direction; negative once past the edge."""
        if (np.abs(self.position) > self.half_size).any():
            return -1.0
        speed = np.maximum(np.abs(direction), 1e-6)
        edge = float(((self.half_size - self.position * np.sign(direction)) / speed).min())
        if not len(self.layout.pillars):
            return edge
        offsets = self.layout.pillars - self.position
        ahead = offsets @ direction
        aside = np.abs(offsets @ np.array([-direction[1], direction[0]]))
        # Wide enough to notice a pillar that a leg would hit.
        blocking = (ahead > 0) & (aside < PILLAR_RADIUS + 0.6)
        return min([edge, *np.maximum(ahead[blocking] - PILLAR_RADIUS, 0)])

    def step(self, action):
        s = self.settings
        action = np.clip(action, -1, 1)
        before = np.linalg.norm(self.target - self.position)
        self.data.ctrl[:] = action
        mujoco.mj_step(self.model, self.data, FRAME_SKIP)
        self.steps += 1

        distance = np.linalg.norm(self.target - self.position)
        reward = -s["energy"] * float(np.square(action).sum())
        if not self.off_platform:
            # Per second, so that a weight of 1 matches Ant-v5's forward speed reward.
            reward += s["progress"] * (before - distance) / self.dt
            reward += s["alive"] * self.upright()
            if distance < TARGET_RADIUS:
                reward += s["target"]
                self.targets_reached += 1
                self._new_target()
        self._move_target()

        fell = bool(self.data.qpos[2] < -FALL_DEPTH)
        broken = not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
        flipped = not self.off_platform and not self.upright()
        if fell or flipped:
            reward -= s["fall"]
        terminated = fell or flipped or broken
        truncated = self.steps >= MAX_STEPS
        info = {}
        if terminated or truncated:
            info["episode_result"] = {
                "targets": self.targets_reached, "fell": fell, "flipped": flipped and not fell
            }
        observation = np.zeros(33) if broken else self._observe()
        return observation, (0.0 if broken else float(reward)), terminated, truncated, info
