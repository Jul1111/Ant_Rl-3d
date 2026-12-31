"""The world: an ant on a finite platform above a void, walking from target to target."""

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from courses import COURSES, EVERY, PILLAR_HEIGHT, PILLAR_RADIUS, Layout, lay_out
from settings import DEFAULTS, validate

ANT_XML = Path(gym.__file__).parent / "envs/mujoco/assets/ant.xml"
PLATFORM_THICKNESS = 0.6
TARGET_RADIUS = 0.8
EDGE_MARGIN = 1.0  # targets stay this far from the edge
FALL_DEPTH = 4.0  # the episode ends this far below the platform
FRAME_SKIP = 5
MAX_STEPS = 1000


def build_model(
    leg_length: float, layout: Layout, friction: float = 1.0, ants: int = 1
) -> mujoco.MjModel:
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
    if ants > 1:
        add_ants(root, ants)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def add_ants(root: ET.Element, ants: int) -> None:
    """Copies the ant and its motors. Ants pass through each other: they only touch the course."""
    world, actuator = root.find("worldbody"), root.find("actuator")
    torso, motors = world.find("body[@name='torso']"), list(actuator)
    for i in range(1, ants):
        body = copy.deepcopy(torso)
        for element in body.iter():
            if "name" in element.attrib:
                element.set("name", f"{element.get('name')}_{i}")
        world.append(body)
        for motor in motors:
            motor = copy.deepcopy(motor)
            motor.attrib.pop("name", None)
            motor.set("joint", f"{motor.get('joint')}_{i}")
            actuator.append(motor)


class World:
    """A course with one or more ants on it, in a single physics simulation."""

    def __init__(self, settings: dict[str, float] | None = None, course="open", ants: int = 1):
        self.settings = DEFAULTS | validate(settings or {})
        self.course = course
        self.rng = np.random.default_rng()
        self.ants = [Ant(self, i) for i in range(ants)]
        self._built = None
        self._rebuild()

    def configure(self, settings: dict[str, float]) -> None:
        """Rewards and gravity change at once; body and platform at the next reset."""
        self.settings |= validate(settings)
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
            self.settings["leg_length"], self.layout, COURSES[self.course].friction, len(self.ants)
        )
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * FRAME_SKIP
        self._built = self._shape
        self.model.opt.gravity[2] = -self.settings["gravity"]

    @property
    def half_size(self) -> np.ndarray:
        """Half the sides of the platform."""
        return self.layout.half

    def reset(self) -> list[np.ndarray]:
        self._rebuild()
        mujoco.mj_resetData(self.model, self.data)
        for ant in self.ants:
            ant.start()
        mujoco.mj_forward(self.model, self.data)
        return [ant.observe() for ant in self.ants]

    def step(self, actions) -> list[tuple]:
        """Moves every ant. Returns (observation, reward, terminated, truncated, info) for each."""
        actions = np.clip(actions, -1, 1)
        before = [ant.distance() for ant in self.ants]
        self.data.ctrl[:] = np.ravel(actions)
        mujoco.mj_step(self.model, self.data, FRAME_SKIP)
        return [
            ant.judge(action, distance)
            for ant, action, distance in zip(self.ants, actions, before, strict=True)
        ]

    def restart(self, ant: "Ant") -> np.ndarray:
        """Puts one ant back at a new starting point while the others carry on."""
        ant.start()
        mujoco.mj_forward(self.model, self.data)
        return ant.observe()


class Ant:
    """One ant of a world: its body, its target, and what it is paid for."""

    def __init__(self, world: World, index: int):
        self.world = world
        self.index = index
        self.target = np.zeros(2)
        self.target_velocity = np.zeros(2)
        self.steps = 0
        self.targets_reached = 0

    @property
    def qpos(self) -> np.ndarray:
        return self.world.data.qpos[self.index * 15 : (self.index + 1) * 15]

    @property
    def qvel(self) -> np.ndarray:
        return self.world.data.qvel[self.index * 14 : (self.index + 1) * 14]

    @property
    def position(self) -> np.ndarray:
        return self.qpos[:2].copy()

    @property
    def off_platform(self) -> bool:
        return bool(self.qpos[2] < 0)

    def upright(self) -> bool:
        x, y = self.qpos[4:6]
        return 1 - 2 * (x * x + y * y) > 0  # the torso's up axis points up

    def distance(self) -> float:
        return float(np.linalg.norm(self.target - self.position))

    def start(self) -> None:
        world, rng = self.world, self.world.rng
        limit = np.minimum(world.half_size * 0.5, world.half_size - 1.3)
        yaw = rng.uniform(-np.pi, np.pi)
        while True:
            xy = rng.uniform(-limit, limit)
            if self._clear_of_pillars(xy, 1.0):
                break
        self.qpos[:2] = xy
        self.qpos[2] = 0.75 * max(1.0, world.settings["leg_length"])
        self.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        rest = world.model.qpos0[self.index * 15 + 7 : (self.index + 1) * 15]
        self.qpos[7:] = rest + rng.uniform(-0.1, 0.1, 8)
        self.qvel[:] = rng.normal(0, 0.1, 14)
        world.data.qacc_warmstart[self.index * 14 : (self.index + 1) * 14] = 0
        self.steps = 0
        self.targets_reached = 0
        self.new_target()

    def place_target(self, xy) -> None:
        limit = self.world.half_size - EDGE_MARGIN
        self.target = np.clip(np.asarray(xy, dtype=float), -limit, limit)

    def new_target(self) -> None:
        rng = self.world.rng
        limit = self.world.half_size - EDGE_MARGIN
        angle = rng.uniform(-np.pi, np.pi)
        speed = COURSES[self.world.course].target_speed
        self.target_velocity = speed * np.array([np.cos(angle), np.sin(angle)])
        while True:
            xy = rng.uniform(-limit, limit)
            if np.linalg.norm(xy - self.position) > 2.5 and self._clear_of_pillars(xy, 0.9):
                return self.place_target(xy)

    def _clear_of_pillars(self, xy: np.ndarray, distance: float) -> bool:
        gaps = np.linalg.norm(self.world.layout.pillars - xy, axis=1) - PILLAR_RADIUS
        return bool((gaps > distance).all())

    def move_target(self) -> None:
        limit = self.world.half_size - EDGE_MARGIN
        self.target = self.target + self.target_velocity * self.world.dt
        outside = np.abs(self.target) > limit
        self.target_velocity[outside] = -np.abs(self.target_velocity[outside]) * np.sign(
            self.target[outside]
        )
        self.target = np.clip(self.target, -limit, limit)

    def observe(self) -> np.ndarray:
        # Everything is seen from the ant's own heading. In world directions, it would have to
        # learn to walk again for each way it can face.
        turn = np.zeros(9)
        mujoco.mju_quat2Mat(turn, self.qpos[3:7])
        rotation = turn.reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        forward = np.array([np.cos(heading), np.sin(heading)])
        left = np.array([-forward[1], forward[0]])

        to_target = self.target - self.position
        distance = np.linalg.norm(to_target)
        velocity = self.qvel[:2]
        free = [self._free_ground(d) for d in (forward, left, -forward, -left)]
        return np.concatenate([
            self.qpos[2:3],
            rotation[2],  # which way is up, for the ant
            self.qpos[7:],
            [velocity @ forward, velocity @ left],
            self.qvel[2:],
            [to_target @ forward / max(distance, 1e-6), to_target @ left / max(distance, 1e-6)],
            [min(distance, 5) / 5],
            np.clip(free, -1, 3) / 3,
        ])

    def _free_ground(self, direction: np.ndarray) -> float:
        """Metres to the edge or to a pillar in a direction; negative once past the edge."""
        half, position = self.world.half_size, self.position
        if (np.abs(position) > half).any():
            return -1.0
        speed = np.maximum(np.abs(direction), 1e-6)
        edge = float(((half - position * np.sign(direction)) / speed).min())
        pillars = self.world.layout.pillars
        if not len(pillars):
            return edge
        offsets = pillars - position
        ahead = offsets @ direction
        aside = np.abs(offsets @ np.array([-direction[1], direction[0]]))
        # Wide enough to notice a pillar that a leg would hit.
        blocking = (ahead > 0) & (aside < PILLAR_RADIUS + 0.6)
        return min([edge, *np.maximum(ahead[blocking] - PILLAR_RADIUS, 0)])

    def judge(self, action: np.ndarray, before: float) -> tuple:
        """The result of the last step, given how far the target was before it."""
        s = self.world.settings
        self.steps += 1
        distance = self.distance()
        reward = -s["energy"] * float(np.square(action).sum())
        if not self.off_platform:
            # Per second, so that a weight of 1 matches Ant-v5's forward speed reward.
            reward += s["progress"] * (before - distance) / self.world.dt
            reward += s["alive"] * self.upright()
            if distance < TARGET_RADIUS:
                reward += s["target"]
                self.targets_reached += 1
                self.new_target()
        self.move_target()

        fell = bool(self.qpos[2] < -FALL_DEPTH)
        broken = not (np.isfinite(self.qpos).all() and np.isfinite(self.qvel).all())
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
        observation = np.zeros(33) if broken else self.observe()
        return observation, (0.0 if broken else float(reward)), terminated, truncated, info


class AntArena(gym.Env):
    """
    One ant alone in its world, for training and testing. With course="all", each episode takes
    place on a course drawn at random.

    Observation (33): height, tilt, joints and velocities (26), direction and distance of the
    target (3), free ground ahead, to the left, behind and to the right (4).
    Action (8): torque on each joint, from -1 to 1.
    """

    metadata = {"render_modes": []}

    def __init__(self, settings: dict[str, float] | None = None, course: str = "open"):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (33,), np.float64)
        self.action_space = gym.spaces.Box(-1, 1, (8,), np.float32)
        self.every_course = course == EVERY
        self.world = World(settings, "open" if self.every_course else course)
        [self.ant] = self.world.ants

    def configure(self, settings: dict[str, float]) -> None:
        self.world.configure(settings)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.world.rng = self.np_random
        if self.every_course:
            self.world.course = str(self.np_random.choice(list(COURSES)))
        return self.world.reset()[0], {}

    def step(self, action):
        return self.world.step([action])[0]
