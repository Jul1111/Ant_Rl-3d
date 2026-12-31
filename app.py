"""The app: a 3D view of the ant with live controls. Run it, then open the printed address."""

import argparse
import asyncio
import contextlib
import json
import math
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import mujoco
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

import settings
from arena import TARGET_RADIUS, World
from brain import Brain, IncompatibleRun
from common import (
    RUNS_DIR,
    create_run,
    delete_run,
    is_training,
    nearest_snapshot,
    run_folder,
    run_info,
    snapshot_step,
    snapshots,
)
from courses import COURSES, EVERY, PILLAR_RADIUS, lay_out

ROOT = Path(__file__).parent
SPEEDS = (0.25, 1, 2)
MAX_ANTS = 20
PUSH_SPEED = 4.0  # m/s added sideways by a push


class Problem(Exception):
    """An error worth showing to the person using the app."""


class Studio:
    """The ants shown to every connected browser, and the trainer behind them.

    The ants share one platform and one network, but not their targets.
    """

    def __init__(self, run: str):
        self.clients: set[WebSocket] = set()
        self.trainer: subprocess.Popen | None = None
        self.trainer_run = ""
        self.test: asyncio.Task | None = None
        self.test_run = ""
        self.speed = 1
        self.world = World()
        self.open_run(run)

    # Runs and training

    def open_run(self, name: str) -> None:
        try:
            self.run_dir = run_folder(name)
        except ValueError as error:
            raise Problem(str(error)) from error
        self.run = name
        self.settings = settings.read(self.run_dir / "settings.json")
        self.info = run_info(self.run_dir)
        learned_on = self.info["course"]
        self.course = "open" if learned_on == EVERY else learned_on
        self.brain: Brain | None = None
        self.brain_file: tuple | None = None  # which file it came from, and its age
        self.unusable: str | None = None  # why this run cannot be shown or resumed
        self.pinned: int | None = None  # step of the snapshot being watched, None = newest
        self.metrics_offset = 0
        self.world.configure(self.settings)
        self.set_course(self.course)

    def new_run(self, name: str, course: str, parent: str | None, step: int | None) -> None:
        if parent is not None and self.unusable and parent == self.run:
            raise Problem(self.unusable)
        try:
            create_run(name, course, self.settings, parent, step)
        except ValueError as error:
            raise Problem(str(error)) from error
        self.open_run(name)

    def delete_run(self, name: str) -> None:
        if name != self.run:  # the page was out of date: never delete something else
            raise Problem(f"{name} is no longer the open brain. Open it to delete it")
        if not self.run_dir.exists():
            raise Problem(f"{name} has nothing to delete")
        if self.training:
            raise Problem(f"{name} is training. Pause it before deleting it")
        if self.testing and self.test_run == name:
            raise Problem(f"{name} is being tested. Wait for the scores before deleting it")
        delete_run(self.run_dir)
        remaining = self.runs()
        self.open_run(remaining[0] if remaining else "arena")

    @staticmethod
    def runs() -> list[str]:
        return sorted(p.parent.name for p in RUNS_DIR.glob("[!.]*/settings.json"))

    @property
    def testing(self) -> bool:
        return self.test is not None and not self.test.done()

    def set_course(self, course: str) -> None:
        """Changes where the ants on screen walk. Training stays on the run's own course."""
        self.course = course
        self.world.course = course
        self.restart_episodes()

    def start_test(self) -> None:
        if self.testing:
            raise Problem("A test is already running")
        if not snapshots(self.run_dir):
            raise Problem("Train this ant first, then test it")
        if self.unusable:
            raise Problem(self.unusable)
        path = nearest_snapshot(snapshots(self.run_dir), self.pinned)
        self.test_run = self.run
        self.test = asyncio.create_task(self.run_test(self.run, self.run_dir, snapshot_step(path)))

    async def run_test(self, run: str, run_dir: Path, step: int) -> None:
        """Scores a snapshot on every course, in its own process."""
        process = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "evaluate.py"), "--run", run, "--step", str(step),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            scores = {}
            async for line in process.stdout:
                result = json.loads(line)
                scores[result.pop("course")] = result
                settings.write(run_dir / "scores.json", scores)
                await self.broadcast(self.status())
            errors = (await process.stderr.read()).decode()
            if await process.wait():
                print(errors, file=sys.stderr)
                reason = "The test failed. Details are in the terminal"
                await self.broadcast({"type": "problem", "text": reason})
        finally:
            if process.returncode is None:
                process.kill()

    def scores(self) -> dict:
        try:
            return json.loads((self.run_dir / "scores.json").read_text())
        except FileNotFoundError:
            return {}

    @property
    def training(self) -> bool:
        # The trainer needs a few seconds to load before it locks the run.
        starting = self.trainer_run == self.run and self.trainer and self.trainer.poll() is None
        return bool(starting) or is_training(self.run_dir)

    def start_training(self) -> None:
        if self.training:
            return
        if self.unusable:
            raise Problem(self.unusable)
        if self.trainer and self.trainer.poll() is None:
            raise Problem("Another run is still training. Pause it first")
        command = [sys.executable, str(ROOT / "train.py"), "--run", self.run]
        if snapshots(self.run_dir):
            command.append("--resume")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "train.log").open("a") as log:
            # Its own session, so Ctrl-C in the terminal reaches it once, through stop_training.
            self.trainer = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        self.trainer_run = self.run

    def stop_training(self) -> None:
        if self.trainer and self.trainer.poll() is None and self.trainer_run == self.run:
            self.trainer.send_signal(signal.SIGINT)
        elif is_training(self.run_dir):
            raise Problem("Training was started in a terminal. Stop it there with Ctrl-C")

    def trainer_problem(self) -> str | None:
        # Pausing while it is still loading ends it with the signal itself: not a problem.
        if self.trainer is None or self.trainer.poll() in (None, 0, -signal.SIGINT):
            return None
        self.trainer = None
        return f"Training stopped unexpectedly. Details are in runs/{self.trainer_run}/train.log"

    def change_settings(self, values: object) -> None:
        self.settings |= settings.validate(values)
        settings.write(self.run_dir / "settings.json", self.settings)
        self.world.configure(self.settings)
        if self.world.needs_rebuild:
            self.restart_episodes()

    # Simulation

    def restart_episodes(self) -> None:
        self.observations = self.world.reset()
        self.jumped = [True] * len(self.world.ants)
        self.tally = {"targets": 0, "falls": 0, "flips": 0}

    def set_ant_count(self, count: int) -> None:
        self.world = World(self.settings, self.course, count)
        self.restart_episodes()

    async def update_brain(self) -> None:
        """Loads the network to show: the live one, or the snapshot picked on the curve."""
        run_dir, pinned = self.run_dir, self.pinned
        available = snapshots(run_dir)
        if not available or self.unusable:
            return
        live = run_dir / "live.pt"
        if pinned is None and live.exists():
            wanted, load = (live, live.stat().st_mtime_ns), lambda: Brain.live(run_dir)
        else:
            path = nearest_snapshot(available, pinned)
            wanted, load = (path, 0), lambda: Brain(path)
        if wanted == self.brain_file:
            return
        try:
            brain = await asyncio.to_thread(load)
        except IncompatibleRun as error:
            if run_dir == self.run_dir:
                self.unusable = str(error)
            raise Problem(str(error)) from error
        except FileNotFoundError:
            if run_dir.exists():
                raise
            return  # deleted while it was loading
        # The person may have picked something else while this was loading.
        if (run_dir, pinned) == (self.run_dir, self.pinned):
            self.brain, self.brain_file = brain, wanted

    def tick(self) -> dict:
        world = self.world
        actions = np.zeros((len(world.ants), 8))
        if self.brain:
            actions = self.brain.act(np.stack(self.observations))
        ants = []
        reached = [ant.targets_reached for ant in world.ants]
        results = world.step(actions)
        poses = np.hstack([world.data.xpos[1:], world.data.xquat[1:]])
        poses = poses.reshape(len(world.ants), -1).round(4)
        for i, (ant, result) in enumerate(zip(world.ants, results, strict=True)):
            self.observations[i], _, terminated, truncated, info = result
            self.tally["targets"] += ant.targets_reached - reached[i]
            ants.append({
                "bodies": poses[i].tolist(),
                "target": ant.target.round(3).tolist(),
                "jumped": self.jumped[i],
            })
            self.jumped[i] = terminated or truncated
            if self.jumped[i]:
                self.tally["falls"] += info["episode_result"]["fell"]
                self.tally["flips"] += info["episode_result"]["flipped"]
                self.observations[i] = world.restart(ant)
        return {"type": "frame", "ants": ants}

    def push(self) -> None:
        for ant in self.world.ants:
            angle = self.world.rng.uniform(-math.pi, math.pi)
            ant.qvel[:2] += PUSH_SPEED * np.array([math.cos(angle), math.sin(angle)])

    # Messages

    def world_message(self) -> dict:
        """Shapes to draw, taken from the physics model so that both always agree."""
        world = self.world
        model = world.model
        per_ant = (model.nbody - 1) // len(world.ants)
        floor = model.geom("floor").id
        geoms = [
            {
                "body": int(model.geom_bodyid[i]) - 1,  # -1: part of the course
                "shape": mujoco.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_"),
                "size": model.geom_size[i].tolist(),
                "position": model.geom_pos[i].tolist(),
                "rotation": model.geom_quat[i].tolist(),
            }
            for i in range(model.ngeom)
            if i != floor and model.geom_bodyid[i] <= per_ant  # one ant is enough to draw all
        ]
        return {
            "type": "world",
            "ants": len(world.ants),
            "course": self.course,
            "size": (world.half_size * 2).tolist(),
            "targetRadius": TARGET_RADIUS,
            "dt": world.dt,
            "geoms": [g for g in geoms if g["body"] >= 0],
            "props": [g for g in geoms if g["body"] < 0],
        }

    @staticmethod
    def course_list() -> dict:
        """Names and plans of the courses, for the picker."""
        width = settings.DEFAULTS["arena_size"]
        plans = {name: lay_out(name, width) for name in COURSES}
        return {
            name: {
                "label": course.label,
                "help": course.help,
                "half": plans[name].half.tolist(),
                "pillars": plans[name].pillars.tolist(),
                "pillarRadius": PILLAR_RADIUS,
                "slabs": plans[name].slabs.tolist(),
            }
            for name, course in COURSES.items()
        }

    def status(self) -> dict:
        return {
            "type": "status",
            "run": self.run,
            "runs": self.runs(),
            "saved": self.run_dir.exists(),
            "training": self.training,
            "trainedOn": self.info["course"],
            "parent": self.info["parent"],
            "parentStep": self.info["parent_step"],
            "course": self.course,
            "scores": self.scores(),
            "testing": self.testing,
            "tally": self.tally,
            "snapshots": [snapshot_step(p) for p in snapshots(self.run_dir)],
            "shown": self.brain.step if self.brain else None,
            "pinned": self.pinned is not None,
            "speed": self.speed,
            "ants": len(self.world.ants),
            "settings": self.settings,
        }

    def read_metrics(self, start: int = 0) -> tuple[list[dict], int]:
        try:
            with (self.run_dir / "metrics.jsonl").open("rb") as file:
                file.seek(start)
                data = file.read()
        except FileNotFoundError:
            return [], start
        complete = data[: data.rfind(b"\n") + 1]  # the trainer may be mid-line
        return [json.loads(line) for line in complete.splitlines()], start + len(complete)

    def welcome(self) -> list[dict]:
        rows, _ = self.read_metrics()
        controls = {name: vars(s) for name, s in settings.SETTINGS.items()}
        return [
            {"type": "controls", "controls": controls, "courses": self.course_list()},
            self.world_message(),
            {"type": "metrics", "reset": True, "rows": rows},
            self.status(),
        ]

    async def broadcast(self, message: dict) -> None:
        text = json.dumps(message)
        for client in list(self.clients):
            try:
                await asyncio.wait_for(client.send_text(text), timeout=1)
            except (WebSocketDisconnect, RuntimeError, TimeoutError):
                self.clients.discard(client)

    async def handle(self, message: dict) -> None:
        run, model = self.run, self.world.model
        match message:
            case {"type": "settings", "values": values}:
                self.change_settings(values)
            case {"type": "target", "x": int() | float() as x, "y": int() | float() as y}:
                if math.isfinite(x) and math.isfinite(y):
                    for ant in self.world.ants:
                        ant.place_target([x, y])
            case {"type": "ants", "count": int(count)} if 1 <= count <= MAX_ANTS:
                self.set_ant_count(count)
            case {"type": "watch", "step": int() | None as step}:
                self.pinned = step
                await self.update_brain()
            case {"type": "speed", "value": value} if value in SPEEDS:
                self.speed = value
            case {"type": "push"}:
                self.push()
            case {"type": "restart"}:
                self.restart_episodes()
            case {"type": "train"}:
                self.start_training()
            case {"type": "pause"}:
                self.stop_training()
            case {"type": "open_run", "name": str(name)}:
                self.open_run(name)
            case {
                "type": "new_run", "name": str(name), "course": str(course),
                "parent": str() | None as parent, "step": int() | None as step,
            }:
                self.new_run(name, course, parent, step)
            case {"type": "delete_run", "name": str(name)}:
                self.delete_run(name)
            case {"type": "course", "name": str(name)} if name in COURSES:
                self.set_course(name)
            case {"type": "test"}:
                self.start_test()
            case _:
                raise Problem("The app sent something the server does not understand")
        if self.world.model is not model:
            await self.broadcast(self.world_message())
        if self.run != run:
            rows, self.metrics_offset = self.read_metrics()
            await self.broadcast({"type": "metrics", "reset": True, "rows": rows})
        await self.broadcast(self.status())

    # Background loops

    async def simulate(self) -> None:
        next_tick = time.perf_counter()
        while True:
            if not self.clients:
                await asyncio.sleep(0.2)
                continue
            await self.broadcast(self.tick())
            now = time.perf_counter()
            next_tick = max(next_tick + self.world.dt / self.speed, now - 0.05)
            await asyncio.sleep(max(0, next_tick - now))

    async def report(self) -> None:
        _, self.metrics_offset = self.read_metrics()
        while True:
            await asyncio.sleep(1)
            if not self.clients:
                continue
            try:
                await self.update_brain()
            except Problem as problem:
                await self.broadcast({"type": "problem", "text": str(problem)})
            rows, self.metrics_offset = self.read_metrics(self.metrics_offset)
            if rows:
                await self.broadcast({"type": "metrics", "reset": False, "rows": rows})
            if problem := self.trainer_problem():
                await self.broadcast({"type": "problem", "text": problem})
            await self.broadcast(self.status())


def create_app(studio: Studio) -> Starlette:
    async def socket(websocket: WebSocket) -> None:
        # Browsers let any site open a socket to localhost: accept only our own page.
        origin = urlsplit(websocket.headers.get("origin", "")).netloc
        if origin != websocket.headers.get("host"):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        for message in studio.welcome():
            await websocket.send_json(message)
        studio.clients.add(websocket)
        try:
            while True:
                try:
                    message = json.loads(await websocket.receive_text())
                    await studio.handle(message)
                except (Problem, json.JSONDecodeError) as error:
                    await websocket.send_json({"type": "problem", "text": str(error)})
        except WebSocketDisconnect:
            pass
        finally:
            studio.clients.discard(websocket)

    @contextlib.asynccontextmanager
    async def lifespan(_):
        tasks = [asyncio.create_task(studio.simulate()), asyncio.create_task(studio.report())]
        for task in tasks:
            task.add_done_callback(crash_loudly)
        yield
        for task in tasks:
            task.cancel()
        if studio.test:
            studio.test.cancel()
        if studio.trainer and studio.trainer.poll() is None:
            print("Saving and stopping training...")
            studio.trainer.send_signal(signal.SIGINT)
            studio.trainer.wait(timeout=60)

    return Starlette(
        routes=[
            WebSocketRoute("/ws", socket),
            Mount("/", StaticFiles(directory=ROOT / "web", html=True)),
        ],
        middleware=[
            Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        ],
        lifespan=lifespan,
    )


def crash_loudly(task: asyncio.Task) -> None:
    """A background loop never ends by itself: if one fails, stop instead of freezing silently."""
    if not task.cancelled() and task.exception():
        task.print_stack()
        signal.raise_signal(signal.SIGINT)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="arena", help="run to open, saved in runs/<name>")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    try:
        studio = Studio(args.run)
    except Problem as problem:
        p.error(str(problem))
    print(f"Open http://localhost:{args.port}")
    uvicorn.run(create_app(studio), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
