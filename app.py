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
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.routing import Mount, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

import settings
from arena import TARGET_RADIUS, AntArena
from common import RUNS_DIR, is_training, run_folder, snapshot_step, snapshots

ROOT = Path(__file__).parent
SPEEDS = (0.25, 1, 2)
MAX_ANTS = 20
PUSH_SPEED = 4.0  # m/s added sideways by a push


class Problem(Exception):
    """An error worth showing to the person using the app."""


def load_policy(path: Path) -> tuple[PPO, VecNormalize]:
    normalize = VecNormalize.load(str(path / "normalize.pkl"), DummyVecEnv([AntArena]))
    normalize.training = False
    return PPO.load(path / "model.zip", device="cpu"), normalize


class Studio:
    """The ants shown to every connected browser, and the trainer behind them.

    Each ant has its own platform, and all of them are driven by the same network.
    """

    def __init__(self, run: str):
        self.clients: set[WebSocket] = set()
        self.trainer: subprocess.Popen | None = None
        self.trainer_run = ""
        self.speed = 1
        self.envs = [AntArena()]
        self.open_run(run)

    # Runs and training

    def open_run(self, name: str) -> None:
        try:
            self.run_dir = run_folder(name)
        except ValueError as error:
            raise Problem(str(error)) from error
        self.run = name
        self.settings = settings.read(self.run_dir / "settings.json")
        self.policy: tuple[PPO, VecNormalize] | None = None
        self.shown: Path | None = None
        self.pinned: int | None = None  # step of the snapshot being watched, None = newest
        self.metrics_offset = 0
        for env in self.envs:
            env.configure(self.settings)
        self.restart_episodes()

    def new_run(self, name: str) -> None:
        try:
            folder = run_folder(name)
        except ValueError as error:
            raise Problem(str(error)) from error
        if folder.exists():
            raise Problem(f"A run called {name} already exists")
        settings.write(folder / "settings.json", self.settings)
        self.open_run(name)

    @property
    def training(self) -> bool:
        # The trainer needs a few seconds to load before it locks the run.
        starting = self.trainer_run == self.run and self.trainer and self.trainer.poll() is None
        return bool(starting) or is_training(self.run_dir)

    def start_training(self) -> None:
        if self.training:
            return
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
        if self.trainer is None or self.trainer.poll() in (None, 0):
            return None
        self.trainer = None
        return f"Training stopped unexpectedly. Details are in runs/{self.trainer_run}/train.log"

    def change_settings(self, values: object) -> None:
        self.settings |= settings.validate(values)
        settings.write(self.run_dir / "settings.json", self.settings)
        for env in self.envs:
            env.configure(self.settings)
        if self.envs[0].needs_rebuild:
            self.restart_episodes()

    # Simulation

    def restart_episodes(self) -> None:
        self.observations = [env.reset()[0] for env in self.envs]
        self.jumped = [True] * len(self.envs)

    def set_ant_count(self, count: int) -> None:
        self.envs = self.envs[:count]
        self.envs += [AntArena(self.settings) for _ in range(count - len(self.envs))]
        self.restart_episodes()

    def wanted_snapshot(self) -> Path | None:
        available = snapshots(self.run_dir)
        if not available:
            return None
        if self.pinned is None:
            return available[-1]
        return min(available, key=lambda path: abs(snapshot_step(path) - self.pinned))

    async def update_policy(self) -> None:
        path = self.wanted_snapshot()
        if path and path != self.shown:
            policy = await asyncio.to_thread(load_policy, path)
            if path.parent.parent == self.run_dir:  # the run may have changed while loading
                self.policy, self.shown = policy, path

    def tick(self) -> dict:
        actions = np.zeros((len(self.envs), 8))
        if self.policy:
            model, normalize = self.policy
            batch = normalize.normalize_obs(np.stack(self.observations))
            actions, _ = model.predict(batch, deterministic=True)
        ants = []
        for i, env in enumerate(self.envs):
            self.observations[i], _, terminated, truncated, _ = env.step(actions[i])
            pose = np.hstack([env.data.xpos[1:], env.data.xquat[1:]])
            ants.append({
                "bodies": pose.ravel().round(4).tolist(),
                "target": env.target.round(3).tolist(),
                "jumped": self.jumped[i],
            })
            self.jumped[i] = terminated or truncated
            if self.jumped[i]:
                self.observations[i], _ = env.reset()
        return {"type": "frame", "ants": ants}

    def push(self) -> None:
        for env in self.envs:
            angle = env.np_random.uniform(-math.pi, math.pi)
            env.data.qvel[:2] += PUSH_SPEED * np.array([math.cos(angle), math.sin(angle)])

    # Messages

    def world(self) -> dict:
        """Shapes to draw, taken from the physics model so that both always agree."""
        env = self.envs[0]
        model = env.model
        floor = model.geom("floor").id
        return {
            "type": "world",
            "ants": len(self.envs),
            "size": env.half_size * 2,
            "targetRadius": TARGET_RADIUS,
            "dt": env.dt,
            "geoms": [
                {
                    "body": int(model.geom_bodyid[i]) - 1,
                    "shape": mujoco.mjtGeom(model.geom_type[i]).name.removeprefix("mjGEOM_"),
                    "size": model.geom_size[i].tolist(),
                    "position": model.geom_pos[i].tolist(),
                    "rotation": model.geom_quat[i].tolist(),
                }
                for i in range(model.ngeom)
                if i != floor
            ],
        }

    def status(self) -> dict:
        return {
            "type": "status",
            "run": self.run,
            "runs": sorted(p.parent.name for p in RUNS_DIR.glob("*/settings.json")),
            "training": self.training,
            "snapshots": [snapshot_step(p) for p in snapshots(self.run_dir)],
            "shown": snapshot_step(self.shown) if self.shown else None,
            "pinned": self.pinned is not None,
            "speed": self.speed,
            "ants": len(self.envs),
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
            {"type": "controls", "controls": controls},
            self.world(),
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
        run, world = self.run, (self.envs[0].model, len(self.envs))
        match message:
            case {"type": "settings", "values": values}:
                self.change_settings(values)
            case {
                "type": "target", "ant": int(ant),
                "x": int() | float() as x, "y": int() | float() as y,
            } if 0 <= ant < len(self.envs):
                if math.isfinite(x) and math.isfinite(y):
                    self.envs[ant].place_target([x, y])
            case {"type": "ants", "count": int(count)} if 1 <= count <= MAX_ANTS:
                self.set_ant_count(count)
            case {"type": "watch", "step": int() | None as step}:
                self.pinned = step
                await self.update_policy()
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
            case {"type": "new_run", "name": str(name)}:
                self.new_run(name)
            case _:
                raise Problem("The app sent something the server does not understand")
        if (self.envs[0].model, len(self.envs)) != world:
            await self.broadcast(self.world())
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
            next_tick = max(next_tick + self.envs[0].dt / self.speed, now - 0.05)
            await asyncio.sleep(max(0, next_tick - now))

    async def report(self) -> None:
        _, self.metrics_offset = self.read_metrics()
        while True:
            await asyncio.sleep(1)
            if not self.clients:
                continue
            await self.update_policy()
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
