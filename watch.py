"""3D viewer: plays the newest snapshot of a run at real speed, reloading as training goes."""

import argparse
import time
from pathlib import Path

import glfw
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from common import RUNS_DIR, make_env, snapshot_step, snapshots


class WindowClosed(Exception):
    pass


def update_window(env, title: str | None = None) -> None:
    """Sets the window title, and raises WindowClosed if the user closed the window."""
    renderer = getattr(env.unwrapped, "mujoco_renderer", None)
    window = getattr(getattr(renderer, "viewer", None), "window", None)
    if window is None:
        return
    # Checked before each step: Gymnasium would keep drawing in the closed window.
    if glfw.window_should_close(window):
        raise WindowClosed
    if title:
        glfw.set_window_title(window, title)


def load(path: Path, venv: DummyVecEnv) -> tuple[PPO, VecNormalize]:
    # The policy only makes sense with the observation scaling it was trained with.
    normalize = VecNormalize.load(str(path / "normalize.pkl"), venv)
    normalize.training = False
    return PPO.load(path / "model.zip", device="cpu"), normalize


def play(env, model: PPO, normalize: VecNormalize, seconds: float) -> tuple[float, float]:
    """Plays one episode. Returns (seconds survived, metres walked forward)."""
    dt = env.unwrapped.dt
    obs, info = env.reset()
    start_x = info["x_position"]
    steps = 0
    next_frame = time.perf_counter()
    for _ in range(int(seconds / dt)):
        update_window(env)
        action, _ = model.predict(normalize.normalize_obs(obs), deterministic=True)
        obs, _, terminated, truncated, info = env.step(
            np.clip(action, env.action_space.low, env.action_space.high)
        )
        steps += 1
        next_frame = max(next_frame + dt, time.perf_counter() - dt)
        time.sleep(max(0.0, next_frame - time.perf_counter()))
        if terminated or truncated:
            break
    return steps * dt, info["x_position"] - start_x


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="ant", help="run name, saved in runs/<name>")
    p.add_argument("--seconds", type=float, default=15, help="longest episode shown")
    p.add_argument("--replay", action="store_true",
                   help="show the whole learning history, from first to last snapshot")
    p.add_argument("--replay-count", type=int, default=10, help="snapshots shown by --replay")
    p.add_argument("--headless", action="store_true", help="no window, only print results")
    p.add_argument("--episodes", type=int, default=0, help="stop after N episodes (0 = never)")
    args = p.parse_args()

    run_dir = RUNS_DIR / args.run
    while not snapshots(run_dir):
        print("Waiting for the first snapshot...", flush=True)
        time.sleep(2)

    env = make_env(render_mode=None if args.headless else "human")
    # VecNormalize needs an environment to attach to; this one is never stepped.
    venv = DummyVecEnv([make_env])

    history: list[Path] = []
    if args.replay:
        every = snapshots(run_dir)
        picks = np.linspace(0, len(every) - 1, min(args.replay_count, len(every)))
        history = [every[int(i)] for i in picks]

    current = model = normalize = None
    shown = 0
    try:
        while True:
            if args.replay:
                if shown == len(history):
                    break
                path = history[shown]
            else:
                path = snapshots(run_dir)[-1]
            if path != current:
                model, normalize = load(path, venv)
                current = path
                update_window(env, f"Ant - {snapshot_step(path):,} training steps")
            survived, distance = play(env, model, normalize, args.seconds)
            print(f"[viewer] step {snapshot_step(path):>10,} | "
                  f"survived {survived:4.1f}s | walked {distance:+6.1f} m", flush=True)
            shown += 1
            if args.episodes and shown >= args.episodes:
                break
    except (KeyboardInterrupt, WindowClosed):
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
