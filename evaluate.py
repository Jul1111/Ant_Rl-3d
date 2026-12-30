"""Test a trained ant on every course: one line of JSON per course."""

import argparse
import json

import numpy as np

import settings
from arena import AntArena
from brain import Brain, IncompatibleRun
from common import run_folder, snapshot_step, snapshots
from courses import COURSES


def score(brain: Brain, course: str, values: dict[str, float], episodes: int) -> dict:
    """Average over full episodes, all starting from fixed seeds so that scores compare."""
    envs = [AntArena(values, course) for _ in range(episodes)]
    observations = [env.reset(seed=1000 + i)[0] for i, env in enumerate(envs)]
    results = {}
    while len(results) < episodes:
        running = [i for i in range(episodes) if i not in results]
        actions = brain.act(np.stack([observations[i] for i in running]))
        for i, action in zip(running, actions, strict=True):
            observations[i], _, terminated, truncated, info = envs[i].step(action)
            if terminated or truncated:
                results[i] = info["episode_result"]
    return {
        "targets": float(np.mean([r["targets"] for r in results.values()])),
        "falls": float(np.mean([r["fell"] for r in results.values()])),
        "flips": float(np.mean([r["flipped"] for r in results.values()])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--step", type=int, help="snapshot to test (default: the newest)")
    p.add_argument("--episodes", type=int, default=16, help="episodes per course")
    args = p.parse_args()
    try:
        run_dir = run_folder(args.run)
        available = snapshots(run_dir)
        if not available:
            p.error(f"{args.run} has not been trained yet")
        wanted = snapshot_step(available[-1]) if args.step is None else args.step
        brain = Brain(min(available, key=lambda path: abs(snapshot_step(path) - wanted)))
    except (ValueError, IncompatibleRun) as error:
        p.error(str(error))
    values = settings.read(run_dir / "settings.json")
    for course in COURSES:
        result = score(brain, course, values, args.episodes)
        print(json.dumps({"course": course, "step": brain.step} | result), flush=True)


if __name__ == "__main__":
    main()
