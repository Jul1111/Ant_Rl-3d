# Ant RL 3D

A four-legged ant learns to walk with deep reinforcement learning. Watch it learn live in 3D, change its rewards or its body while it trains, then see how it copes on courses it has never met.

![The app: ants on a course, the course list with scores on the right, the learning curve below](docs/app.png)

## Quick start

Needs macOS or Linux, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Jul1111/Ant_Rl-3d.git
cd Ant_Rl-3d
uv run app.py
```

Open <http://localhost:8000> and select **Start training**.

## What you can do

- **Train a brain** and watch it live. The ants on screen get the network after each of its updates.
- **Try it on other courses** without training it again, or score it on all of them with **Test on every course**.
- **Teach it more:** train a copy on a new course. The original stays as it was.
- **Train on every course at once:** choose **Every course** for a new brain or a copy, and each try takes place on a random course.
- **Keep things tidy:** delete the brains you no longer need.
- **Watch up to 20 ants at once.** They share a platform and a brain, and wear the colour of their own target. They pass through each other like ghosts, so none can knock another over.
- **Change the rules while it trains:** rewards, learning rate, exploration, leg length, platform width and gravity.
- **Go back in time:** drag along the learning curve to watch the ant as it was at that point. You can test or copy it from there, which helps when training has made it worse.
- **Interfere:** click the platform to send the ants there, push them, or slow time down.

### Courses

| Course | Difficulty |
|---|---|
| Open platform | Flat ground |
| Beam | A walkway 3 m wide |
| Pillars | Columns to walk around |
| Rough ground | Slabs up to 14 cm high |
| Ice | A quarter of the usual grip |
| Moving target | The target moves at 1 m/s |

The ant senses every course through the same 33 numbers, which is why one brain can try them all. It does not see everything: slabs and ice can only be felt.

## How it works

```mermaid
flowchart LR
    Browser["Browser<br>Three.js view and controls"] <-->|WebSocket| App["app.py<br>1 to 20 ants at real speed"]
    App -->|settings.json| Train["train.py<br>8 ants at full speed"]
    Train -->|network after each update, metrics| App
```

Training runs in its own process, so it is never held to real-time speed. The ants on screen are not the training ones, which move too fast to follow: they run at real speed, with the network refreshed after each of its updates, every second or two.

| File | Role |
|---|---|
| `arena.py` | The world: physics, observations, rewards, falls |
| `courses.py` | The courses |
| `settings.py` | Everything adjustable while training, with limits |
| `train.py` | PPO training, snapshots, resuming |
| `brain.py` | Loads a trained network |
| `evaluate.py` | Scores a network on every course |
| `app.py` | Local server and live simulation |
| `web/` | 3D view and controls, no build step |

### The task

The ant must reach a target, then the next one, for up to 50 seconds. The episode ends early if it falls off or flips over.

- **Sees** 33 numbers, all from its own point of view: its height, tilt, joints and speeds, the target's direction and distance, and how much free ground there is on each side.
- **Controls** the torque of its 8 joints, 20 times per second.
- **Earns** points for approaching and reaching targets and for staying upright. It loses points for effort, and for falling off or flipping over.

The platform is a solid box. The standard `Ant-v5` floor is a MuJoCo plane, which is endless for the physics even where nothing is drawn, so an ant there can never fall.

## Training without the app

```bash
uv run train.py --run my-run            # Ctrl-C saves and stops
uv run train.py --run my-run --resume
uv run train.py --run on-ice --copy my-run --course ice
uv run train.py --run mixed --copy my-run --course all
uv run evaluate.py --run my-run
uv run tensorboard --logdir runs
```

Runs are stored in `runs/`, which Git ignores. Only open runs you trust: snapshots use Python's pickle format, which can execute code when loaded.

## Development

```bash
uv run pytest
uv run ruff check .
```

The app only accepts connections from your own computer.

## Credits

Built with [MuJoCo](https://mujoco.org), [Gymnasium](https://gymnasium.farama.org), [Stable-Baselines3](https://stable-baselines3.readthedocs.io) and [Three.js](https://threejs.org). Three.js (MIT) and the Barlow typeface (OFL) are included, with their licences.

[MIT licence](LICENSE)
