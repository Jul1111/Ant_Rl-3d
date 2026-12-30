# Ant RL 3D

A four-legged ant learns to walk with deep reinforcement learning, on a platform it can fall from. Watch it live in 3D and change its rewards, its body or its world while it trains.

![The app: the ant on its platform, live settings on the right, learning curve below](docs/app.png)

## Quick start

Needs macOS or Linux, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Jul1111/Ant_Rl-3d.git
cd Ant_Rl-3d
uv run app.py
```

Open <http://localhost:8000> and select **Start training**.

## What you can do

- **Move the target:** click anywhere on a platform.
- **Change the training:** adjust rewards, learning rate and exploration. Training picks up changes within seconds.
- **Change the ant or its world:** leg length, platform width and gravity.
- **Go back in time:** drag along the learning curve to watch the ant as it was at that point.
- **Watch up to 20 ants at once:** each has its own platform and target, and all share the same network.
- **Test its balance:** push it, or slow time down.
- **Compare ideas:** each run keeps its own settings, history and snapshots.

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
| `settings.py` | Everything adjustable while training, with limits |
| `train.py` | PPO training, snapshots, resuming |
| `app.py` | Local server and live simulation |
| `web/` | 3D view and controls, no build step |

### The task

The ant must reach a target, then the next one, for up to 50 seconds. The episode ends early if it falls off or flips over.

- **Sees** 33 numbers, all from its own point of view: its height, tilt, joints and speeds, the target's direction and distance, and how much platform is left on each side.
- **Controls** the torque of its 8 joints, 20 times per second.
- **Earns** points for approaching and reaching targets and for staying upright. It loses points for effort, and for falling off or flipping over.

The platform is a solid box. The standard `Ant-v5` floor is a MuJoCo plane, which is endless for the physics even where nothing is drawn, so an ant there can never fall.

## Training without the app

```bash
uv run train.py --run my-run            # Ctrl-C saves and stops
uv run train.py --run my-run --resume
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
