import json

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app
import common
from arena import AntArena

URL = "http://localhost"
HOST = {"host": "localhost"}
PAGE = HOST | {"origin": URL}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    studio = app.Studio("demo")
    with TestClient(app.create_app(studio), base_url=URL) as client:
        client.studio, client.runs = studio, tmp_path
        yield client


def receive(socket, kind):
    for _ in range(200):
        message = socket.receive_json()
        if message["type"] == kind:
            return message
    raise AssertionError(f"no {kind} message")


def test_page_is_served_only_under_a_local_name(client):
    assert "Ant RL 3D" in client.get("/").text
    assert client.get("/", headers={"host": "evil.example"}).status_code == 400


@pytest.mark.parametrize("headers", [HOST, HOST | {"origin": "http://evil.example"}])
def test_other_sites_cannot_connect(client, headers):
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws", headers=headers):
        pass


def test_streams_the_world_and_frames(client):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        world = receive(socket, "world")
        [ant] = receive(socket, "frame")["ants"]
        assert len(ant["bodies"]) == 7 * (1 + max(g["body"] for g in world["geoms"]))


def test_settings_are_clamped_saved_and_reshape_the_world(client):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_json({"type": "settings", "values": {"arena_size": 999, "nonsense": 1}})
        assert receive(socket, "world")["size"] == [24, 24]
        assert receive(socket, "status")["settings"]["arena_size"] == 24
    saved = json.loads((client.runs / "demo" / "settings.json").read_text())
    assert saved["arena_size"] == 24 and "nonsense" not in saved


@pytest.mark.parametrize("text", [
    "not json", "[]", "3", '{"type": "unknown"}', '{"type": "speed", "value": 1000}',
    '{"type": "new_run", "name": "../outside", "course": "open", "parent": null, "step": null}',
    '{"type": "new_run", "name": "x", "course": "nowhere", "parent": null, "step": null}',
    '{"type": "new_run", "name": "x", "course": "open", "parent": "missing", "step": null}',
    '{"type": "course", "name": "nowhere"}', '{"type": "test"}',
    '{"type": "open_run", "name": "/etc"}',
    '{"type": "target", "ant": 0, "x": "a", "y": 1}', '{"type": "ants", "count": 21}',
    '{"type": "target", "ant": 1, "x": 1, "y": 1}', '{"type": "ants", "count": 0}',
    '{"type": "watch", "step": "1"}',
])
def test_bad_messages_get_an_explanation_and_the_app_goes_on(client, text):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_text(text)
        assert receive(socket, "problem")["text"]
        receive(socket, "frame")


def test_a_push_moves_the_ant(client):
    [env] = client.studio.envs
    before = env.data.qvel[:2].copy()
    client.studio.push()
    moved = np.linalg.norm(env.data.qvel[:2] - before)
    assert moved == pytest.approx(app.PUSH_SPEED)


def test_many_ants_share_one_network(client, tmp_path):
    env = VecNormalize(DummyVecEnv([AntArena]))
    folder = tmp_path / "step_0000000000"
    PPO("MlpPolicy", env, device="cpu").save(folder / "model.zip")
    env.save(str(folder / "normalize.pkl"))
    studio = client.studio
    studio.brain = app.Brain(folder)

    studio.set_ant_count(20)
    ants = studio.tick()["ants"]
    assert len(ants) == 20
    assert len({tuple(ant["target"]) for ant in ants}) == 20  # each in its own world

    # In identical situations, a shared network makes every ant move identically.
    for env in studio.envs:
        env.reset(seed=1)
    studio.observations = [env._observe() for env in studio.envs]
    ants = studio.tick()["ants"]
    assert all(ant["bodies"] == ants[0]["bodies"] for ant in ants)


def test_changing_the_number_of_ants_updates_the_world(client):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_json({"type": "ants", "count": 10})
        assert receive(socket, "world")["ants"] == 10
        assert len(receive(socket, "frame")["ants"]) == 10


def test_watching_another_course_leaves_training_where_it_is(client):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_json({"type": "course", "name": "beam"})
        world = receive(socket, "world")
        assert world["course"] == "beam" and world["size"][1] == 3
        status = receive(socket, "status")
        assert (status["course"], status["trainedOn"]) == ("beam", "open")
