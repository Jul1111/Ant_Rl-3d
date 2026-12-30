import json

import numpy as np
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import app
import common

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
        frame = receive(socket, "frame")
        assert len(frame["bodies"]) == 7 * (1 + max(g["body"] for g in world["geoms"]))


def test_settings_are_clamped_saved_and_reshape_the_world(client):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_json({"type": "settings", "values": {"arena_size": 999, "nonsense": 1}})
        assert receive(socket, "world")["size"] == 24
        assert receive(socket, "status")["settings"]["arena_size"] == 24
    saved = json.loads((client.runs / "demo" / "settings.json").read_text())
    assert saved["arena_size"] == 24 and "nonsense" not in saved


@pytest.mark.parametrize("text", [
    "not json", "[]", "3", '{"type": "unknown"}', '{"type": "speed", "value": 1000}',
    '{"type": "new_run", "name": "../outside"}', '{"type": "open_run", "name": "/etc"}',
    '{"type": "target", "x": "a", "y": 1}', '{"type": "watch", "step": "1"}',
])
def test_bad_messages_get_an_explanation_and_the_app_goes_on(client, text):
    with client.websocket_connect("/ws", headers=PAGE) as socket:
        receive(socket, "status")
        socket.send_text(text)
        assert receive(socket, "problem")["text"]
        receive(socket, "frame")


def test_a_push_moves_the_ant(client):
    before = client.studio.env.data.qvel[:2].copy()
    client.studio.push()
    moved = np.linalg.norm(client.studio.env.data.qvel[:2] - before)
    assert moved == pytest.approx(app.PUSH_SPEED)
