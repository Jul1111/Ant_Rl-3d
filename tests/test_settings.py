import settings


def test_invalid_values_are_dropped_and_others_clamped():
    dirty = {"gravity": 999, "fall": -5, "alive": "2", "energy": float("nan")}
    dirty |= {"unknown": 1, "target": True}
    assert settings.validate(dirty) == {"gravity": 20.0, "fall": 0.0}
    assert settings.validate(["not", "a", "dict"]) == {}


def test_round_trip_and_damaged_file(tmp_path):
    path = tmp_path / "settings.json"
    assert settings.read(path) == settings.DEFAULTS
    settings.write(path, settings.DEFAULTS | {"alive": 1.5})
    assert settings.read(path)["alive"] == 1.5
    path.write_text("{broken")
    assert settings.read(path) == settings.DEFAULTS
