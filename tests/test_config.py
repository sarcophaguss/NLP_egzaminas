"""Smoke tests for Step 1 configuration and data loading."""

from src.config import load_config, resolve_path


def test_config_loads_and_resolves_raw_data():
    cfg = load_config()
    assert cfg["topic"] == "H01"
    assert cfg["supported_language"] == "lt"
    raw_path = resolve_path(cfg["data"]["raw_path"])
    assert raw_path.exists()
