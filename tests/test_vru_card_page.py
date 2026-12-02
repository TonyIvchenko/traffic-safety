from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient


def load_module():
    module_path = Path(__file__).resolve().parents[1] / "src" / "main.py"
    spec = importlib.util.spec_from_file_location("traffic_safety_main", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_vru_card_page_renders_shell_and_assets():
    client = TestClient(MODULE.api)
    response = client.get("/vru-card")

    assert response.status_code == 200
    body = response.text
    # Same section skeleton as the all-crash model card (shared controller).
    assert 'id="card-shell"' in body
    assert 'id="card-details"' in body
    assert 'id="card-calibration"' in body
    assert 'id="card-caveats"' in body
    # It reuses the model-card stylesheet + controller.
    assert "model-card.css" in body
    assert "model-card.js" in body
    # The config steers the shared controller at the VRU card JSON.
    assert "/vru/card" in body
    assert 'href="/v1/vru/card"' in body
    # And it links back to the all-crash model card.
    assert 'href="/model-card"' in body


def test_vru_card_shares_the_model_card_assets():
    # No new static files: the VRU page is served by the existing model-card assets.
    client = TestClient(MODULE.api)
    js = client.get("/traffic-safety-static/model-card.js")
    assert js.status_code == 200
    assert "card_path" in js.text  # the parametrized fetch path
