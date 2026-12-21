import json

import pytest

from dashboard import app as app_module


@pytest.fixture()
def client(monkeypatch, tmp_path):
    # Point run discovery at an empty dir so tests never touch real checkpoints.
    monkeypatch.setattr(app_module, "RUNS_DIR", tmp_path)
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_index_serves_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "42" in resp.get_data(as_text=True)


def test_runs_empty(client):
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    assert resp.get_json() == {"runs": [], "loaded_checkpoint": None}


def test_system_endpoint(client):
    resp = client.get("/api/system")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "gpu" in body and "torch" in body


def test_generate_requires_checkpoint_and_prompt(client):
    assert client.post("/api/generate", json={}).status_code == 400
    assert client.post("/api/generate", json={"checkpoint": "ckpt_1.pt"}).status_code == 400


def test_generate_unknown_checkpoint(client):
    resp = client.post("/api/generate", json={"checkpoint": "nope.pt", "prompt": "hi"})
    assert resp.status_code == 404


def test_tokenize_requires_text(client):
    assert client.post("/api/tokenize", json={}).status_code == 400


def test_run_metrics_missing(client):
    assert client.get("/api/runs/nope/metrics").status_code == 404


def test_run_summary_from_metrics(monkeypatch, tmp_path):
    run_dir = tmp_path / "demo"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"type": "step", "step": 10, "loss": 5.5, "lr": 3e-4,
                    "tokens_per_sec": 1000.0, "peak_vram_gb": 5.5}) + "\n"
        + json.dumps({"type": "val", "step": 10, "perplexity": 123.4}) + "\n",
        encoding="utf-8",
    )
    (run_dir / "ckpt_10.pt").write_bytes(b"fake")
    summary = app_module._summarize_run(run_dir)
    assert summary["metrics"]["last_loss"] == 5.5
    assert summary["metrics"]["last_perplexity"] == 123.4
    assert summary["checkpoints"][0]["step"] == 10
