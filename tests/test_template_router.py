"""Tests for the /template/run upload endpoint's optional logo field.

Uses a standalone FastAPI app (not main.py's app) so importing this test module
doesn't trigger main.py's module-level Whisper model load.
"""
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch, tmp_path):
    import template.router as router_mod

    monkeypatch.setattr(router_mod, "UPLOADS_DIR", tmp_path)

    async def _noop_pipeline(job, cfg):
        pass

    monkeypatch.setattr(router_mod, "run_pipeline", _noop_pipeline)

    app = FastAPI()
    app.include_router(router_mod.router)
    return TestClient(app)


def test_run_with_logo_sets_job_logo_path(client):
    resp = client.post(
        "/template/run",
        files={
            "file": ("clip.mp4", b"fakevideobytes", "video/mp4"),
            "logo": ("brand.png", b"fakepngbytes", "image/png"),
        },
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    from template.jobs import store
    job = store.get(job_id)
    assert job.logo_path is not None
    assert Path(job.logo_path).read_bytes() == b"fakepngbytes"


def test_run_without_logo_leaves_job_logo_path_none(client):
    resp = client.post(
        "/template/run",
        files={"file": ("clip.mp4", b"fakevideobytes", "video/mp4")},
    )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    from template.jobs import store
    job = store.get(job_id)
    assert job.logo_path is None


def test_run_rejects_unsupported_logo_extension(client):
    resp = client.post(
        "/template/run",
        files={
            "file": ("clip.mp4", b"fakevideobytes", "video/mp4"),
            "logo": ("virus.exe", b"nope", "application/octet-stream"),
        },
    )
    assert resp.status_code == 400
