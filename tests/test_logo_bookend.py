"""Tests for the logo bookend feature (Slazzer bg-removal + intro/outro clips)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Task 1: config ────────────────────────────────────────────────────────────

def test_config_slazzer_key_from_env(monkeypatch):
    monkeypatch.setenv("SLAZZER_API_KEY", "mykey123")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.slazzer_api_key == "mykey123"


def test_config_slazzer_key_missing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    # Delete AFTER reload so load_dotenv doesn't re-inject it from .env
    monkeypatch.delenv("SLAZZER_API_KEY", raising=False)
    cfg = _m.load_config()
    assert cfg.slazzer_api_key is None


def test_config_logo_clip_duration_default(monkeypatch):
    monkeypatch.delenv("TEMPLATE_LOGO_CLIP_DURATION", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.logo_clip_duration == 4.0


def test_config_logo_clip_duration_custom(monkeypatch):
    monkeypatch.setenv("TEMPLATE_LOGO_CLIP_DURATION", "6.0")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.logo_clip_duration == 6.0


def test_config_logo_clip_bg_default(monkeypatch):
    monkeypatch.delenv("TEMPLATE_LOGO_CLIP_BG", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.logo_clip_bg == "black"


# ── Task 2: job step defs ─────────────────────────────────────────────────────

def test_job_has_new_steps():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "bg_remove" in keys
    assert "logo_clips" in keys
    assert "assemble" in keys


def test_job_set_step_bg_remove():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("bg_remove", "done", "background removed")
    assert job.step("bg_remove").status == "done"


def test_job_set_step_logo_clips():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("logo_clips", "skipped", "no logo")
    assert job.step("logo_clips").status == "skipped"


def test_job_set_step_assemble():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("assemble", "running")
    assert job.step("assemble").status == "running"


# ── Task 3: Slazzer bg removal ────────────────────────────────────────────────

def test_slazzer_success(tmp_path):
    from template.providers.logo import remove_background_slazzer

    src = tmp_path / "logo.png"
    src.write_bytes(b"fakepng")
    dst = tmp_path / "logo_transparent.png"

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b"transparentpng"

    with patch("template.providers.logo.httpx.post", return_value=mock_resp) as mock_post:
        result = remove_background_slazzer(src, "testkey", dst)

    assert result is True
    assert dst.read_bytes() == b"transparentpng"
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["headers"] == {"api_key": "testkey"}


def test_slazzer_non_200_returns_false(tmp_path):
    from template.providers.logo import remove_background_slazzer

    src = tmp_path / "logo.png"
    src.write_bytes(b"fakepng")
    dst = tmp_path / "logo_transparent.png"

    mock_resp = MagicMock()
    mock_resp.status_code = 402
    mock_resp.text = "payment required"

    with patch("template.providers.logo.httpx.post", return_value=mock_resp):
        result = remove_background_slazzer(src, "badkey", dst)

    assert result is False
    assert not dst.exists()


def test_slazzer_network_error_returns_false(tmp_path):
    import httpx
    from template.providers.logo import remove_background_slazzer

    src = tmp_path / "logo.png"
    src.write_bytes(b"fakepng")
    dst = tmp_path / "logo_transparent.png"

    with patch("template.providers.logo.httpx.post", side_effect=httpx.TimeoutException("timeout")):
        result = remove_background_slazzer(src, "testkey", dst)

    assert result is False
    assert not dst.exists()


# ── Task 4: create_logo_clip ──────────────────────────────────────────────────

def test_create_logo_clip_command_structure(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"fakepng")
    out = tmp_path / "intro.mp4"

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "gpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        ok, info = steps.create_logo_clip(logo, out, 1920, 1080, duration=4.0, bg="black")

    assert ok is True
    cmd = captured["cmd"]
    assert cmd[0] == "ffmpeg"
    assert "-t" in cmd
    assert cmd[cmd.index("-t") + 1] == "4.0"
    assert any("color=c=black:size=1920x1080:rate=25" in tok for tok in cmd)
    assert str(logo) in cmd
    assert str(out) == cmd[-1]


def test_create_logo_clip_filter_contains_overlay_and_fade(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mp4"
    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "gpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        steps.create_logo_clip(logo, out, 1280, 720, duration=5.0)

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "overlay" in fc
    assert "fade=t=in" in fc
    assert "fade=t=out" in fc
    assert "scale=iw*0.35:-1" in fc


def test_create_logo_clip_returns_false_on_ffmpeg_failure(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mp4"

    with patch.object(steps, "_run_with_fallback", return_value=(False, "ffmpeg error")):
        ok, info = steps.create_logo_clip(logo, out, 1920, 1080)

    assert ok is False
    assert "ffmpeg error" in info


# ── Task 5: assemble_bookend + composite refactor ─────────────────────────────

def test_assemble_bookend_with_audio_uses_audio_concat(tmp_path):
    from template import steps

    intro = tmp_path / "intro.mp4"
    main  = tmp_path / "main.mp4"
    outro = tmp_path / "outro.mp4"
    dst   = tmp_path / "final.mp4"
    for p in (intro, main, outro):
        p.write_bytes(b"x")

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "gpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        ok, _ = steps.assemble_bookend(intro, main, outro, dst, has_audio=True)

    assert ok is True
    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "concat=n=3:v=1:a=1" in fc
    assert "[v][a]" in fc


def test_assemble_bookend_without_audio_skips_audio(tmp_path):
    from template import steps

    intro = tmp_path / "intro.mp4"
    main  = tmp_path / "main.mp4"
    outro = tmp_path / "outro.mp4"
    dst   = tmp_path / "final.mp4"
    for p in (intro, main, outro):
        p.write_bytes(b"x")

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "cpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        ok, _ = steps.assemble_bookend(intro, main, outro, dst, has_audio=False)

    assert ok is True
    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "concat=n=3:v=1:a=0" in fc
    assert "[a]" not in fc


def test_composite_filter_has_no_logo_overlay():
    from template import steps

    cfg = MagicMock()
    cfg.fade_seconds = 1.0
    meta = {"duration_secs": 10.0}

    fc = steps.build_composite_filter(cfg, meta, srt_path=None)

    assert "overlay" not in fc
    assert "[v]" in fc


def test_composite_does_not_accept_logo_path():
    import inspect
    from template import steps

    sig = inspect.signature(steps.composite)
    assert "logo_path" not in sig.parameters
