"""Tests for the keyword-timed logo reveal feature (logo generation + timed pop-in overlay)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Task 1: config ────────────────────────────────────────────────────────────

def test_config_deepai_key_from_env(monkeypatch):
    monkeypatch.setenv("DEEPAI_API_KEY", "mykey123")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.deepai_api_key == "mykey123"


def test_config_deepai_key_missing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    # Delete AFTER reload so load_dotenv doesn't re-inject it from .env
    monkeypatch.delenv("DEEPAI_API_KEY", raising=False)
    cfg = _m.load_config()
    assert cfg.deepai_api_key is None


def test_config_logo_reveal_duration_default(monkeypatch):
    monkeypatch.delenv("TEMPLATE_LOGO_REVEAL_DURATION", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.logo_reveal_duration == 4.0


def test_config_logo_reveal_duration_custom(monkeypatch):
    monkeypatch.setenv("TEMPLATE_LOGO_REVEAL_DURATION", "6.0")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    import importlib, template.config as _m
    importlib.reload(_m)
    cfg = _m.load_config()
    assert cfg.logo_reveal_duration == 6.0


def test_config_no_logo_clip_bg_field():
    import dataclasses
    from template.config import TemplateConfig
    fields = {f.name for f in dataclasses.fields(TemplateConfig)}
    assert "logo_clip_bg" not in fields


# ── Task 2: job step defs ─────────────────────────────────────────────────────

def test_job_has_logo_reveal_step():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_reveal" in keys
    assert "logo_clips" not in keys
    assert "assemble" not in keys


def test_job_set_step_logo_reveal():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("logo_reveal", "done", "at 5.0s (keyword)")
    assert job.step("logo_reveal").status == "done"


# ── Task 3: DeepAI logo generation ─────────────────────────────────────────────

def test_deepai_generate_success(tmp_path):
    from template.providers.logo import DeepAILogoProvider

    out = tmp_path / "logo.png"
    cfg = MagicMock()
    cfg.deepai_api_key = "testkey"

    post_resp = MagicMock()
    post_resp.status_code = 200
    post_resp.json.return_value = {"output_url": "https://deepai.example/logo.png"}

    get_resp = MagicMock()
    get_resp.status_code = 200
    get_resp.content = b"logopng"

    with patch("template.providers.logo.httpx.post", return_value=post_resp) as mock_post, \
         patch("template.providers.logo.httpx.get", return_value=get_resp):
        result = DeepAILogoProvider(cfg).generate("a fox logo", "Acme", out)

    assert result is True
    assert out.read_bytes() == b"logopng"
    assert mock_post.call_args.kwargs["headers"] == {"api-key": "testkey"}


def test_deepai_generate_non_200_returns_false(tmp_path):
    from template.providers.logo import DeepAILogoProvider

    out = tmp_path / "logo.png"
    cfg = MagicMock()
    cfg.deepai_api_key = "badkey"

    post_resp = MagicMock()
    post_resp.status_code = 402
    post_resp.text = "payment required"

    with patch("template.providers.logo.httpx.post", return_value=post_resp):
        result = DeepAILogoProvider(cfg).generate("a fox logo", "Acme", out)

    assert result is False
    assert not out.exists()


def test_deepai_generate_network_error_returns_false(tmp_path):
    import httpx
    from template.providers.logo import DeepAILogoProvider

    out = tmp_path / "logo.png"
    cfg = MagicMock()
    cfg.deepai_api_key = "testkey"

    with patch("template.providers.logo.httpx.post", side_effect=httpx.TimeoutException("timeout")):
        result = DeepAILogoProvider(cfg).generate("a fox logo", "Acme", out)

    assert result is False
    assert not out.exists()


# ── Task 3b: Pollinations logo generation (free, keyless default) ─────────────

def test_pollinations_generate_success(tmp_path):
    from template.providers.logo import PollinationsLogoProvider

    out = tmp_path / "logo.png"
    get_resp = MagicMock()
    get_resp.status_code = 200
    get_resp.content = b"logojpeg"

    with patch("template.providers.logo.httpx.get", return_value=get_resp) as mock_get:
        result = PollinationsLogoProvider().generate("a fox logo", "Acme", out)

    assert result is True
    assert out.read_bytes() == b"logojpeg"
    assert "image.pollinations.ai/prompt/" in mock_get.call_args.args[0]


def test_pollinations_generate_non_200_returns_false(tmp_path):
    from template.providers.logo import PollinationsLogoProvider

    out = tmp_path / "logo.png"
    get_resp = MagicMock()
    get_resp.status_code = 500

    with patch("template.providers.logo.httpx.get", return_value=get_resp):
        result = PollinationsLogoProvider().generate("a fox logo", "Acme", out)

    assert result is False
    assert not out.exists()


def test_pollinations_generate_network_error_returns_false(tmp_path):
    import httpx
    from template.providers.logo import PollinationsLogoProvider

    out = tmp_path / "logo.png"

    with patch("template.providers.logo.httpx.get", side_effect=httpx.TimeoutException("timeout")):
        result = PollinationsLogoProvider().generate("a fox logo", "Acme", out)

    assert result is False
    assert not out.exists()


def test_get_logo_provider_defaults_to_pollinations():
    from template.providers.logo import get_logo_provider, PollinationsLogoProvider

    cfg = MagicMock()
    cfg.logo_provider = ""
    provider = get_logo_provider(cfg)

    assert isinstance(provider, PollinationsLogoProvider)


# ── Task 5: render_logo_reveal_clip ──────────────────────────────────────────

def test_render_logo_reveal_clip_command_structure(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"fakepng")
    out = tmp_path / "reveal_clip.mov"

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, ""

    with patch.object(steps, "_run", side_effect=fake_run):
        ok, info = steps.render_logo_reveal_clip(logo, out, 1920, 1080, duration=4.0, corner="bottom-right")

    assert ok is True
    cmd = captured["cmd"]
    assert cmd[0] == "ffmpeg"
    assert any("size=1920x1080" in tok for tok in cmd)
    assert str(logo) in cmd
    assert str(out) == cmd[-1]
    assert "-c:v" in cmd and cmd[cmd.index("-c:v") + 1] == "qtrle"


def test_render_logo_reveal_clip_filter_contains_shrink_and_fade(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mov"
    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, ""

    with patch.object(steps, "_run", side_effect=fake_run):
        steps.render_logo_reveal_clip(logo, out, 1920, 1080, duration=4.0, corner="top-left")

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "overlay" in fc
    assert "fade=t=in" in fc
    assert "fade=t=out" in fc
    assert "eval=frame" in fc
    assert "yuva420p" in fc


def test_render_logo_reveal_clip_lavfi_background_forces_alpha_format(tmp_path):
    """The lavfi color source must negotiate an alpha-capable pix_fmt itself —
    otherwise libavfilter picks a non-alpha format (e.g. yuv420p) for the
    decoded frames and the requested `@0.0` (transparent) alpha is discarded
    before the later `format=yuva420p` filter_complex step ever sees it,
    leaving the background opaque black instead of transparent.
    """
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mov"
    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, ""

    with patch.object(steps, "_run", side_effect=fake_run):
        steps.render_logo_reveal_clip(logo, out, 1920, 1080, duration=4.0)

    cmd = captured["cmd"]
    f_idx = cmd.index("-f")
    assert cmd[f_idx + 1] == "lavfi"
    assert cmd[f_idx + 2] == "-i"
    lavfi_input = cmd[f_idx + 3]
    assert lavfi_input.startswith("color=c=black@0.0")
    assert lavfi_input.endswith(",format=yuva420p"), (
        "alpha format must be forced inside the lavfi graph itself, not only "
        "in the later filter_complex, or the @0.0 alpha gets discarded"
    )


def test_render_logo_reveal_clip_returns_false_on_ffmpeg_failure(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mov"

    with patch.object(steps, "_run", return_value=(False, "ffmpeg error")):
        ok, info = steps.render_logo_reveal_clip(logo, out, 1920, 1080)

    assert ok is False
    assert "ffmpeg error" in info


# ── Task 6: apply_logo_reveal ──────────────────────────────────────────────────

def test_apply_logo_reveal_command_structure(tmp_path):
    from template import steps

    composited = tmp_path / "composited.mp4"
    composited.write_bytes(b"x")
    reveal_clip = tmp_path / "reveal_clip.mov"
    reveal_clip.write_bytes(b"x")
    out = tmp_path / "final.mp4"

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "gpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        ok, info = steps.apply_logo_reveal(composited, reveal_clip, out, reveal_ts=12.5)

    assert ok is True
    cmd = captured["cmd"]
    assert cmd[0] == "ffmpeg"
    assert "-itsoffset" in cmd
    assert cmd[cmd.index("-itsoffset") + 1] == "12.500"
    assert str(composited) in cmd
    assert str(reveal_clip) in cmd
    assert str(out) == cmd[-1]


def test_apply_logo_reveal_filter_has_eof_pass(tmp_path):
    from template import steps

    composited = tmp_path / "composited.mp4"
    composited.write_bytes(b"x")
    reveal_clip = tmp_path / "reveal_clip.mov"
    reveal_clip.write_bytes(b"x")
    out = tmp_path / "final.mp4"

    captured = {}

    def fake_run(cmd):
        captured["cmd"] = cmd
        return True, "cpu"

    with patch.object(steps, "_run_with_fallback", side_effect=fake_run):
        steps.apply_logo_reveal(composited, reveal_clip, out, reveal_ts=0.0)

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "overlay" in fc
    assert "eof_action=pass" in fc


def test_apply_logo_reveal_returns_false_on_ffmpeg_failure(tmp_path):
    from template import steps

    composited = tmp_path / "composited.mp4"
    reveal_clip = tmp_path / "reveal_clip.mov"
    out = tmp_path / "final.mp4"

    with patch.object(steps, "_run_with_fallback", return_value=(False, "ffmpeg error")):
        ok, info = steps.apply_logo_reveal(composited, reveal_clip, out, reveal_ts=1.0)

    assert ok is False
    assert "ffmpeg error" in info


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


# ── transcribe_srt returns segments ────────────────────────────────────────────

def test_transcribe_srt_returns_segments_on_success(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from template import steps

    fake_segments = [SimpleNamespace(start=0.0, end=2.0, text="hello world")]
    monkeypatch.setattr(steps, "transcribe_segments", lambda path: (fake_segments, None))

    srt_path = tmp_path / "out.srt"
    has_subs, segments = steps.transcribe_srt(tmp_path / "src.mp4", srt_path)

    assert has_subs is True
    assert segments == fake_segments
    assert srt_path.exists()


def test_transcribe_srt_returns_empty_segments_when_no_speech(tmp_path, monkeypatch):
    from template import steps

    monkeypatch.setattr(steps, "transcribe_segments", lambda path: ([], None))

    srt_path = tmp_path / "out.srt"
    has_subs, segments = steps.transcribe_srt(tmp_path / "src.mp4", srt_path)

    assert has_subs is False
    assert segments == []
    assert not srt_path.exists()


# ── find_reveal_timestamp ───────────────────────────────────────────────────────

def _seg(start, text):
    from types import SimpleNamespace
    return SimpleNamespace(start=start, end=start + 2.0, text=text)


def test_find_reveal_timestamp_matches_first_ranked_keyword():
    from template.steps import find_reveal_timestamp

    segments = [
        _seg(0.0, "welcome to the show"),
        _seg(5.0, "today we talk about pizza"),
        _seg(10.0, "and also about bread"),
    ]
    ts, matched = find_reveal_timestamp(["pizza", "bread"], segments, video_duration=20.0)
    assert matched is True
    assert ts == 5.0  # "pizza" is ranked first and found, even though "bread" appears later


def test_find_reveal_timestamp_falls_through_to_lower_ranked_keyword():
    from template.steps import find_reveal_timestamp

    segments = [_seg(0.0, "welcome to the show"), _seg(10.0, "and also about bread")]
    ts, matched = find_reveal_timestamp(["pizza", "bread"], segments, video_duration=20.0)
    assert matched is True
    assert ts == 10.0


def test_find_reveal_timestamp_case_insensitive_whole_word():
    from template.steps import find_reveal_timestamp

    segments = [_seg(3.0, "This CATEGORY is neat"), _seg(8.0, "I love my Cat")]
    ts, matched = find_reveal_timestamp(["cat"], segments, video_duration=20.0)
    assert matched is True
    assert ts == 8.0  # "category" must not match the whole word "cat"


def test_find_reveal_timestamp_no_match_falls_back_to_midpoint():
    from template.steps import find_reveal_timestamp

    segments = [_seg(0.0, "nothing relevant here")]
    ts, matched = find_reveal_timestamp(["spaceship"], segments, video_duration=20.0)
    assert matched is False
    assert ts == 10.0


def test_find_reveal_timestamp_clamps_near_video_end():
    from template.steps import find_reveal_timestamp

    segments = [_seg(19.0, "the pizza is here")]
    ts, matched = find_reveal_timestamp(["pizza"], segments, video_duration=20.0, reveal_duration=4.0)
    assert matched is True
    assert ts == 16.0  # clamped so a 4s reveal window still fits inside a 20s video


def test_find_reveal_timestamp_empty_segments_falls_back_to_midpoint():
    from template.steps import find_reveal_timestamp

    ts, matched = find_reveal_timestamp(["pizza"], [], video_duration=10.0)
    assert matched is False
    assert ts == 5.0
