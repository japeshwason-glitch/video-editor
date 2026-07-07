"""Tests for the keyword-timed logo reveal feature (logo generation + timed pop-in overlay)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Task 1: config ────────────────────────────────────────────────────────────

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


def test_config_no_logo_provider_fields():
    import dataclasses
    from template.config import TemplateConfig
    fields = {f.name for f in dataclasses.fields(TemplateConfig)}
    assert "logo_provider" not in fields
    assert "deepai_api_key" not in fields


# ── Task 2: job step defs ─────────────────────────────────────────────────────

def test_job_has_logo_reveal_step():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_reveal" in keys
    assert "logo_clips" not in keys
    assert "assemble" not in keys
    assert "logo" not in keys


def test_job_set_step_logo_reveal():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("logo_reveal", "done", "at 5.0s (keyword)")
    assert job.step("logo_reveal").status == "done"


def test_job_has_logo_prep_step_before_logo_reveal():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_prep" in keys
    assert keys.index("composite") < keys.index("logo_prep") < keys.index("logo_reveal")


def test_job_set_step_logo_prep():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.set_step("logo_prep", "done", "already transparent")
    assert job.step("logo_prep").status == "done"


def test_to_public_dict_has_no_brand_name_key():
    from template.jobs import Job
    job = Job(id="test", source_path="/tmp/x.mp4", source_name="x.mp4")
    job.topic = {"topic": "T", "summary": "S", "keywords": ["a"]}
    assert "brand_name" not in job.to_public_dict()


def test_store_create_sets_logo_path():
    from template.jobs import JobStore
    store = JobStore()
    job = store.create(source_path="/tmp/x.mp4", source_name="x.mp4", logo_path="/tmp/logo.png")
    assert job.logo_path == "/tmp/logo.png"


def test_store_create_defaults_logo_path_to_none():
    from template.jobs import JobStore
    store = JobStore()
    job = store.create(source_path="/tmp/x.mp4", source_name="x.mp4")
    assert job.logo_path is None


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


def test_render_logo_reveal_clip_filter_uses_eased_shrink(tmp_path):
    """The shrink phase must use an ease-out-cubic curve (1-pow(1-p,3)), not the
    old raw-linear progress term, so the corner-ward move decelerates instead of
    moving at a constant rate."""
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

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "pow(1-" in fc
    assert "pow(" in fc


def test_render_logo_reveal_clip_filter_has_pop_in_overshoot(tmp_path):
    """The initial 0→hold1_end window must animate a pop-in-with-overshoot
    (ease-out-back curve via `pow`), not appear instantly at full size."""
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

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    # 1.70158 is the standard ease-out-back overshoot constant.
    assert "1.70158" in fc
    assert "max(" in fc  # width clamped away from a literal 0px at t=0


def test_render_logo_reveal_clip_filter_has_drop_shadow(tmp_path):
    """A soft drop shadow (blurred, darkened, offset, dimmed copy of the logo)
    must be composited underneath the sharp logo for its whole lifetime."""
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

    fc = captured["cmd"][captured["cmd"].index("-filter_complex") + 1]
    assert "split" in fc
    assert "boxblur" in fc
    # tint darker + dim: either colorchannelmixer or lut is an acceptable impl.
    assert "lut" in fc or "colorchannelmixer" in fc
    # overlay count: at least two — one to compose the shadow, one for the
    # final logo-onto-background composite.
    assert fc.count("overlay") >= 2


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


# ── Pipeline: logo_prep wiring ──────────────────────────────────────────────────

def _run_pipeline_with_mocks(tmp_path, monkeypatch, logo_prep_result, enhanced_wh=(1920, 1080)):
    """Run template.pipeline.run_pipeline with every FFmpeg/Whisper/AI step
    mocked out (no real subprocess/model work), returning
    (job, call_order, captured) where `call_order` records when logo_prep vs.
    logo_reveal actually ran, `captured["render_logo_path"]` is the logo
    path handed to `render_logo_reveal_clip`, and `captured["render_dims"]`
    is the (W, H) it was rendered at. `logo_prep_result` is the (ok, detail)
    tuple `ensure_transparent_logo` returns for this run. `enhanced_wh` is
    the (width, height) the enhanced/composited video probes as — pass a
    value different from `cfg.target_wh` to simulate enhance() skipping its
    scale pass (source already >= target in both dimensions).
    """
    import asyncio

    from template import pipeline as pipeline_mod
    from template import steps
    from template.jobs import Job

    monkeypatch.setattr(pipeline_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(pipeline_mod, "SUBTITLES_DIR", tmp_path / "subtitles")

    call_order = []
    captured = {}

    def fake_ensure_transparent_logo(src, dst):
        call_order.append("logo_prep")
        # The real function always leaves a usable file at `dst`, whether it
        # succeeded (a cutout or a passthrough copy) or degraded (a fallback
        # copy) — mirror that here so the pipeline's `.exists()` check behaves
        # like it would against the real implementation.
        dst.write_bytes(b"prepped-logo")
        return logo_prep_result

    def fake_probe_metrics(path):
        w, h = enhanced_wh
        return {"resolution": f"{w}x{h}", "width": w, "height": h, "duration_secs": 10.0}

    def fake_enhance(src, dst, cfg, before):
        return True, "enhanced"

    def fake_transcribe_srt(src, srt_path):
        return False, []

    def fake_extract_topic(transcript, cfg):
        return {"topic": "T", "summary": "S", "keywords": []}

    def fake_composite(enhanced, dst, cfg, meta, srt_path):
        return True, "composited"

    def fake_render_logo_reveal_clip(logo_path, out_path, W, H, duration, corner):
        call_order.append("logo_reveal")
        captured["render_logo_path"] = logo_path
        captured["render_dims"] = (W, H)
        return True, ""

    def fake_apply_logo_reveal(composited, reveal_clip, dst, reveal_ts):
        return True, "gpu"

    monkeypatch.setattr(pipeline_mod, "ensure_transparent_logo", fake_ensure_transparent_logo)
    monkeypatch.setattr(steps, "probe_metrics", fake_probe_metrics)
    monkeypatch.setattr(steps, "enhance", fake_enhance)
    monkeypatch.setattr(steps, "transcribe_srt", fake_transcribe_srt)
    monkeypatch.setattr(pipeline_mod, "extract_topic", fake_extract_topic)
    monkeypatch.setattr(steps, "composite", fake_composite)
    monkeypatch.setattr(steps, "render_logo_reveal_clip", fake_render_logo_reveal_clip)
    monkeypatch.setattr(steps, "apply_logo_reveal", fake_apply_logo_reveal)

    src = tmp_path / "src.mp4"
    src.write_bytes(b"fake")
    logo = tmp_path / "logo.png"
    logo.write_bytes(b"fakepng")

    job = Job(id="job1", source_path=str(src), source_name="src.mp4", logo_path=str(logo))
    cfg = MagicMock()
    cfg.target_wh = (1920, 1080)
    cfg.logo_reveal_duration = 4.0
    cfg.logo_position = "top-right"

    asyncio.run(pipeline_mod.run_pipeline(job, cfg))

    return job, call_order, captured


def test_pipeline_logo_prep_runs_before_logo_reveal_and_feeds_prepped_path(tmp_path, monkeypatch):
    job, call_order, captured = _run_pipeline_with_mocks(
        tmp_path, monkeypatch, logo_prep_result=(True, "cutout via rembg"),
    )

    assert call_order == ["logo_prep", "logo_reveal"]
    assert job.step("logo_prep").status == "done"
    assert job.step("logo_reveal").status == "done"
    assert job.status == "done"
    assert captured["render_logo_path"] == tmp_path / "outputs" / "template" / "job1" / "logo_prepped.png"


def test_pipeline_logo_prep_failure_degrades_gracefully(tmp_path, monkeypatch):
    job, call_order, captured = _run_pipeline_with_mocks(
        tmp_path, monkeypatch, logo_prep_result=(False, "rembg unavailable"),
    )

    assert call_order == ["logo_prep", "logo_reveal"]
    assert job.step("logo_prep").status == "skipped"
    # The job as a whole must not fail just because logo_prep couldn't run —
    # it degrades to using the original, un-prepped logo.
    assert job.status == "done"
    assert job.step("logo_reveal").status == "done"
    assert captured["render_logo_path"] == Path(job.logo_path)


# ── Pipeline: reveal clip must match the video's real dimensions ────────────────

def test_pipeline_reveal_clip_uses_actual_video_dimensions_not_target_wh(tmp_path, monkeypatch):
    """enhance() only scales up to cfg.target_wh when the source is smaller than
    it in some dimension (template/steps.py `need_scale`) — a source already at
    or above the target resolution (e.g. 4K) passes through enhance() untouched,
    so the real video the reveal clip gets overlaid onto is NOT cfg.target_wh.
    Rendering the reveal clip's canvas at cfg.target_wh anyway (instead of the
    video's actual probed dimensions) makes the overlay's 0,0-anchored canvas
    mismatch the real frame, so the logo ends up mispositioned/undersized —
    reported as the logo "not showing" or "hiding" when dimensions differ."""
    job, call_order, captured = _run_pipeline_with_mocks(
        tmp_path, monkeypatch, logo_prep_result=(True, "cutout via rembg"),
        enhanced_wh=(3840, 2160),
    )

    assert job.status == "done"
    assert captured["render_dims"] == (3840, 2160)


def test_pipeline_reveal_clip_falls_back_to_target_wh_when_probe_lacks_dims(tmp_path, monkeypatch):
    """If ffprobe fails to report width/height (e.g. corrupt/unreadable file),
    fall back to cfg.target_wh rather than passing 0x0 to the renderer."""
    job, call_order, captured = _run_pipeline_with_mocks(
        tmp_path, monkeypatch, logo_prep_result=(True, "cutout via rembg"),
        enhanced_wh=(None, None),
    )

    assert job.status == "done"
    assert captured["render_dims"] == (1920, 1080)
