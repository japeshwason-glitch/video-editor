# Keyword-Timed Logo Reveal Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fixed intro/outro logo bookend clips with a single animated logo reveal (pop up centered → shrink into a corner watermark → fade out) timed to the moment the video actually speaks the brand's most relevant keyword, falling back to the video's midpoint if no keyword is found.

**Architecture:** Two new FFmpeg-driving functions replace the bookend pair. `render_logo_reveal_clip` pre-renders the animated pop-and-shrink effect as its own short clip with an alpha channel (cheap — confirmed 0.7s even at 1080p, because the expensive per-frame scale animation only runs for the clip's own short duration). `apply_logo_reveal` then overlays that pre-rendered clip onto the main video at a time offset via `-itsoffset` + `eof_action=pass` (confirmed ~1.5s, and confirmed to never truncate the main video). A new pure function, `find_reveal_timestamp`, searches Whisper's per-segment transcript timing (previously discarded after SRT generation) for the first spoken occurrence of the topic's most-relevant keyword, ranked in order, falling back to the video's midpoint.

**Tech Stack:** Python 3.12, FFmpeg (nvenc GPU with libx264 CPU fallback via the existing `_run_with_fallback` helper), faster-whisper (already integrated via `media.transcribe_segments`), pytest + `unittest.mock`.

## Global Constraints

- Every FFmpeg-driving function must never raise — always return `(bool, str)`, matching every existing function in `template/steps.py`.
- No transparent-cutout logos — background removal was reverted; the reveal overlays the raw generated image as an opaque rounded card, same visual language the old bookend clips used.
- `template/steps.py::composite` and `build_composite_filter` are NOT modified — they keep their current subtitles+fades-only responsibility (this is also covered by the existing tests `test_composite_filter_has_no_logo_overlay` and `test_composite_does_not_accept_logo_path`, which must keep passing unmodified).
- Exactly one reveal per video — no multi-keyword / multiple-reveal support.
- Design reference: `docs/superpowers/specs/2026-07-01-keyword-timed-logo-reveal-design.md`.

---

## Task 1: Config rename + test file rename

**Files:**
- Modify: `template/config.py:19-51` (full file)
- Modify: `.env:1-4`, `.env.example:1-28`
- Rename: `tests/test_logo_bookend.py` → `tests/test_logo_reveal.py`
- Modify (in the renamed file): header docstring, config test section (lines 1, 8-53 of the original)

**Interfaces:**
- Produces: `TemplateConfig.logo_reveal_duration: float` (replaces `logo_clip_duration`), `TemplateConfig` with `logo_clip_bg` field removed. `logo_position: str` is unchanged and reused by later tasks.

- [ ] **Step 1: Rename the test file, preserving history**

```bash
git mv tests/test_logo_bookend.py tests/test_logo_reveal.py
```

- [ ] **Step 2: Update the test file's header docstring**

Change line 1 of `tests/test_logo_reveal.py` from:
```python
"""Tests for the logo bookend feature (DeepAI logo generation + intro/outro clips)."""
```
to:
```python
"""Tests for the keyword-timed logo reveal feature (logo generation + timed pop-in overlay)."""
```

- [ ] **Step 3: Replace the config test section with new failing tests**

In `tests/test_logo_reveal.py`, replace this block (originally lines 29-53):
```python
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
```
with:
```python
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
```

- [ ] **Step 4: Run the new tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "logo_reveal_duration or no_logo_clip_bg" -v`
Expected: FAIL — `AttributeError: 'TemplateConfig' object has no attribute 'logo_reveal_duration'` (and the custom-value test fails the same way).

- [ ] **Step 5: Update `template/config.py`**

Replace lines 19-30:
```python
@dataclass(frozen=True)
class TemplateConfig:
    openai_api_key: str | None
    openai_text_model: str
    logo_provider: str           # "pollinations" | "openai" | "deepai" | "none"
    deepai_api_key: str | None
    target_res: str              # e.g. "1920x1080"
    fade_seconds: float
    logo_position: str           # top-right | top-left | bottom-right | bottom-left
    logo_clip_duration: float    # seconds each bookend clip runs (default 4.0)
    logo_clip_bg: str            # FFmpeg color name for clip background (default "black")
```
with:
```python
@dataclass(frozen=True)
class TemplateConfig:
    openai_api_key: str | None
    openai_text_model: str
    logo_provider: str           # "pollinations" | "openai" | "deepai" | "none"
    deepai_api_key: str | None
    target_res: str              # e.g. "1920x1080"
    fade_seconds: float
    logo_position: str           # top-right | top-left | bottom-right | bottom-left — corner the reveal shrinks into
    logo_reveal_duration: float  # total on-screen seconds for the reveal, pop-in through fade-out (default 4.0)
```

Replace lines 40-51 (`load_config`):
```python
def load_config() -> TemplateConfig:
    return TemplateConfig(
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip() or None,
        openai_text_model=os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
        logo_provider=os.getenv("LOGO_PROVIDER", "pollinations").strip().lower(),
        deepai_api_key=(os.getenv("DEEPAI_API_KEY") or "").strip() or None,
        target_res=os.getenv("TEMPLATE_TARGET_RES", "1920x1080"),
        fade_seconds=float(os.getenv("TEMPLATE_FADE_SECONDS", "1.0")),
        logo_position=os.getenv("TEMPLATE_LOGO_POSITION", "top-right").strip().lower(),
        logo_clip_duration=float(os.getenv("TEMPLATE_LOGO_CLIP_DURATION", "4.0")),
        logo_clip_bg=os.getenv("TEMPLATE_LOGO_CLIP_BG", "black").strip().lower(),
    )
```
with:
```python
def load_config() -> TemplateConfig:
    return TemplateConfig(
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip() or None,
        openai_text_model=os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
        logo_provider=os.getenv("LOGO_PROVIDER", "pollinations").strip().lower(),
        deepai_api_key=(os.getenv("DEEPAI_API_KEY") or "").strip() or None,
        target_res=os.getenv("TEMPLATE_TARGET_RES", "1920x1080"),
        fade_seconds=float(os.getenv("TEMPLATE_FADE_SECONDS", "1.0")),
        logo_position=os.getenv("TEMPLATE_LOGO_POSITION", "top-right").strip().lower(),
        logo_reveal_duration=float(os.getenv("TEMPLATE_LOGO_REVEAL_DURATION", "4.0")),
    )
```

- [ ] **Step 6: Run the tests again to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "logo_reveal_duration or no_logo_clip_bg" -v`
Expected: 3 passed.

- [ ] **Step 7: Update `.env` and `.env.example`**

In `.env`, replace:
```
TEMPLATE_LOGO_CLIP_DURATION=4.0
TEMPLATE_LOGO_CLIP_BG=black
```
with:
```
TEMPLATE_LOGO_REVEAL_DURATION=4.0
```

In `.env.example`, replace:
```
# Logo bookend clip tunables
TEMPLATE_LOGO_CLIP_DURATION=4.0
# FFmpeg color name for the bookend clip background (black, white, 0x1a1a2e, ...)
TEMPLATE_LOGO_CLIP_BG=black
```
with:
```
# Logo reveal tunable — total on-screen seconds, pop-in through fade-out
TEMPLATE_LOGO_REVEAL_DURATION=4.0
```

- [ ] **Step 8: Commit**

`.env` is gitignored and must never be committed — it holds real secrets
(`DEEPAI_API_KEY`). Only `.env.example` (no secrets) is tracked.

```bash
git add template/config.py .env.example tests/test_logo_bookend.py tests/test_logo_reveal.py
git commit -m "feat(config): rename logo_clip_duration to logo_reveal_duration, drop logo_clip_bg"
```

---

## Task 2: Job step definitions

**Files:**
- Modify: `template/jobs.py:12-23`
- Modify: `tests/test_logo_reveal.py` (job-step test section, originally lines 56-77)

**Interfaces:**
- Produces: `STEP_DEFS` containing `("logo_reveal", "Timing brand logo to keyword mention")` in place of `logo_clips`/`assemble`.

- [ ] **Step 1: Replace the job-step tests**

Replace this block in `tests/test_logo_reveal.py`:
```python
def test_job_has_new_steps():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_clips" in keys
    assert "assemble" in keys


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
```
with:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "logo_reveal_step or set_step_logo_reveal" -v`
Expected: FAIL — `assert "logo_reveal" in keys` fails because `STEP_DEFS` doesn't have it yet.

- [ ] **Step 3: Update `STEP_DEFS` in `template/jobs.py`**

Replace lines 12-23:
```python
STEP_DEFS: list[tuple[str, str]] = [
    ("probe",      "Analyzing source"),
    ("enhance",    "Upscaling & enhancing"),
    ("denoise",    "Reducing noise"),
    ("subtitles",  "Generating subtitles"),
    ("topic",      "Extracting topic (AI)"),
    ("logo",       "Generating brand logo"),
    ("logo_clips", "Rendering intro & outro clips"),
    ("composite",  "Compositing subtitles & fades"),
    ("assemble",   "Assembling final video with bookends"),
    ("metrics",    "Quality metrics & final render"),
]
```
with:
```python
STEP_DEFS: list[tuple[str, str]] = [
    ("probe",       "Analyzing source"),
    ("enhance",     "Upscaling & enhancing"),
    ("denoise",     "Reducing noise"),
    ("subtitles",   "Generating subtitles"),
    ("topic",       "Extracting topic (AI)"),
    ("logo",        "Generating brand logo"),
    ("composite",   "Compositing subtitles & fades"),
    ("logo_reveal", "Timing brand logo to keyword mention"),
    ("metrics",     "Quality metrics & final render"),
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "logo_reveal_step or set_step_logo_reveal" -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add template/jobs.py tests/test_logo_reveal.py
git commit -m "feat(jobs): replace logo_clips/assemble steps with logo_reveal"
```

---

## Task 3: `transcribe_srt` returns segments

**Files:**
- Modify: `template/steps.py:114-124`
- Modify: `tests/test_logo_reveal.py` (add new test section)

**Interfaces:**
- Consumes: `media.transcribe_segments(path) -> tuple[list, object | None]` (unchanged, already imported in `steps.py:11`).
- Produces: `transcribe_srt(src: Path, srt_path: Path) -> tuple[bool, list]` — `list` is the raw segment objects (each with `.start`/`.end`/`.text`), consumed by Task 4's `find_reveal_timestamp` and by `pipeline.py` in Task 7.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_logo_reveal.py` (new section, after the config tests):
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "transcribe_srt_returns" -v`
Expected: FAIL — `TypeError: cannot unpack non-iterable bool object` (current `transcribe_srt` returns a plain `bool`).

- [ ] **Step 3: Update `transcribe_srt` in `template/steps.py`**

Replace lines 113-124:
```python
# ── Step: subtitles (transcribe → SRT) ─────────────────────────────────────────
def transcribe_srt(src: Path, srt_path: Path) -> bool:
    """Returns True if a non-empty SRT was written."""
    segments, _info = transcribe_segments(src)
    if not segments:
        return False
    srt = segments_to_srt(segments)
    if not srt.strip():
        return False
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(srt, encoding="utf-8")
    return True
```
with:
```python
# ── Step: subtitles (transcribe → SRT) ─────────────────────────────────────────
def transcribe_srt(src: Path, srt_path: Path) -> tuple[bool, list]:
    """Returns (has_subs, segments). `segments` are the raw faster-whisper Segment
    objects (each with `.start`/`.end`/`.text`) — kept around so the logo-reveal
    step can search transcript timing, not just its flattened SRT text.
    """
    segments, _info = transcribe_segments(src)
    if not segments:
        return False, []
    srt = segments_to_srt(segments)
    if not srt.strip():
        return False, []
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(srt, encoding="utf-8")
    return True, segments
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "transcribe_srt_returns" -v`
Expected: 2 passed.

- [ ] **Step 5: Commit**

```bash
git add template/steps.py tests/test_logo_reveal.py
git commit -m "feat(steps): transcribe_srt also returns whisper segments"
```

---

## Task 4: `find_reveal_timestamp`

**Files:**
- Modify: `template/steps.py` (add near the top, needs `import re`; place after the `_run_with_fallback` block, before `probe_metrics`)
- Modify: `tests/test_logo_reveal.py` (add new test section)

**Interfaces:**
- Consumes: nothing from other tasks — pure function over plain data.
- Produces: `find_reveal_timestamp(keywords: list[str], segments: list, video_duration: float, reveal_duration: float = 4.0) -> tuple[float, bool]`, consumed by `pipeline.py` in Task 7. `segments` elements need only `.start` and `.text` attributes (duck-typed — real usage passes faster-whisper `Segment` objects from Task 3's `transcribe_srt`).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_logo_reveal.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "find_reveal_timestamp" -v`
Expected: FAIL — `ImportError: cannot import name 'find_reveal_timestamp'`.

- [ ] **Step 3: Add `import re` and `find_reveal_timestamp` to `template/steps.py`**

Add `import re` to the top of the file (after `import logging`, before `import subprocess`):
```python
import logging
import re
import subprocess
```

Add this function after the `_run_with_fallback` block (i.e. right before the `# ── Metrics ──` comment at line 63):
```python
# ── Keyword-timed reveal: when should the logo appear? ────────────────────────
def find_reveal_timestamp(
    keywords: list[str],
    segments: list,
    video_duration: float,
    reveal_duration: float = 4.0,
) -> tuple[float, bool]:
    """Find when to show the logo reveal.

    Searches `segments` (objects with `.start` and `.text`, e.g. faster-whisper
    Segment) for the first whole-word, case-insensitive match of any keyword, in
    rank order — `keywords[0]` is most relevant and is tried across every segment
    before falling through to `keywords[1]`. Returns that segment's start time.

    If no keyword matches anywhere, falls back to the video's midpoint.

    The returned timestamp is always clamped so a `reveal_duration`-second window
    starting there fits inside `video_duration`. Never raises.

    Returns (timestamp_seconds, matched) — `matched` is False when the midpoint
    fallback was used.
    """
    latest_start = max(0.0, video_duration - reveal_duration)

    for keyword in keywords:
        keyword = (keyword or "").strip()
        if not keyword:
            continue
        pattern = re.compile(r"\b" + re.escape(keyword) + r"\b", re.IGNORECASE)
        for segment in segments:
            if pattern.search(segment.text or ""):
                return min(max(0.0, segment.start), latest_start), True

    return min(video_duration / 2.0, latest_start), False
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "find_reveal_timestamp" -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add template/steps.py tests/test_logo_reveal.py
git commit -m "feat(steps): add find_reveal_timestamp for keyword-timed logo placement"
```

---

## Task 5: `render_logo_reveal_clip` (replaces `create_logo_clip`)

**Files:**
- Modify: `template/steps.py:127-161` (the `create_logo_clip` function and its section header)
- Modify: `tests/test_logo_reveal.py` (replace the `create_logo_clip` test section, originally lines 193-254)

**Interfaces:**
- Consumes: `_run` (module-private, defined at `template/steps.py:19-28`), `_reveal_corner_xy` (new private helper, added in this task).
- Produces: `render_logo_reveal_clip(logo_path: Path, out_path: Path, W: int, H: int, duration: float = 4.0, corner: str = "top-right") -> tuple[bool, str]`, consumed by `pipeline.py` in Task 7. Also produces `_reveal_corner_xy(position: str, pad: int) -> tuple[str, str]`, consumed by Task 6 is NOT needed there — it's only used inside this function.

- [ ] **Step 1: Write the failing tests**

Replace this block in `tests/test_logo_reveal.py` (originally under `# ── Task 4: create_logo_clip ──`):
```python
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
```
with:
```python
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


def test_render_logo_reveal_clip_returns_false_on_ffmpeg_failure(tmp_path):
    from template import steps

    logo = tmp_path / "logo.png"
    logo.write_bytes(b"x")
    out = tmp_path / "clip.mov"

    with patch.object(steps, "_run", return_value=(False, "ffmpeg error")):
        ok, info = steps.render_logo_reveal_clip(logo, out, 1920, 1080)

    assert ok is False
    assert "ffmpeg error" in info
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "render_logo_reveal_clip" -v`
Expected: FAIL — `AttributeError: module 'template.steps' has no attribute 'render_logo_reveal_clip'`.

- [ ] **Step 3: Replace `create_logo_clip` with `render_logo_reveal_clip` in `template/steps.py`**

Replace lines 127-161:
```python
# ── Step: logo clip (intro / outro bookend) ───────────────────────────────────

def create_logo_clip(
    logo_path: Path,
    out_path: Path,
    W: int,
    H: int,
    duration: float = 4.0,
    bg: str = "black",
) -> tuple[bool, str]:
    """Render a short video clip: logo centered on a solid-colour background, fade in/out.

    Called twice per job — once for intro.mp4, once for outro.mp4.
    Returns (True, backend) on success, (False, stderr_tail) on failure. Never raises.
    """
    fade_out_st = max(0.0, duration - 0.5)
    fc = (
        f"[2:v]scale=iw*0.35:-1[lg];"
        f"[0:v][lg]overlay=(W-w)/2:(H-h)/2,"
        f"fade=t=in:st=0:d=0.5,"
        f"fade=t=out:st={fade_out_st:.2f}:d=0.5[v]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c={bg}:size={W}x{H}:rate=25",
        "-f", "lavfi", "-i", "aevalsrc=0:c=stereo:s=44100",
        "-loop", "1", "-i", str(logo_path),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "1:a",
        "-t", str(duration),
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-ar", "44100", "-b:a", "192k",
        str(out_path),
    ]
    return _run_with_fallback(cmd)
```
with:
```python
# ── Step: animated logo reveal clip (rendered standalone, then overlaid) ───────

def _reveal_corner_xy(position: str, pad: int) -> tuple[str, str]:
    return {
        "top-right":    (f"W-w-{pad}", f"{pad}"),
        "top-left":     (f"{pad}", f"{pad}"),
        "bottom-right": (f"W-w-{pad}", f"H-h-{pad}"),
        "bottom-left":  (f"{pad}", f"H-h-{pad}"),
    }.get(position, (f"W-w-{pad}", f"{pad}"))


def render_logo_reveal_clip(
    logo_path: Path,
    out_path: Path,
    W: int,
    H: int,
    duration: float = 4.0,
    corner: str = "top-right",
) -> tuple[bool, str]:
    """Render the animated logo reveal as its own short clip with an alpha channel:
    pops up centered, holds, shrinks into `corner`, holds again, then fades out.

    Rendered standalone (not against the main video) so the expensive per-frame
    scale animation only runs for `duration` seconds, not the whole video's
    length — confirmed ~0.7s even at 1920x1080. `apply_logo_reveal` overlays this
    clip onto the main video afterwards.

    Uses `qtrle` (lossless, alpha-capable) since this is a CPU-only intermediate
    render with no GPU/CPU choice to make — failures are returned as-is via `_run`,
    not retried through `_run_with_fallback`.

    Returns (True, "") on success, (False, stderr_tail) on failure. Never raises.
    """
    pad = 24
    center_w = round(min(W, H) * 0.32)
    corner_w = round(min(W, H) * 0.12)
    delta_w = center_w - corner_w

    hold1_end  = 1.1
    shrink_end = 1.6
    hold2_end  = duration - 0.4
    shrink_dur = shrink_end - hold1_end

    corner_x, corner_y = _reveal_corner_xy(corner, pad)

    scale_w = (
        f"if(lte(t,{hold1_end}),{center_w},"
        f"if(lte(t,{shrink_end}),{center_w}-(t-{hold1_end})/{shrink_dur}*{delta_w},"
        f"{corner_w}))"
    )
    ov_x = (
        f"if(lte(t,{hold1_end}),(W-w)/2,"
        f"if(lte(t,{shrink_end}),(W-w)/2-(t-{hold1_end})/{shrink_dur}*((W-w)/2-({corner_x})),"
        f"({corner_x})))"
    )
    ov_y = (
        f"if(lte(t,{hold1_end}),(H-h)/2,"
        f"if(lte(t,{shrink_end}),(H-h)/2-(t-{hold1_end})/{shrink_dur}*((H-h)/2-({corner_y})),"
        f"({corner_y})))"
    )

    fc = (
        f"[0:v]format=yuva420p[bg];"
        f"[1:v]scale=w='{scale_w}':h=-1:eval=frame,format=yuva420p,"
        f"fade=t=in:st=0:d=0.4:alpha=1,"
        f"fade=t=out:st={hold2_end}:d=0.4:alpha=1[lg];"
        f"[bg][lg]overlay=x='{ov_x}':y='{ov_y}'[v]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=black@0.0:size={W}x{H}:rate=25:d={duration}",
        "-loop", "1", "-i", str(logo_path),
        "-filter_complex", fc,
        "-map", "[v]",
        "-t", str(duration),
        "-c:v", "qtrle",
        str(out_path),
    ]
    return _run(cmd)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "render_logo_reveal_clip" -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add template/steps.py tests/test_logo_reveal.py
git commit -m "feat(steps): replace create_logo_clip with render_logo_reveal_clip"
```

---

## Task 6: `apply_logo_reveal` (replaces `assemble_bookend`)

**Files:**
- Modify: `template/steps.py:164-208` (the `assemble_bookend` function, its section header, and the now-redundant `_overlay_xy` helper — dead code since the old always-on watermark overlay was removed from `composite`; confirmed via `grep -rn "_overlay_xy"` that its only match is its own definition. It duplicates the same corner-mapping job as this task's new `_reveal_corner_xy`, so removing it avoids two near-identical helpers in the same file.)
- Modify: `tests/test_logo_reveal.py` (replace the `assemble_bookend` test section, originally lines 257-306)

**Interfaces:**
- Consumes: `_run_with_fallback` (unchanged, `template/steps.py:52-60`).
- Produces: `apply_logo_reveal(composited: Path, reveal_clip: Path, dst: Path, reveal_ts: float) -> tuple[bool, str]`, consumed by `pipeline.py` in Task 7.

- [ ] **Step 1: Write the failing tests**

Replace this block in `tests/test_logo_reveal.py` (originally under `# ── Task 5: assemble_bookend + composite refactor ──`, keep the two `composite` tests at the end of that section untouched):
```python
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
```
with:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "apply_logo_reveal" -v`
Expected: FAIL — `AttributeError: module 'template.steps' has no attribute 'apply_logo_reveal'`.

- [ ] **Step 3: Replace `assemble_bookend` (and the now-redundant `_overlay_xy`) with `apply_logo_reveal` in `template/steps.py`**

Replace lines 164-208 — this spans `assemble_bookend` through the end of the
dead-code `_overlay_xy` helper (the blank line and `def _escape_sub_path` that
follow at line 209+ are untouched):
```python
# ── Step: bookend assembly (intro + main + outro concat) ──────────────────────

def assemble_bookend(
    intro: Path,
    main: Path,
    outro: Path,
    dst: Path,
    has_audio: bool,
) -> tuple[bool, str]:
    """Concatenate intro + main + outro into the final output.

    All three segments share the same resolution and SAR — guaranteed because
    create_logo_clip uses the same W×H as the composite pass.
    Returns (True, backend) on success, (False, stderr_tail) on failure.
    """
    if has_audio:
        fc = "[0:v][0:a][1:v][1:a][2:v][2:a]concat=n=3:v=1:a=1[v][a]"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        fc = "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]"
        maps = ["-map", "[v]"]

    cmd = [
        "ffmpeg", "-y", "-hwaccel", "cuda",
        "-i", str(intro),
        "-i", str(main),
        "-i", str(outro),
        "-filter_complex", fc,
        *maps,
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    return _run_with_fallback(cmd)


# ── Step: composite (subtitles burn + fades — logo overlay removed) ────────────
def _overlay_xy(position: str, pad: int) -> str:
    return {
        "top-right":    f"W-w-{pad}:{pad}",
        "top-left":     f"{pad}:{pad}",
        "bottom-right": f"W-w-{pad}:H-h-{pad}",
        "bottom-left":  f"{pad}:H-h-{pad}",
    }.get(position, f"W-w-{pad}:{pad}")
```
with:
```python
# ── Step: apply the pre-rendered reveal clip onto the main video ──────────────

def apply_logo_reveal(
    composited: Path,
    reveal_clip: Path,
    dst: Path,
    reveal_ts: float,
) -> tuple[bool, str]:
    """Overlay the pre-rendered reveal clip (see `render_logo_reveal_clip`) onto the
    main video starting at `reveal_ts` seconds via `-itsoffset`.

    `eof_action=pass` means once the (short) reveal clip ends, the overlay simply
    stops compositing and the main video continues unchanged — confirmed the
    output duration always matches the input `composited` duration exactly, never
    truncated to the overlay's shorter length.

    Returns (True, backend) on success, (False, stderr_tail) on failure. Never raises.
    """
    cmd = [
        "ffmpeg", "-y", "-hwaccel", "cuda", "-i", str(composited),
        "-itsoffset", f"{reveal_ts:.3f}", "-i", str(reveal_clip),
        "-filter_complex", "[0:v][1:v]overlay=x=0:y=0:eof_action=pass:format=auto[v]",
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    return _run_with_fallback(cmd)


# ── Step: composite (subtitles burn + fades — logo overlay removed) ────────────
```
(The re-added `# ── Step: composite ... ──` comment restores the section header that
`_escape_sub_path` — untouched, at the old line 211 — sits under; only the
`_overlay_xy` function body underneath it is gone.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_logo_reveal.py -k "apply_logo_reveal" -v`
Expected: 3 passed.

- [ ] **Step 5: Run the full test file to confirm nothing else broke**

Run: `python3 -m pytest tests/test_logo_reveal.py -v`
Expected: all tests pass (config, jobs, deepai/pollinations providers, transcribe_srt, find_reveal_timestamp, render_logo_reveal_clip, apply_logo_reveal, composite).

- [ ] **Step 6: Commit**

```bash
git add template/steps.py tests/test_logo_reveal.py
git commit -m "feat(steps): replace assemble_bookend with apply_logo_reveal"
```

---

## Task 7: Wire it into `pipeline.py`

**Files:**
- Modify: `template/pipeline.py` (full file)

**Interfaces:**
- Consumes: `steps.transcribe_srt` (Task 3), `steps.find_reveal_timestamp` (Task 4), `steps.render_logo_reveal_clip` (Task 5), `steps.apply_logo_reveal` (Task 6), `cfg.logo_reveal_duration` and `cfg.logo_position` (Task 1, config already had `logo_position`).
- Produces: `run_pipeline(job: Job, cfg: TemplateConfig) -> None` — same signature as before, no external callers change (checked: only `template/router.py` calls this, and only with `(job, cfg)`).

- [ ] **Step 1: Replace the full contents of `template/pipeline.py`**

```python
"""Async orchestrator: runs the 9 template steps for a Job, updating its state.

Blocking work (FFmpeg, Whisper, provider HTTP) runs in the default executor so the
event loop stays responsive. Non-critical steps (subtitles, topic, logo,
logo_reveal) degrade to 'skipped' on failure; only enhance and composite are
fatal.
"""
import asyncio
import functools
import logging
import shutil
from pathlib import Path

from . import steps
from .config import TemplateConfig
from .jobs import Job
from .providers.logo import get_logo_provider
from .providers.topic import extract_topic

log = logging.getLogger(__name__)

OUTPUTS_DIR   = Path("outputs")
SUBTITLES_DIR = Path("subtitles")


class _FatalStep(Exception):
    pass


async def _ex(func, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


async def run_pipeline(job: Job, cfg: TemplateConfig) -> None:
    src = Path(job.source_path)
    workdir = OUTPUTS_DIR / "template" / job.id
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        job.status = "running"
        log.info("Template pipeline start: job=%s src=%s", job.id, src.name)

        # 1. Probe original
        job.set_step("probe", "running")
        before = await _ex(steps.probe_metrics, src)
        job.metrics["before"] = before
        job.set_step("probe", "done", before.get("resolution", ""))

        # 2/3. Enhance (+ denoise folded into one pass)
        job.set_step("enhance", "running")
        enhanced = workdir / "enhanced.mp4"
        ok, detail = await _ex(steps.enhance, src, enhanced, cfg, before)
        if not ok:
            job.set_step("enhance", "error", detail)
            raise _FatalStep(f"Enhancement failed: {detail}")
        job.set_step("enhance", "done", detail)
        job.set_step("denoise", "done", "hqdn3d applied in enhance pass")

        enhanced_meta = await _ex(steps.probe_metrics, enhanced)
        video_duration = float(enhanced_meta.get("duration_secs") or 0.0)

        # 4. Subtitles (transcribe → SRT), keeping segments for the reveal step
        job.set_step("subtitles", "running")
        srt_path = SUBTITLES_DIR / f"tmpl_{job.id}.srt"
        has_subs, segments = await _ex(steps.transcribe_srt, src, srt_path)
        job.set_step(
            "subtitles",
            "done" if has_subs else "skipped",
            "" if has_subs else "no speech detected",
        )

        # 5. Topic extraction
        job.set_step("topic", "running")
        transcript_text = srt_path.read_text(encoding="utf-8") if has_subs else ""
        topic = await _ex(extract_topic, transcript_text, cfg)
        job.topic = topic
        job.set_step("topic", "done", topic.get("topic", ""))

        # 6. Logo generation
        job.set_step("logo", "running")
        logo_path = workdir / "logo.png"
        provider = get_logo_provider(cfg)
        logo_ok = await _ex(
            provider.generate,
            topic.get("logo_prompt", ""),
            topic.get("brand_name", "Studio"),
            logo_path,
        )
        if logo_ok:
            job.logo_path = str(logo_path)
            job.set_step("logo", "done", f"via {provider.name}")
        else:
            job.set_step("logo", "skipped", f"{provider.name}: unavailable")

        # 7. Composite (subtitles + fades on main video — no logo overlay)
        job.set_step("composite", "running")
        composited = workdir / "composited.mp4"
        ok, detail = await _ex(
            steps.composite,
            enhanced,
            composited,
            cfg,
            enhanced_meta,
            srt_path if has_subs else None,
        )
        if not ok:
            job.set_step("composite", "error", detail)
            raise _FatalStep(f"Compositing failed: {detail}")
        job.set_step("composite", "done", detail)

        # 8. Logo reveal (timed to the keyword mention, or the video's midpoint)
        job.set_step("logo_reveal", "running")
        final = workdir / "final.mp4"
        W, H = cfg.target_wh
        reveal_done = False
        if logo_ok:
            reveal_ts, matched = steps.find_reveal_timestamp(
                topic.get("keywords", []), segments, video_duration, cfg.logo_reveal_duration,
            )
            reveal_clip = workdir / "reveal_clip.mov"
            clip_ok, clip_detail = await _ex(
                steps.render_logo_reveal_clip,
                logo_path, reveal_clip, W, H, cfg.logo_reveal_duration, cfg.logo_position,
            )
            if clip_ok:
                reveal_done, detail = await _ex(
                    steps.apply_logo_reveal, composited, reveal_clip, final, reveal_ts,
                )
                if not reveal_done:
                    log.warning("Logo reveal overlay failed: %s", detail)
            else:
                detail = clip_detail
                log.warning("Logo reveal clip render failed: %s", detail)

            if reveal_done:
                basis = "keyword" if matched else "midpoint fallback"
                job.set_step("logo_reveal", "done", f"at {reveal_ts:.1f}s ({basis})")
            else:
                job.set_step("logo_reveal", "skipped", f"reveal render failed — {detail}")
        else:
            job.set_step("logo_reveal", "skipped", "no logo available")

        if not reveal_done:
            shutil.copy2(str(composited), str(final))

        job.output_path = str(final)

        # 9. Quality metrics
        job.set_step("metrics", "running")
        after = await _ex(steps.probe_metrics, final)
        job.metrics["after"] = after
        job.set_step("metrics", "done", after.get("resolution", ""))

        job.status = "done"
        log.info("Template pipeline done: job=%s → %s", job.id, final)

    except _FatalStep as e:
        job.status = "error"
        job.error = str(e)
        log.error("Template pipeline failed: job=%s: %s", job.id, e)
    except Exception as e:
        job.status = "error"
        job.error = f"Unexpected error: {e}"
        for s in job.steps:
            if s.status == "running":
                s.status = "error"
                s.detail = str(e)
        log.error("Template pipeline crashed: job=%s: %s", job.id, e, exc_info=True)
```

- [ ] **Step 2: Run the full test suite to confirm nothing broke**

Run: `python3 -m pytest tests/ -v --ignore=tests/test_whisper_gpu.py`
Expected: all tests pass (`pipeline.py` has no dedicated unit tests today — manual end-to-end verification happens in Task 8).

(`test_whisper_gpu.py` is excluded because it's a pre-existing standalone script that calls `sys.exit(1)` at import time in this environment and is unrelated to this feature — confirmed pre-existing, not something this plan touches.)

- [ ] **Step 3: Commit**

```bash
git add template/pipeline.py
git commit -m "feat(pipeline): wire keyword-timed logo reveal into template pipeline"
```

---

## Task 8: Restart server, end-to-end verification

**Files:** none (verification only)

- [ ] **Step 1: Restart the video-editor server so it picks up the code changes**

```bash
pkill -f "uvicorn main:app --host 0.0.0.0 --port 8067"
cd /home/gignaati/ai/video-editor && nohup bash start.sh > server.log 2>&1 &
```

- [ ] **Step 2: Confirm the server came back up**

```bash
sleep 3 && curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8067/
```
Expected: `307`

- [ ] **Step 3: Run the auto-enhance template pipeline against a real clip with clear spoken content through the UI (or via the API directly), and inspect the job status**

Confirm via the job status endpoint (or the UI's step list) that:
- `logo` step is `done` (Pollinations succeeded)
- `logo_reveal` step is `done`, with a detail string like `at 12.3s (keyword)` or `at 8.5s (midpoint fallback)` — not `skipped`
- `final.mp4` exists in `outputs/template/<job_id>/` and its duration matches `composited.mp4`'s duration exactly (confirms `eof_action=pass` didn't truncate anything):

```bash
JOB_DIR=outputs/template/<job_id>   # substitute the real job id
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$JOB_DIR/composited.mp4"
ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$JOB_DIR/final.mp4"
```
Expected: the two durations match (within rounding).

- [ ] **Step 4: Visually confirm the reveal timing**

Play `final.mp4` (or extract a frame at the timestamp reported in the `logo_reveal` step detail) and confirm the logo pop-in genuinely lines up with the reported timestamp, and that it shrinks into the configured `TEMPLATE_LOGO_POSITION` corner and fades out by the end of `TEMPLATE_LOGO_REVEAL_DURATION` seconds.

- [ ] **Step 5: Final full test suite run**

```bash
python3 -m pytest tests/ -v --ignore=tests/test_whisper_gpu.py
```
Expected: all tests pass.
