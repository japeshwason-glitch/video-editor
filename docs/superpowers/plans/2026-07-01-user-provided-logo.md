# User-Provided Logo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace AI logo generation (Pollinations/OpenAI/DeepAI) in the Auto-Enhance Template pipeline with a user-uploaded logo image, keeping the existing keyword-timed reveal/embed animation unchanged.

**Architecture:** The video-upload endpoint gains an optional second multipart field for a logo image. The router saves it and stamps the path onto the `Job` at creation time (no pipeline step needed — it's a synchronous file save, not a generation call). The pipeline's logo-generation step is deleted outright; the logo-reveal step's precondition changes from "did generation succeed" to "did the job have a logo path set". Everything downstream (reveal rendering, keyword timing, overlay compositing) is untouched — it already only cares about a `logo_path`, not where it came from.

**Tech Stack:** Python 3.12, FastAPI 0.136, pytest 9.0 (run via the `pytest` on `PATH`, not `env/bin/python3` — that venv doesn't have pytest installed), ffmpeg (unchanged, no new usage).

## Global Constraints

- Full design spec: `docs/superpowers/specs/2026-07-01-user-provided-logo-design.md` — every task below implements one section of it.
- Run tests with plain `pytest tests/...` from the repo root (confirmed working: 31 passed at baseline). Do NOT use `env/bin/python3 -m pytest` — that venv has no pytest installed.
- No image processing (background removal, transparency synthesis, resizing) on the uploaded logo — accept it as-is, matching the spec's explicit "Out of scope."
- Reuse `media.IMAGE_EXTS` for the logo extension whitelist — don't invent a new list.
- Existing reveal/timing/overlay tests (`render_logo_reveal_clip`, `apply_logo_reveal`, `find_reveal_timestamp`, `transcribe_srt`, composite tests) in `tests/test_logo_reveal.py` stay untouched — don't edit or renumber them beyond what's specified below.

---

## File Structure

- Modify `template/config.py` — drop `logo_provider`/`deepai_api_key` fields and env reads.
- Modify `template/providers/topic.py` — drop `brand_name`/`logo_prompt` from both return paths and the OpenAI prompt.
- Delete `template/providers/logo.py` — the whole AI logo-generation module.
- Modify `template/jobs.py` — drop the `"logo"` step, rename `"logo_reveal"` label, drop `brand_name` from `to_public_dict()`, add `logo_path` param to `JobStore.create()`.
- Modify `template/pipeline.py` — delete the logo-generation step block, change the reveal step's precondition, drop the now-unused import.
- Modify `template/router.py` — accept an optional `logo` upload field, validate + save it, pass it into `store.create()`.
- Modify `static/index.html` — add the optional logo file input, wire it into the upload request, drop the "Brand:" result row, update the description copy.
- Modify `tests/test_logo_reveal.py` — delete the DeepAI/Pollinations/`get_logo_provider`/`deepai_api_key`-config tests; update `test_job_has_logo_reveal_step`.
- Create `tests/test_template_router.py` — new tests for the upload endpoint's logo handling.

---

### Task 1: Config — drop logo-provider fields

**Files:**
- Modify: `template/config.py`
- Test: `tests/test_logo_reveal.py:10-27` (delete two tests), then re-run whole file

**Interfaces:**
- Consumes: nothing new.
- Produces: `TemplateConfig` no longer has `logo_provider` or `deepai_api_key` fields. `load_config()` signature/return type unchanged (`TemplateConfig`), just fewer fields populated. `openai_api_key`, `openai_text_model`, `target_res`, `fade_seconds`, `logo_position`, `logo_reveal_duration` all keep their exact current names/types — later tasks (topic.py, pipeline.py) still read `cfg.openai_api_key` / `cfg.openai_text_model` / `cfg.logo_position` / `cfg.logo_reveal_duration` unchanged.

- [ ] **Step 1: Delete the two DeepAI-key config tests**

In `tests/test_logo_reveal.py`, delete these two whole functions (lines 10-27):

```python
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
```

Leave `test_config_logo_reveal_duration_default`, `test_config_logo_reveal_duration_custom`, and `test_config_no_logo_clip_bg_field` exactly as they are — they don't touch `deepai_api_key`/`logo_provider`.

- [ ] **Step 2: Add a test asserting the fields are gone**

Add this new test right after `test_config_no_logo_clip_bg_field` (which already tests a similar removed-field pattern — follow its exact style):

```python
def test_config_no_logo_provider_fields():
    import dataclasses
    from template.config import TemplateConfig
    fields = {f.name for f in dataclasses.fields(TemplateConfig)}
    assert "logo_provider" not in fields
    assert "deepai_api_key" not in fields
```

- [ ] **Step 3: Run the new test to verify it fails**

Run: `pytest tests/test_logo_reveal.py::test_config_no_logo_provider_fields -v`
Expected: FAIL — `AssertionError` (the fields still exist on `TemplateConfig`).

- [ ] **Step 4: Edit `template/config.py`**

Replace the whole file with:

```python
"""Environment-driven configuration for the template pipeline.

All secrets and tunables come from the environment (optionally a gitignored .env).
Nothing here is required for the app to import — missing keys degrade gracefully
(see providers/topic.py).
"""
import os
from dataclasses import dataclass
from pathlib import Path

# Load .env if python-dotenv is available; harmless if it isn't.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


@dataclass(frozen=True)
class TemplateConfig:
    openai_api_key: str | None
    openai_text_model: str
    target_res: str              # e.g. "1920x1080"
    fade_seconds: float
    logo_position: str           # top-right | top-left | bottom-right | bottom-left — corner the reveal shrinks into
    logo_reveal_duration: float  # total on-screen seconds for the reveal, pop-in through fade-out (default 4.0)

    @property
    def target_wh(self) -> tuple[int, int]:
        try:
            w, h = self.target_res.lower().split("x")
            return int(w), int(h)
        except Exception:
            return 1920, 1080


def load_config() -> TemplateConfig:
    return TemplateConfig(
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip() or None,
        openai_text_model=os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
        target_res=os.getenv("TEMPLATE_TARGET_RES", "1920x1080"),
        fade_seconds=float(os.getenv("TEMPLATE_FADE_SECONDS", "1.0")),
        logo_position=os.getenv("TEMPLATE_LOGO_POSITION", "top-right").strip().lower(),
        logo_reveal_duration=float(os.getenv("TEMPLATE_LOGO_REVEAL_DURATION", "4.0")),
    )
```

- [ ] **Step 5: Run the full test file to verify everything passes**

Run: `pytest tests/test_logo_reveal.py -v`
Expected: All tests pass (two fewer than before the deletion, one more from the new test — net count: 31 − 2 + 1 = 30 passed). No `deepai`/`logo_provider` references remain in the collected test names.

- [ ] **Step 6: Commit**

```bash
git add template/config.py tests/test_logo_reveal.py
git commit -m "feat(config): drop logo_provider/deepai_api_key fields (no more AI logo generation)"
```

---

### Task 2: Topic provider — drop brand_name/logo_prompt

**Files:**
- Modify: `template/providers/topic.py`
- Test: `tests/test_topic.py` (new file — no existing tests cover this module)

**Interfaces:**
- Consumes: nothing new.
- Produces: `extract_topic(transcript: str, cfg) -> dict` now returns exactly `{"topic": str, "summary": str, "keywords": list[str]}` — no `brand_name`, no `logo_prompt`. Task 4 (pipeline.py) and Task 5 (jobs.py) rely on this exact key set — `job.topic` will only ever have these three keys after this task.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_topic.py`:

```python
"""Tests for topic/keyword extraction — the AI-logo-specific brand_name/logo_prompt
fields were removed once logo generation was replaced by user-uploaded logos."""
from unittest.mock import MagicMock

from template.providers.topic import extract_topic


def test_fallback_topic_has_no_brand_name_or_logo_prompt():
    cfg = MagicMock()
    cfg.openai_api_key = None
    result = extract_topic("We are delivering groceries to your doorstep in minutes.", cfg)
    assert "brand_name" not in result
    assert "logo_prompt" not in result
    assert set(result.keys()) == {"topic", "summary", "keywords"}


def test_fallback_topic_empty_transcript_has_no_brand_name_or_logo_prompt():
    cfg = MagicMock()
    cfg.openai_api_key = None
    result = extract_topic("", cfg)
    assert "brand_name" not in result
    assert "logo_prompt" not in result
    assert set(result.keys()) == {"topic", "summary", "keywords"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_topic.py -v`
Expected: FAIL — `assert "brand_name" not in result` fails because the fallback dict still has `brand_name`.

- [ ] **Step 3: Edit `template/providers/topic.py`**

Update the module docstring (lines 1-9) — replace:

```python
"""Topic extraction from a transcript.

Primary path: OpenAI chat model returns structured JSON. If no API key is set or
the call fails, a local frequency-based keyword extractor produces a usable result
so the pipeline always completes.

Return shape (always these keys):
    {topic, summary, keywords: list[str], brand_name, logo_prompt}
"""
```

with:

```python
"""Topic extraction from a transcript.

Primary path: OpenAI chat model returns structured JSON. If no API key is set or
the call fails, a local frequency-based keyword extractor produces a usable result
so the pipeline always completes.

Return shape (always these keys):
    {topic, summary, keywords: list[str]}
"""
```

Replace `_fallback_topic` in full:

```python
def _fallback_topic(transcript: str) -> dict:
    words = re.findall(r"[a-zA-Z']{3,}", transcript.lower())
    keywords = [w for w in words if w not in _STOPWORDS]
    common = [w for w, _ in Counter(keywords).most_common(5)]

    if not common:
        return {
            "topic": "General Video",
            "summary": "No speech detected; using a generic theme.",
            "keywords": [],
        }

    topic = " ".join(w.capitalize() for w in common[:3])
    return {
        "topic": topic,
        "summary": f"Auto-derived theme from transcript keywords: {', '.join(common)}.",
        "keywords": common,
    }
```

Replace `_openai_topic` in full:

```python
def _openai_topic(transcript: str, cfg) -> dict:
    from openai import OpenAI  # lazy import; optional dependency

    client = OpenAI(api_key=cfg.openai_api_key)
    snippet = transcript[:_MAX_TRANSCRIPT_CHARS]
    resp = client.chat.completions.create(
        model=cfg.openai_text_model,
        temperature=0.4,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You analyze a video transcript and return ONLY a JSON object with keys: "
                    "topic (short string), summary (1-2 sentences), keywords (array of up to 5 "
                    "lowercase strings)."
                ),
            },
            {
                "role": "user",
                "content": f"Transcript:\n\n{snippet or '(no speech detected)'}",
            },
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    # Normalize / guarantee keys.
    return {
        "topic":    str(data.get("topic", "")).strip() or "General Video",
        "summary":  str(data.get("summary", "")).strip(),
        "keywords": [str(k).strip() for k in data.get("keywords", []) if str(k).strip()][:5],
    }
```

`extract_topic` itself (bottom of the file) is unchanged — leave it as-is.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_topic.py -v`
Expected: 2 passed.

- [ ] **Step 5: Run the full suite to check for regressions**

Run: `pytest tests/ -v`
Expected: All pass (30 from Task 1 + 2 new = 32 passed). Nothing else in the repo reads `brand_name`/`logo_prompt` from `extract_topic`'s result yet — that's cleaned up in Tasks 4 and 5.

- [ ] **Step 6: Commit**

```bash
git add template/providers/topic.py tests/test_topic.py
git commit -m "feat(topic): drop brand_name/logo_prompt fields (no more AI logo generation)"
```

---

### Task 3: Delete the AI logo-generation provider module

**Files:**
- Delete: `template/providers/logo.py`
- Modify: `tests/test_logo_reveal.py` (delete provider tests)

**Interfaces:**
- Consumes: nothing.
- Produces: nothing — this is a pure deletion. After this task, `template.providers.logo` no longer exists as an importable module. Task 4 removes the last remaining import of it.

- [ ] **Step 1: Delete the provider tests from `tests/test_logo_reveal.py`**

Delete these two whole sections (currently lines 71-183 in the file, spanning from the `# ── Task 3: DeepAI logo generation ──` comment through the end of `test_get_logo_provider_defaults_to_pollinations`):

```python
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
```

Leave the blank line and the `# ── Task 5: render_logo_reveal_clip ──` section immediately after intact.

- [ ] **Step 2: Delete the module**

```bash
rm template/providers/logo.py
```

- [ ] **Step 3: Run the full suite to verify no leftover references**

Run: `pytest tests/ -v`
Expected: All pass, and no `ModuleNotFoundError` or `ImportError` for `template.providers.logo` anywhere in the run (this confirms Task 4's pipeline.py cleanup hasn't happened yet only if something else still imports it — if you see an import error here, `template/pipeline.py` still has the old import; that's fixed in Task 4, so seeing pytest fail to *collect* `template/pipeline.py`-adjacent tests isn't expected since no test file imports `pipeline.py` directly, but double-check with the grep below anyway).

```bash
grep -rn "providers.logo\|providers import logo" template/ main.py tests/
```
Expected: only `template/pipeline.py` still has the import (fixed next task) — no test file references it.

- [ ] **Step 4: Commit**

```bash
git add template/providers/logo.py tests/test_logo_reveal.py
git commit -m "feat(providers): delete AI logo-generation module (Pollinations/OpenAI/DeepAI)"
```

---

### Task 4: Jobs — drop the logo-generation step, rename the reveal step, add logo_path to create()

**Files:**
- Modify: `template/jobs.py`
- Test: `tests/test_logo_reveal.py:56-68` (Task 2 section — modify one test, leave the other)

**Interfaces:**
- Consumes: nothing new.
- Produces: `STEP_DEFS` no longer has a `"logo"` entry; the `"logo_reveal"` entry's label is `"Adding logo reveal"`. `JobStore.create(source_path: str, source_name: str, logo_path: str | None = None) -> Job` — Task 6 (router.py) calls this with the uploaded logo's path. `Job.to_public_dict()`'s returned dict no longer has a `"brand_name"` key — Task 7 (frontend) relies on this key being absent to know to remove that UI row.

- [ ] **Step 1: Update `test_job_has_logo_reveal_step` to also assert `"logo"` is gone**

In `tests/test_logo_reveal.py`, replace:

```python
def test_job_has_logo_reveal_step():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_reveal" in keys
    assert "logo_clips" not in keys
    assert "assemble" not in keys
```

with:

```python
def test_job_has_logo_reveal_step():
    from template.jobs import STEP_DEFS
    keys = [k for k, _ in STEP_DEFS]
    assert "logo_reveal" in keys
    assert "logo_clips" not in keys
    assert "assemble" not in keys
    assert "logo" not in keys
```

Leave `test_job_set_step_logo_reveal` exactly as-is (it doesn't reference the `"logo"` key).

- [ ] **Step 2: Add tests for `to_public_dict()` and `JobStore.create()`'s new param**

Add these two new tests right after `test_job_set_step_logo_reveal`:

```python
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
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_logo_reveal.py -k "logo_reveal_step or brand_name or store_create" -v`
Expected: FAIL — `test_job_has_logo_reveal_step` fails because `"logo"` is still in `STEP_DEFS`; `test_to_public_dict_has_no_brand_name_key` fails because the key is still present; `test_store_create_sets_logo_path`/`test_store_create_defaults_logo_path_to_none` fail with `TypeError: create() got an unexpected keyword argument 'logo_path'`.

- [ ] **Step 4: Edit `template/jobs.py`**

Replace `STEP_DEFS` (currently):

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

with:

```python
STEP_DEFS: list[tuple[str, str]] = [
    ("probe",       "Analyzing source"),
    ("enhance",     "Upscaling & enhancing"),
    ("denoise",     "Reducing noise"),
    ("subtitles",   "Generating subtitles"),
    ("topic",       "Extracting topic (AI)"),
    ("composite",   "Compositing subtitles & fades"),
    ("logo_reveal", "Adding logo reveal"),
    ("metrics",     "Quality metrics & final render"),
]
```

In `Job.to_public_dict()`, delete this line:

```python
            "brand_name":    self.topic.get("brand_name"),
```

In `JobStore`, replace `create()`:

```python
    def create(self, source_path: str, source_name: str) -> Job:
        job = Job(id=str(uuid.uuid4()), source_path=source_path, source_name=source_name)
        with self._lock:
            self._jobs[job.id] = job
        return job
```

with:

```python
    def create(self, source_path: str, source_name: str, logo_path: str | None = None) -> Job:
        job = Job(id=str(uuid.uuid4()), source_path=source_path, source_name=source_name,
                   logo_path=logo_path)
        with self._lock:
            self._jobs[job.id] = job
        return job
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_logo_reveal.py -v`
Expected: All pass.

- [ ] **Step 6: Commit**

```bash
git add template/jobs.py tests/test_logo_reveal.py
git commit -m "feat(jobs): drop logo-generation step, rename reveal step, add logo_path to create()"
```

---

### Task 5: Pipeline — delete the logo-generation step, gate reveal on job.logo_path

**Files:**
- Modify: `template/pipeline.py`

**Interfaces:**
- Consumes: `Job.logo_path: str | None` (set at creation time per Task 4/6 — this task just reads it instead of running generation). `steps.find_reveal_timestamp`, `steps.render_logo_reveal_clip`, `steps.apply_logo_reveal` — unchanged signatures, still imported from `.steps`.
- Produces: nothing new for other tasks — this is the last piece that makes the reveal conditional on an uploaded logo.

No new automated test for this task — `run_pipeline` is an async orchestrator with no existing unit tests (it's currently verified by running the live server end-to-end, not by unit test), and adding a full async-mocked test harness for it is out of scope for this change. Verification is manual, in Task 8.

- [ ] **Step 1: Remove the now-dead import**

In `template/pipeline.py`, delete this line:

```python
from .providers.logo import get_logo_provider
```

- [ ] **Step 2: Delete the logo-generation step block**

Delete this whole block (currently lines 80-94):

```python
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

```

- [ ] **Step 3: Rewrite the logo-reveal step to gate on `job.logo_path`**

Replace this block (currently lines 112-142, renumbered "8." comment stays "8." even though step "6." above is gone — pipeline step numbering in comments is just narrative, not required to be contiguous, so leave the "7."/"8."/"9." comments as literal document order, i.e. they'll now read 5,6,7,8 in execution order but you do not need to renumber the comments — clarity over pedantry, but for this task just match the code below exactly):

```python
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
```

with:

```python
        # 8. Logo reveal (timed to the keyword mention, or the video's midpoint)
        job.set_step("logo_reveal", "running")
        final = workdir / "final.mp4"
        W, H = cfg.target_wh
        reveal_done = False
        logo_path = Path(job.logo_path) if job.logo_path else None
        if logo_path and logo_path.exists():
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
            job.set_step("logo_reveal", "skipped", "no logo provided")
```

Note: `job.logo_path` here is the SAME field previously set by the deleted generation step — Task 4/6 now set it at job-creation time from the uploaded file, so this reads it, it doesn't write it.

- [ ] **Step 4: Verify the module still imports cleanly**

Run: `python3 -c "import sys; sys.path.insert(0,'.'); import template.pipeline"`
Expected: no output, exit code 0 (confirms no leftover reference to `get_logo_provider` or `provider`).

- [ ] **Step 5: Run the full suite**

Run: `pytest tests/ -v`
Expected: All pass (this task touches no test files, so the count is unchanged from Task 4's end state).

- [ ] **Step 6: Commit**

```bash
git add template/pipeline.py
git commit -m "feat(pipeline): delete logo-generation step, gate reveal on job.logo_path"
```

---

### Task 6: Router — accept an optional logo upload

**Files:**
- Modify: `template/router.py`
- Create: `tests/test_template_router.py`

**Interfaces:**
- Consumes: `media.IMAGE_EXTS: set[str]` (already exists, used elsewhere for image validation). `store.create(source_path, source_name, logo_path=...)` from Task 4.
- Produces: `POST /template/run` now accepts an optional `logo` multipart field. No other endpoint changes.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_template_router.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_template_router.py -v`
Expected: FAIL — `test_run_with_logo_sets_job_logo_path` fails (endpoint doesn't accept a `logo` field yet, or `job.logo_path` stays `None`); `test_run_rejects_unsupported_logo_extension` fails (no validation exists yet, so it returns `200` not `400`). `test_run_without_logo_leaves_job_logo_path_none` may already pass — that's fine, TDD for this task is about the two behaviors that don't exist yet.

- [ ] **Step 3: Edit `template/router.py`**

Replace the whole file with:

```python
"""FastAPI router for the template pipeline. Mounted by main.py under /template.

Endpoints:
  POST /template/run                 multipart video (+ optional logo image) → {job_id}; pipeline starts async
  GET  /template/status/{job_id}     job state (steps, progress, topic, metrics, ...)
  GET  /template/result/{job_id}     stream the final video (404 until ready)
  GET  /template/logo/{job_id}       stream the uploaded logo image (404 if none)
"""
import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from media import IMAGE_EXTS, VIDEO_EXTS
from .config import load_config
from .jobs import store
from .pipeline import run_pipeline

log = logging.getLogger(__name__)

UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

router = APIRouter(prefix="/template", tags=["template"])


@router.post("/run")
async def run(file: UploadFile = File(...), logo: UploadFile | None = File(None)):
    suffix = Path(file.filename or "").suffix.lower() or ".mp4"
    if suffix not in VIDEO_EXTS:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported video type '{suffix}'. Allowed: {sorted(VIDEO_EXTS)}")

    file_id = str(uuid.uuid4())
    dest = UPLOADS_DIR / f"tmpl_{file_id}{suffix}"
    content = await file.read()
    dest.write_bytes(content)
    log.info("Template upload: %s → %s (%d bytes)", file.filename, dest.name, len(content))

    logo_path: str | None = None
    if logo is not None and logo.filename:
        logo_suffix = Path(logo.filename).suffix.lower()
        if logo_suffix not in IMAGE_EXTS:
            raise HTTPException(status_code=400,
                                detail=f"Unsupported logo type '{logo_suffix}'. Allowed: {sorted(IMAGE_EXTS)}")
        logo_dest = UPLOADS_DIR / f"tmpl_logo_{file_id}{logo_suffix}"
        logo_content = await logo.read()
        logo_dest.write_bytes(logo_content)
        logo_path = str(logo_dest)
        log.info("Template logo upload: %s → %s (%d bytes)", logo.filename, logo_dest.name, len(logo_content))

    job = store.create(source_path=str(dest), source_name=file.filename or dest.name, logo_path=logo_path)
    asyncio.create_task(run_pipeline(job, load_config()))
    return {"job_id": job.id}


@router.get("/status/{job_id}")
async def status(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_public_dict()


@router.get("/result/{job_id}")
async def result(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if not job.output_path or not Path(job.output_path).exists():
        raise HTTPException(status_code=404, detail="Result not ready")
    return FileResponse(path=job.output_path, media_type="video/mp4",
                        filename=f"enhanced_{job_id[:8]}.mp4")


@router.get("/logo/{job_id}")
async def logo(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if not job.logo_path or not Path(job.logo_path).exists():
        raise HTTPException(status_code=404, detail="No logo for this job")
    return FileResponse(path=job.logo_path, media_type="image/png",
                        filename=f"logo_{job_id[:8]}.png")
```

(Only two things changed from the original: `IMAGE_EXTS` added to the `media` import, and the `run()` function body — the `status`/`result`/`logo` endpoints are copied verbatim, unchanged.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_template_router.py -v`
Expected: 3 passed.

- [ ] **Step 5: Run the full suite**

Run: `pytest tests/ -v`
Expected: All pass.

- [ ] **Step 6: Commit**

```bash
git add template/router.py tests/test_template_router.py
git commit -m "feat(router): accept optional logo upload on /template/run"
```

---

### Task 7: Frontend — logo upload field, drop brand row, update copy

**Files:**
- Modify: `static/index.html`

**Interfaces:**
- Consumes: `POST /template/run` now accepts a `logo` form field (Task 6). `job.to_public_dict()` no longer has `brand_name` (Task 4).
- Produces: nothing consumed elsewhere — this is the leaf UI layer.

No automated test — this is static HTML/JS with no existing test harness in the repo (the whole `static/index.html` file has no test coverage today). Verified manually in Task 8.

- [ ] **Step 1: Add the logo file input**

In `static/index.html`, find this block (around line 506-510):

```html
    <p class="tdesc">One click: upscale &amp; enhance → noise reduction → subtitle generation &amp; embedding →
      AI topic extraction → brand logo → fade in/out → quality metrics → final render.</p>
    <input type="file" id="tfinp" accept="video/*,.mp4,.mov,.avi,.mkv,.webm,.m4v">
    <button id="trun" disabled>🚀 Run pipeline</button>
```

Replace with:

```html
    <p class="tdesc">One click: upscale &amp; enhance → noise reduction → subtitle generation &amp; embedding →
      topic extraction → optional logo embed → fade in/out → quality metrics → final render.</p>
    <input type="file" id="tfinp" accept="video/*,.mp4,.mov,.avi,.mkv,.webm,.m4v">
    <p class="tdesc" style="margin:8px 0 4px">Optional: upload a logo to embed</p>
    <input type="file" id="tlogoinp" accept="image/*,.png,.jpg,.jpeg,.webp">
    <button id="trun" disabled>🚀 Run pipeline</button>
```

- [ ] **Step 2: Wire the logo input into the JS state and upload request**

Find (around line 1186-1189):

```javascript
  const tfinp = g('tfinp'), trun = g('trun'), tprog = g('tprog'), tbar = g('tbar'),
        tstatus = g('tstatus'), tsteps = g('tsteps'), tresult = g('tresult'),
        ttopic = g('ttopic'), tlogo = g('tlogo'), tmetrics = g('tmetrics'),
        tdl = g('tdl'), treset = g('treset');
```

Replace with:

```javascript
  const tfinp = g('tfinp'), tlogoinp = g('tlogoinp'), trun = g('trun'), tprog = g('tprog'), tbar = g('tbar'),
        tstatus = g('tstatus'), tsteps = g('tsteps'), tresult = g('tresult'),
        ttopic = g('ttopic'), tlogo = g('tlogo'), tmetrics = g('tmetrics'),
        tdl = g('tdl'), treset = g('treset');
```

Find (around line 1202-1203):

```javascript
    const fd = new FormData();
    fd.append('file', tfinp.files[0]);
```

Replace with:

```javascript
    const fd = new FormData();
    fd.append('file', tfinp.files[0]);
    if (tlogoinp.files.length) fd.append('logo', tlogoinp.files[0]);
```

- [ ] **Step 3: Drop the "Brand:" row from the result display**

Find (around line 1253-1258):

```javascript
    let html = '';
    if (d.topic)       html += `<div class="trow"><b>Topic:</b> ${d.topic}</div>`;
    if (d.brand_name)  html += `<div class="trow"><b>Brand:</b> ${d.brand_name}</div>`;
    if (d.keywords && d.keywords.length)
      html += `<div class="trow"><b>Keywords:</b> ${d.keywords.join(', ')}</div>`;
    if (d.summary)     html += `<div class="trow tmuted">${d.summary}</div>`;
```

Replace with:

```javascript
    let html = '';
    if (d.topic)       html += `<div class="trow"><b>Topic:</b> ${d.topic}</div>`;
    if (d.keywords && d.keywords.length)
      html += `<div class="trow"><b>Keywords:</b> ${d.keywords.join(', ')}</div>`;
    if (d.summary)     html += `<div class="trow tmuted">${d.summary}</div>`;
```

- [ ] **Step 4: Visually sanity-check the HTML is well-formed**

Run: `python3 -c "import re; s = open('static/index.html').read(); assert s.count('<input') == s.count('accept'); print('input/accept counts balanced, ok')"`

This is a crude smoke check (not a real HTML parse) just to catch a dropped `>` or mismatched quote before the manual browser check in Task 8. Expected output: `input/accept counts balanced, ok`. If it doesn't print that, re-check the edits in Steps 1-3 for a typo.

- [ ] **Step 5: Commit**

```bash
git add static/index.html
git commit -m "feat(ui): add optional logo upload field, drop brand-name display"
```

---

### Task 8: End-to-end manual verification

**Files:** none (verification only).

**Interfaces:** none — this task exercises everything built in Tasks 1-7 together.

- [ ] **Step 1: Run the full automated suite one more time**

Run: `pytest tests/ -v`
Expected: All pass, zero references to `deepai`/`pollinations`/`logo_provider`/`brand_name` remain anywhere in the collected test names.

- [ ] **Step 2: Restart the live server so it picks up all the changes**

```bash
pgrep -af "uvicorn main:app" | grep -v grep
```

Note the PID, then:

```bash
kill <PID>
sleep 2
cd /home/gignaati/ai/video-editor && nohup env/bin/uvicorn main:app --host 0.0.0.0 --port 8067 >> server.log 2>&1 &
disown
sleep 4
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8067/
```
Expected: `307` (root redirect — same as before, confirms the server is up).

- [ ] **Step 3: Run the pipeline WITH a logo attached, verify the reveal appears**

```bash
curl -s -X POST http://localhost:8067/template/run \
  -F "file=@uploads/tmpl_b03597ff-3e7c-4693-85eb-fe77b7bb2482.mp4;type=video/mp4" \
  -F "logo=@/home/gignaati/ai/video-editor/outputs/template/e8325f74-9724-4096-9477-4d4dce3d4b44/logo.png;type=image/png"
```

Copy the returned `job_id`, then poll:

```bash
curl -s http://localhost:8067/template/status/<job_id> | python3 -m json.tool
```

Poll every few seconds until `"status": "done"`. Expected: the `logo_reveal` step shows `"status": "done"` with a `"detail"` like `"at 0.0s (keyword)"` — NOT `"skipped"`. There must be no `"logo"` step key in the `"steps"` array at all (it no longer exists).

- [ ] **Step 4: Verify the final video actually shows the logo, not a black screen**

```bash
JOB_ID=<job_id from step 3>
D=outputs/template/$JOB_ID
ffprobe -v error -show_entries format=duration -of default=nw=1 $D/final.mp4
ffmpeg -y -ss 2.0 -i $D/final.mp4 -vframes 1 -pix_fmt rgb24 /tmp/verify_final.png
python3 -c "
from PIL import Image
im = Image.open('/tmp/verify_final.png')
W, H = im.size
print('sample pixels:', [im.getpixel((int(W*f), int(H*0.5))) for f in (0.05, 0.5, 0.95)])
"
```
Expected: duration matches the source (4.65s), and the sampled pixels are NOT all `(0, 0, 0)` — real video content, not a black frame.

- [ ] **Step 5: Run the pipeline WITHOUT a logo, verify the reveal is skipped cleanly**

```bash
curl -s -X POST http://localhost:8067/template/run \
  -F "file=@uploads/tmpl_b03597ff-3e7c-4693-85eb-fe77b7bb2482.mp4;type=video/mp4"
```

Poll status the same way. Expected: `logo_reveal` step shows `"status": "skipped"` with `"detail": "no logo provided"`, `"logo_available": false` in the top-level status response, and `final.mp4` exists (the pipeline falls back to copying `composited.mp4` — this fallback logic in `pipeline.py` was untouched by this plan, so it should already work).

- [ ] **Step 6: Manual browser check of the UI**

Open `http://localhost:8067/` in a browser, switch to the "Template" tab, confirm:
- A second, optional file input for the logo appears below the video input.
- The description text no longer mentions "AI topic extraction → brand logo".
- Running with a logo attached shows no "Brand:" row in the result panel, and the logo preview image still renders (fetched from `/template/logo/{job_id}`).
- Running without a logo attached completes normally with no errors in the browser console.

- [ ] **Step 7: Report status to the user**

Summarize pass/fail of steps 1-6 in the conversation — no code changes in this task, just confirmation the feature works end-to-end.
