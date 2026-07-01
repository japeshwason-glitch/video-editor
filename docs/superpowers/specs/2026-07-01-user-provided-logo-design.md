# User-provided logo (replaces AI logo generation)

## Problem

The template pipeline currently generates a brand logo via an AI image provider
(Pollinations by default, optionally OpenAI or DeepAI) and reveals it in the
video via a keyword-timed animation. AI-generated logos are low quality,
unpredictable, and add an external-dependency failure mode. The user wants to
supply their own logo image instead — generation goes away entirely; the
existing reveal/embed animation stays and now overlays whatever image the
user uploads.

## Scope

- Remove the AI logo-generation subsystem completely (provider module, config,
  pipeline step, tests).
- Let the user optionally attach a logo image file alongside the video upload.
- If no logo is attached, the logo_reveal step is skipped — no behavior change
  from today's "generation failed" path other than the reason.
- Keyword-timed placement (`find_reveal_timestamp`), the reveal animation
  (`render_logo_reveal_clip`), and the overlay compositing (`apply_logo_reveal`)
  are unchanged — they already just take a `logo_path`, agnostic to its origin.
- Topic/keyword extraction stays (still drives reveal timing + UI display) but
  drops the `brand_name`/`logo_prompt` fields, which existed only to feed the
  AI logo generator.

## Design

### 1. Upload & job creation — `template/router.py`, `template/jobs.py`

`POST /template/run` gains an optional second multipart field:

```
POST /template/run
  file: UploadFile        (required, video)
  logo: UploadFile | None (optional, image)
```

- If `logo` is present, validate its extension against `media.IMAGE_EXTS`
  (reusing the existing whitelist used for images elsewhere in the app);
  reject unsupported types with `400`, same pattern as the existing video
  extension check.
- Save to `uploads/tmpl_logo_<uuid><ext>`.
- `store.create(...)` takes an additional `logo_path: str | None` and sets
  `Job.logo_path` at creation time — no pipeline step does this anymore, since
  saving an uploaded file is synchronous and happens before the job exists.

`jobs.py` changes:
- `STEP_DEFS` drops the `("logo", "Generating brand logo")` entry — nothing
  async happens there anymore.
- The `("logo_reveal", "Timing brand logo to keyword mention")` entry becomes
  `("logo_reveal", "Adding logo reveal")` — still keyword-timed, no longer
  "brand" framing.
- `Job.logo_path` field stays (same name, same meaning: "the logo file for
  this job"), just populated by the router instead of the pipeline.
- `to_public_dict()` drops the `brand_name` key from its output (topic dict no
  longer has it). `logo_available` keeps its current logic
  (`bool(self.logo_path) and Path(self.logo_path).exists()`) — now reflects
  "did the user attach one" rather than "did generation succeed."

### 2. Pipeline — `template/pipeline.py`

- Delete step 6 in its entirety (the block that calls
  `get_logo_provider(cfg)` / `provider.generate(...)` and sets the `"logo"`
  step status).
- Remove the `from .providers.logo import get_logo_provider` import.
- Step 8 (logo reveal) condition changes from `if logo_ok:` to:
  ```python
  logo_path = Path(job.logo_path) if job.logo_path else None
  if logo_path and logo_path.exists():
      ...
  else:
      job.set_step("logo_reveal", "skipped", "no logo provided")
  ```
- Everything inside that branch (`find_reveal_timestamp`,
  `render_logo_reveal_clip`, `apply_logo_reveal`) is unchanged — they already
  take a `logo_path` positional argument, agnostic to its source.
- Topic extraction (step 5) is unchanged — still runs, still feeds
  `topic.get("keywords", [])` into `find_reveal_timestamp`.

### 3. Delete the logo-generation provider module

- `template/providers/logo.py` is deleted outright: `LogoProvider` ABC,
  `NullLogoProvider`, `OpenAILogoProvider`, `DeepAILogoProvider`,
  `PollinationsLogoProvider`, `get_logo_provider`. Nothing references this
  module once step 6 is gone.

### 4. Topic extraction — `template/providers/topic.py`

- Drop `brand_name` and `logo_prompt` from the return dict in both
  `_fallback_topic` and `_openai_topic`.
- Drop the corresponding instructions from the OpenAI system prompt in
  `_openai_topic` (currently asks the model to invent `brand_name` and
  `logo_prompt`).
- Update the module docstring's documented return shape to
  `{topic, summary, keywords}`.

### 5. Config — `template/config.py`

- Remove `logo_provider` and `deepai_api_key` fields, and the `LOGO_PROVIDER`
  / `DEEPAI_API_KEY` env var reads in `load_config()`.
- Keep `openai_api_key` / `openai_text_model` (topic extraction still uses
  them) and `logo_position` / `logo_reveal_duration` (the reveal renderer
  still uses them, regardless of where the image came from).
- Update the module docstring's "(see providers/topic.py and
  providers/logo.py)" reference to drop `providers/logo.py`.

### 6. Frontend — `static/index.html`

- Add an optional file input next to the existing video input:
  `<input type="file" id="tlogoinp" accept="image/*,.png,.jpg,.jpeg,.webp">`
  with a short caption, e.g. "Optional: upload a logo to embed."
- In the `trun` click handler, append it to the `FormData` under the `logo`
  key if a file is selected: `if (tlogoinp.files.length) fd.append('logo',
  tlogoinp.files[0]);`
- Result panel: drop the `Brand:` row in `showResult()` (the `d.brand_name`
  check/branch). The `#tlogo` preview `<img>` and its
  `/template/logo/{job_id}` fetch need no change — they already render
  whatever's at `job.logo_path` regardless of its origin.
- Update the panel description copy (currently "AI topic extraction → brand
  logo → fade in/out...") to something like "upscale & enhance → subtitles →
  optional logo embed → quality metrics", dropping the AI-logo claim.

### 7. Tests — `tests/test_logo_reveal.py`

- Delete the provider-specific tests: `test_config_deepai_key_from_env`,
  `test_config_deepai_key_missing`, `test_deepai_generate_success`,
  `test_deepai_generate_non_200_returns_false`,
  `test_deepai_generate_network_error_returns_false`,
  `test_pollinations_generate_success` (and its non-200/network-error
  counterparts), `test_get_logo_provider_defaults_to_pollinations` — anything
  that imports from `template.providers.logo` or references
  `cfg.deepai_api_key` / `cfg.logo_provider`.
- Leave the `render_logo_reveal_clip` / `apply_logo_reveal` /
  `find_reveal_timestamp` tests untouched — they test pure ffmpeg-command
  construction and timing logic, independent of where the logo file
  originates.

## Out of scope

- No image processing on the uploaded logo (no background removal, no
  transparency synthesis, no resizing/validation beyond extension check).
  If the user uploads an opaque image, the reveal's "transparent background"
  effect just won't apply to that image's own canvas — that's an accepted
  tradeoff of removing the AI-generation path, not a bug to fix here.
- No versioning/replacing a logo on an in-flight job — the logo is fixed at
  upload time for the life of the job, same as the video.

## Testing

- Update/delete the tests listed in section 7; run `pytest tests/` to confirm
  the ffmpeg-logic tests still pass untouched and the provider tests are gone
  (not just skipped).
- Manual verification: run the live server, submit a video with a logo
  attached → confirm `logo_reveal` step completes and the final video shows
  the reveal; submit a video with no logo attached → confirm `logo_reveal`
  step shows `skipped` and the final video has no overlay.
