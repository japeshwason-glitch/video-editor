# Keyword-Timed Logo Reveal — Design

## Goal

Replace the current intro/outro logo bookend clips with a single, production-style
logo reveal timed to the moment the video actually speaks the brand's most relevant
keyword — a "pop up centered, then shrink into a corner watermark" animation, instead
of a fixed clip bolted onto the start and end of the video.

## Background

The pipeline currently (as of the logo-bookend feature) generates a logo image, then
renders two 4-second bookend clips (`create_logo_clip`) and concatenates
`intro + composited-main + outro` via `assemble_bookend`. This is a fixed-position,
content-blind placement — the logo shows up regardless of what's actually being said.

Whisper transcription (`media.transcribe_segments`) already returns segments with
`.start` / `.end` / `.text` timestamps, but the pipeline currently discards this
structure immediately — `steps.transcribe_srt` collapses it into a flat SRT string
before topic extraction ever sees it. That per-segment timing is exactly what's needed
to find *when* a keyword is spoken.

## Non-goals

- No change to logo *generation* (Pollinations/OpenAI/DeepAI providers untouched).
- No transparent-background cutout logos — the reveal uses the raw generated image as
  an opaque rounded card (same visual language the old bookend clips used), since
  background removal was reverted and isn't coming back as part of this feature.
- No multi-keyword / multiple-reveal support — exactly one reveal per video.

## Architecture

### Pipeline step changes

Old (10 steps): `probe → enhance → denoise → subtitles → topic → logo → bg_remove(gone) → logo_clips → composite → assemble → metrics`

New (9 steps): `probe → enhance → denoise → subtitles → topic → logo → composite → logo_reveal → metrics`

`logo_clips` and `assemble` are removed. A single new step, `logo_reveal`, replaces
both: it resolves the reveal timestamp, renders the animated overlay onto
`composited.mp4`, and produces `final.mp4` directly (no concatenation).

`composite` keeps its current, narrow responsibility (subtitles + fades only) and its
signature is unchanged — `logo_reveal` is a separate, independently testable step that
consumes `composite`'s output, mirroring how `create_logo_clip` /
`assemble_bookend` were already separate from `composite` today.

### 1. Keyword timestamp resolution (new: `template/steps.py` or a small new module)

`run_pipeline` keeps the Whisper segments in memory (subtitles step returns them
instead of discarding them after writing the SRT) and, once topic extraction produces
`topic["keywords"]` (already ranked by relevance — LLM order for the OpenAI path,
frequency order for the local fallback), searches for a reveal timestamp:

```
for keyword in topic["keywords"]:
    for segment in whisper_segments:
        if keyword found as a whole word (case-insensitive) in segment.text:
            reveal_ts = segment.start
            break outer loop on first match
```

If no keyword matches any segment (silent video, or an LLM-paraphrased keyword that
isn't literally spoken), `reveal_ts = video_duration / 2` (midpoint fallback, per
product decision).

The timestamp is then clamped so the full reveal duration fits inside the video:
`reveal_ts = min(reveal_ts, max(0, video_duration - REVEAL_DURATION))`.

This function never raises and always returns a valid float timestamp — there is no
"no reveal" case once a logo image exists, only "keyword-matched" vs "midpoint
fallback" (surfaced in the step's `detail` string for visibility in the UI).

### 2. Rendering the reveal (`template/steps.py::apply_logo_reveal`)

New function, same shape as the existing `create_logo_clip` / `assemble_bookend`:

```python
def apply_logo_reveal(
    src: Path,          # composited.mp4
    logo_path: Path,
    dst: Path,           # final.mp4
    W: int, H: int,
    reveal_ts: float,
    duration: float,     # total effect duration, default 4.0s
    corner: str,          # reuses cfg.logo_position: top-right | top-left | bottom-right | bottom-left
) -> tuple[bool, str]:
```

Single ffmpeg pass: the main video is input 0, the looped logo image is input 1. One
`overlay` filter with `enable='between(t,{reveal_ts},{reveal_ts+duration})'` and
time-varying `x`/`y` expressions (relative to `t - reveal_ts`) drives the animation
in five phases inside that window:

| Phase | Time offset | Effect |
|---|---|---|
| Pop-in | 0.0–0.4s | scales up from 0, centered |
| Hold center | 0.4–1.1s | full size, centered — the "reveal" beat |
| Shrink + move | 1.1–1.6s | animates from centered/large to the configured corner, small |
| Corner hold | 1.6–3.6s | sits as a small watermark |
| Fade out | 3.6–4.0s | opacity to 0 |

Exact ffmpeg expression syntax (scale-filter `eval=frame` timing vs. discrete overlay
steps) is an implementation detail to be tuned empirically against this ffmpeg build,
the same way `create_logo_clip`'s filter graph was already hand-verified — the
contract that matters for the rest of the pipeline is the function signature and its
`(bool, str)` never-raises return.

`degrade gracefully`: on any ffmpeg failure, returns `(False, stderr_tail)` and
`run_pipeline` copies `composited.mp4` → `final.mp4` unchanged (same pattern used
today when bookend clips fail to render).

### 3. Config changes (`template/config.py`)

- Remove: `logo_clip_bg` (env var `TEMPLATE_LOGO_CLIP_BG`) — there's no more
  solid-color bookend background to configure once bookend clips are gone.
- Rename: `logo_clip_duration` → `logo_reveal_duration` (env var
  `TEMPLATE_LOGO_CLIP_DURATION` → `TEMPLATE_LOGO_REVEAL_DURATION`) — same default
  (4.0s), renamed because its meaning changed from "each bookend clip's length" to
  "total on-screen duration of the reveal."
- Reused as-is: `logo_position` (top-right | top-left | bottom-right | bottom-left) —
  this field already exists in `TemplateConfig` and was dormant since the old
  always-on watermark overlay was removed from `composite`. It now drives the corner
  the reveal shrinks into.

### 4. Job step definitions (`template/jobs.py`)

Full `STEP_DEFS` after the change (`logo_clips` and `assemble` removed, `logo_reveal`
added):

```
("probe",       "Analyzing source"),
("enhance",     "Upscaling & enhancing"),
("denoise",     "Reducing noise"),
("subtitles",   "Generating subtitles"),
("topic",       "Extracting topic (AI)"),
("logo",        "Generating brand logo"),
("composite",   "Compositing subtitles & fades"),
("logo_reveal", "Timing brand logo to keyword mention"),
("metrics",     "Quality metrics & final render"),
```

### 5. Pipeline orchestration (`template/pipeline.py`)

- `transcribe_srt` (or a sibling function) now also returns the Whisper segments list
  so it survives past the subtitles step; `run_pipeline` holds onto it.
- After `topic` extraction: no change (keywords already available).
- After `composite`: run `logo_reveal`:
  - if `logo_ok` is False → skip step, copy `composited.mp4` → `final.mp4` (existing
    pattern).
  - else resolve `reveal_ts` (keyword match or midpoint fallback) → call
    `apply_logo_reveal` → on success, `job.output_path = final.mp4`; on failure, copy
    composited through unchanged and mark the step `skipped` with the ffmpeg error.
  - `job.set_step("logo_reveal", "done", f"at {reveal_ts:.1f}s ({'keyword' if matched else 'midpoint fallback'})")`
    surfaces which case happened, for visibility in the UI.

## Testing

- Unit tests for the keyword-matching function: exact match, case-insensitivity,
  whole-word boundary (e.g. "cat" shouldn't match "category"), multiple keywords with
  rank priority, no-match → midpoint fallback, timestamp clamping near video end.
- Unit tests for `apply_logo_reveal`, mocking `_run_with_fallback` like the existing
  `create_logo_clip` tests — assert the filter_complex string contains the expected
  `overlay`/`enable`/scale pieces and that failure returns `(False, ...)` without
  raising.
- Remove/replace the now-obsolete `create_logo_clip` / `assemble_bookend` tests in
  `tests/test_logo_bookend.py` (or rename the file to `tests/test_logo_reveal.py`
  since "bookend" no longer describes the feature).
- Manual verification: run the pipeline end-to-end against a real clip with a clear
  spoken keyword and visually confirm the reveal lands on that moment (matching the
  approach already used to verify `create_logo_clip`/`aevalsrc` fixes in this
  session).

## Open risk

The scale+position animation is the one piece of this design that's genuinely novel
ffmpeg-filter-graph work (existing code only ever animated position, e.g. fades, never
size). If per-frame scale expressions prove unreliable on this ffmpeg build, the
fallback implementation is a small number of discrete overlay stages (big-centered →
small-corner) joined without a smooth scale tween — still satisfies "pops up when the
keyword is said," just with a harder cut instead of a smooth shrink. This will be
resolved empirically during implementation, not decided upfront.
