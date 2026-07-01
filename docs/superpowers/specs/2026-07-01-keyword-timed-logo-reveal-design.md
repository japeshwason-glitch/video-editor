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

### 2. Rendering the reveal — two stages, empirically validated

Initial design assumed a single ffmpeg pass applying the animated overlay directly
onto the (potentially long) main video. Empirical testing during plan-writing found
this genuinely too slow to ship: the per-frame `scale` animation (`eval=frame`) is
evaluated for *every frame of the whole video*, even though `overlay`'s `enable`
window only displays it for 4 seconds — a test render was still running after 90+
seconds on a 5-second source clip. The design is revised to two stages instead:

**Stage A — `template/steps.py::render_logo_reveal_clip`**, renders the animated
pop-and-shrink effect as its own short clip with an alpha channel (`qtrle` codec,
lossless and alpha-capable), completely independent of the main video:

```python
def render_logo_reveal_clip(
    logo_path: Path,
    out_path: Path,
    W: int, H: int,
    duration: float = 4.0,   # total effect duration
    corner: str = "top-right",  # reuses cfg.logo_position
) -> tuple[bool, str]:
```

Because this clip is only `duration` seconds long, the expensive per-frame scale
animation runs for 4 seconds of frames, not the whole video — confirmed **0.7s real
time even at 1920x1080**. Five phases inside that clip's own 0–duration timeline:

| Phase | Time offset | Effect |
|---|---|---|
| Pop-in | 0.0–0.4s | alpha fades in, held at full center size (not a scale-from-zero — simpler and confirmed to read as a clean "pop," see below) |
| Hold center | 0.4–1.1s | full size, centered, fully opaque — the "reveal" beat |
| Shrink + move | 1.1–1.6s | scale + position continuously interpolate from centered/large to the configured corner/small, via ffmpeg's `scale=eval=frame` and `overlay`'s per-frame `x`/`y` expressions |
| Corner hold | 1.6–(duration-0.4)s | sits as a small watermark, fully opaque |
| Fade out | (duration-0.4)–duration s | alpha fades to 0, held at corner size/position |

The pop-in/fade-out phases use `fade=alpha=1` on the logo's own branch (behind a
`format=yuva420p` conversion) rather than animating scale during those phases —
confirmed via direct pixel sampling that this fades only the logo, not the
underlying frame, and reads as a clean appear/disappear. The shrink phase's
continuous scale+position interpolation was independently confirmed via pixel
bounding-box sampling across 5 timestamps in a rendered test clip: size and position
change smoothly and land exactly at the configured corner.

**Stage B — `template/steps.py::apply_logo_reveal`**, overlays that pre-rendered
clip onto the main video at a time offset:

```python
def apply_logo_reveal(
    composited: Path,     # composited.mp4
    reveal_clip: Path,    # output of render_logo_reveal_clip
    dst: Path,             # final.mp4
    reveal_ts: float,
) -> tuple[bool, str]:
```

Uses ffmpeg's `-itsoffset {reveal_ts}` on the reveal-clip input (shifts its
timestamps so frame 0 of the clip lands at `reveal_ts` in the shared timeline) plus
`overlay=eof_action=pass` (once the short reveal clip ends, the overlay simply stops
compositing and the main video continues unchanged, rather than truncating the
output to the overlay's shorter length — this was the specific behavior confirmed
empirically: output duration exactly matched input duration in a real test). This
stage has no animated expressions at all — just a static `x=0:y=0` overlay — so it's
fast regardless of main-video length: confirmed **~1.5s** for a real composited.mp4.

Both functions never raise, matching every other function in `template/steps.py`:
`render_logo_reveal_clip` returns `(True, "")` / `(False, stderr_tail)`;
`apply_logo_reveal` returns `(True, backend)` / `(False, stderr_tail)`.

`degrade gracefully`: if either stage fails, `run_pipeline` copies
`composited.mp4` → `final.mp4` unchanged (same pattern used today when bookend
clips fail to render).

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
- Unit tests for `render_logo_reveal_clip` (mocking `_run`, since it has no GPU/CPU
  choice to make) — assert the filter_complex contains the expected
  `overlay`/`scale`/`fade`/`eval=frame` pieces and that failure returns
  `(False, ...)` without raising.
- Unit tests for `apply_logo_reveal` (mocking `_run_with_fallback` like the existing
  `assemble_bookend` tests) — assert `-itsoffset` is set correctly and the filter
  contains `overlay`/`eof_action=pass`, and that failure returns `(False, ...)`
  without raising.
- Remove/replace the now-obsolete `create_logo_clip` / `assemble_bookend` tests in
  `tests/test_logo_bookend.py` (or rename the file to `tests/test_logo_reveal.py`
  since "bookend" no longer describes the feature).
- Manual verification: run the pipeline end-to-end against a real clip with a clear
  spoken keyword and visually confirm the reveal lands on that moment (matching the
  approach already used to verify `create_logo_clip`/`aevalsrc` fixes in this
  session).

## Resolved risk (was "Open risk" pre-validation)

The scale+position animation was the one piece of this design that was genuinely
novel ffmpeg-filter-graph work (existing code only ever animated position, e.g.
fades, never size). This was fully resolved empirically during plan-writing:
per-frame `scale=eval=frame` combined with time-varying `overlay` `x`/`y`
expressions does work correctly on this ffmpeg build (confirmed via pixel
bounding-box sampling across a rendered test clip), but performance forced the
architecture from one ffmpeg pass into the two-stage pre-render + time-offset
overlay described in section 2. No further risk remains on this front — the plan
proceeds directly to implementation.
