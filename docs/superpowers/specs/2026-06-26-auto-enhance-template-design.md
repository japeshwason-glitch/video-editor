# Auto-Enhance Template Pipeline — Design

Date: 2026-06-26
Status: Approved (build directly)

## Goal

Add a **one-click "Auto-Enhance Template"** feature that takes an uploaded video and
automatically runs an 8-step enhancement pipeline, producing a finished video plus a
quality report, extracted topic, and a generated brand logo.

This is a **separate feature** from the existing prompt-based chat editor. The chat
flow must keep working unchanged.

## Pipeline steps (in execution order)

The backend reports progress per logical step:

1. **Probe original** — `ffprobe` baseline metrics (resolution, fps, bitrate, size, duration).
2. **Upscale & enhance** — FFmpeg pass: scale up to target resolution (default 1920×1080,
   only upscales when source is smaller; preserves aspect ratio) + `unsharp` + mild `eq`.
3. **Noise reduction** — folded into the same FFmpeg enhance pass via `hqdn3d` (one decode/encode
   for efficiency). Reported as its own step.
4. **Subtitle generation** — reuse the existing faster-whisper transcription → `.srt`.
5. **Topic extraction (AI)** — send the transcript to OpenAI; get back
   `{topic, summary, keywords[], brand_name, logo_prompt}`. Falls back to a local
   keyword extractor when no `OPENAI_API_KEY` is set, so the pipeline still completes.
6. **Logo generation** — `LogoProvider` interface turns `logo_prompt`/`brand_name` into a PNG.
   Adapters: `openai` (gpt-image-1, default, works today), `looka` (stub — Looka has no public
   API yet; fill in when access is available). If logo generation is unavailable, the step is
   skipped gracefully and the composite proceeds without a logo.
7. **Composite** — second FFmpeg pass on the enhanced video: overlay logo (default top-right),
   burn in subtitles, apply fade-in + fade-out (default 1.0s each).
8. **Quality metrics + final render** — `ffprobe` the final output, build a before/after report;
   the composite output is the final rendered video.

Two FFmpeg passes total (enhance, then composite) + Whisper + two API calls.

## Architecture & isolation

Existing `main.py` (chat editor) is left functionally unchanged. New code lives in a `template/`
package mounted as its own router. `main.py` gains one `include_router` line.

```
video-editor/
├── main.py                 # chat editor (unchanged behavior) + include_router(template)
├── media.py                # NEW shared helpers extracted from main.py:
│                           #   ffprobe_* , srt helpers, whisper singleton, ext sets
├── template/
│   ├── __init__.py
│   ├── config.py           # env-driven config (keys, target res, fade, logo pos/provider)
│   ├── jobs.py             # in-memory Job model + store + step/progress state
│   ├── steps.py            # pure-ish functions: build & run each FFmpeg pass, metrics
│   ├── pipeline.py         # async orchestrator: runs steps, updates Job
│   ├── router.py           # APIRouter: POST /template/run, GET /template/status|result|logo
│   └── providers/
│       ├── __init__.py
│       ├── topic.py        # OpenAI transcript→topic, with offline fallback
│       └── logo.py         # LogoProvider ABC + OpenAILogoProvider + LookaLogoProvider(stub)
├── frontend.py             # Streamlit: add "Auto-Enhance Template" tab (chat tab unchanged)
├── static/index.html       # SPA: add a template mode panel + toggle (chat untouched)
├── .env.example            # documents required/optional env vars
└── requirements.txt        # + openai, python-dotenv
```

`media.py` refactor: the pure ffprobe/srt helpers and the Whisper model singleton move out of
`main.py` into `media.py`; `main.py` imports them. Behavior is identical and verified by the
chat flow still working. This avoids loading Whisper twice and duplicating code.

## API (template router, same FastAPI app, port 8067)

- `POST /template/run` — multipart `file` (a video), optional form overrides. Saves to `uploads/`,
  creates a Job, launches the async pipeline, returns `{ job_id }` immediately.
- `GET  /template/status/{job_id}` — `{ status, steps:[{name,status,detail}], progress (0..1),
  topic, keywords, brand_name, metrics:{before,after}, logo_available, error, download_ready }`.
- `GET  /template/result/{job_id}` — streams the final video (404 until ready).
- `GET  /template/logo/{job_id}` — streams the generated logo PNG (404 if none).

Jobs are in-memory (consistent with the existing session store). `status ∈
{queued, running, done, error}`. Each step has `{name, status ∈ {pending,running,done,skipped,error}, detail}`.

Async execution: `asyncio.create_task` running an async pipeline; blocking work (ffmpeg, whisper,
HTTP) runs via `run_in_executor` so the event loop stays responsive.

## Configuration (.env, gitignored)

| Var | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | (none) | Topic extraction + OpenAI logo provider. Absent → fallbacks. |
| `OPENAI_TEXT_MODEL` | `gpt-4o-mini` | Topic extraction model. |
| `LOGO_PROVIDER` | `openai` | `openai` \| `looka` \| `none`. |
| `LOOKA_API_KEY` | (none) | For the Looka adapter when implemented. |
| `TEMPLATE_TARGET_RES` | `1920x1080` | Upscale target (never downscales below source). |
| `TEMPLATE_FADE_SECONDS` | `1.0` | Fade-in / fade-out duration. |
| `TEMPLATE_LOGO_POSITION` | `top-right` | `top-right`\|`top-left`\|`bottom-right`\|`bottom-left`. |

## Frontend UX

**Streamlit (`frontend.py`):** wrap the existing app in `st.tabs(["Chat Editor", "Auto-Enhance
Template"])`. The chat tab is the current code verbatim. The template tab: upload a video →
"Run pipeline" → poll `/template/status` ~every 1.5s → render a step checklist with a progress bar,
then the final video player, a before/after metrics table, the extracted topic + keywords, and a
logo preview + download button.

**Static SPA (`static/index.html`):** add a small mode toggle in the top bar (Chat / Template).
Template mode reveals a panel (styled with the existing dark/accent tokens) with: upload, Run
button, live step list + progress, and on completion the topic, logo preview, metrics, and the
result loaded into the existing `#vmain` player with a download. Chat mode is the current UI.

## Error handling & graceful degradation

- No `OPENAI_API_KEY` → topic step uses offline keyword extraction; logo step skipped (or `none`).
- Logo provider error → step marked `skipped`, composite proceeds without overlay.
- No speech in video → subtitle step `skipped`, composite proceeds without subtitles.
- FFmpeg failure → GPU→CPU retry (reuse existing pattern); on hard failure the Job goes `error`
  with stderr tail, surfaced in the UI.
- Each step wrapped so one non-critical failure (topic/logo/subs) never aborts the whole run;
  only enhance/composite failures are fatal.

## Testing

- Unit: FFmpeg command construction (enhance pass, composite pass), metrics diffing, topic
  fallback parser, job state transitions — no real subprocess/network needed.
- Integration (manual / gated): full pipeline on a sample clip with a real `OPENAI_API_KEY`.
- Regression: existing chat `/chat`, `/upload`, transcription still work after the `media.py`
  refactor (verify app imports + a chat round-trip).

## Out of scope (YAGNI for now)

- AI super-resolution (Real-ESRGAN) — using FFmpeg scaling first.
- Perceptual VMAF/PSNR metrics — basic ffprobe metrics first.
- Persistent jobs across restarts — in-memory, matching existing app.
- Per-step toggles in UI — one-click full auto first.
