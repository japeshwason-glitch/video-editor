# AI Video Editor — Architecture

## Overview

A single-file FastAPI backend that lets users edit videos via plain-English chat. User messages are translated into FFmpeg commands by a locally-running LLM, then executed on the server.

---

## Component Map

```
Client (HTTP)
     │
     ▼
┌─────────────────────────────────┐
│          FastAPI App            │
│  POST /upload                   │
│  POST /chat                     │
│  GET  /download/{file_id}       │
└────────────┬────────────────────┘
             │
      ┌──────┴──────┐
      │             │
      ▼             ▼
┌──────────┐  ┌─────────────────────┐
│ uploads/ │  │  llama-server       │
│ outputs/ │  │  localhost:8069     │
│  (disk)  │  │  (OpenAI-compat API)│
└──────────┘  └─────────────────────┘
                     │
                     ▼
              FFmpeg (subprocess)
```

---

## Request Flows

### 1. Upload (`POST /upload`)
1. Client sends a video file as multipart form data.
2. Server generates a UUID (`file_id`) and saves the file as `uploads/<file_id>.<ext>`.
3. Returns `{ file_id, filename, size_bytes }`.

### 2. Chat / Edit (`POST /chat`)
```
{ "file_id": "<uuid>", "message": "trim the first 10 seconds" }
```
1. Locate the uploaded file in `uploads/` by `file_id`.
2. Build (or resume) a per-`file_id` in-memory conversation history.
3. Call llama-server at `localhost:8069/v1/chat/completions` with the full conversation + a strict system prompt that forces the LLM to respond with a bare FFmpeg command.
4. Strip any markdown fences from the LLM response.
5. Validate the command:
   - Must start with `ffmpeg`
   - Must not contain shell metacharacters (`;`, `&&`, `||`, `|`, `` ` ``, `$(`)
6. Execute via `subprocess.run(..., shell=False)` with a 5-minute timeout.
7. Save output to `outputs/<file_id>_output.<ext>`.
8. Return `{ file_id, command_executed, output_path, download_url }`.

### 3. Download (`GET /download/{file_id}`)
1. Locate the processed file in `outputs/`.
2. Stream it back as `video/mp4`.

---

## Key Design Decisions

| Decision | Detail |
|---|---|
| LLM backend | Local llama-server (OpenAI-compatible API) at port 8069 — no cloud dependency |
| Command generation | Temperature 0.1, max 512 tokens — low randomness for deterministic FFmpeg syntax |
| Conversation state | In-memory dict keyed by `file_id` — supports multi-turn editing within a session |
| Execution safety | `shell=False` + blocklist of shell metacharacters prevent injection |
| Output container | Preserves input file extension by default |

---

## Directory Layout

```
video-editor/
├── main.py            # entire application (FastAPI + LLM client + FFmpeg runner)
├── requirements.txt   # fastapi, uvicorn, httpx, python-multipart
├── uploads/           # raw uploaded videos (created at runtime)
├── outputs/           # FFmpeg-processed videos (created at runtime)
└── env/               # Python virtualenv
```

---

## Dependencies

| Package | Role |
|---|---|
| `fastapi` | HTTP framework |
| `uvicorn[standard]` | ASGI server |
| `httpx` | Async HTTP client for llama-server calls |
| `python-multipart` | Multipart form parsing for file uploads |

---

## External Requirements

- **llama-server** running locally on port `8069` with an OpenAI-compatible `/v1/chat/completions` endpoint.
- **ffmpeg** installed and on the system `PATH`.

---

## Known Limitations / Future Work

- Conversation history is **in-memory only** — lost on server restart.
- No authentication or rate limiting.
- `file_id` inputs are not sanitized before use in glob patterns — should add UUID format validation.
- Output always uses the same container as input; format conversion requests may need explicit handling.
- `media_type` on the download endpoint is hardcoded to `video/mp4` regardless of actual output format.
