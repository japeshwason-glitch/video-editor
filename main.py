import asyncio
import ctypes
import glob as _glob
import json
import logging
import re
import shlex
import subprocess
import uuid
from pathlib import Path
from typing import Optional

import httpx

# Preload the GPU-compiled ctranslate2 shared lib so faster-whisper finds it
# regardless of whether LD_LIBRARY_PATH was set externally.
_CT2_DIR = Path(__file__).parent / "env/lib/python3.12/site-packages/ctranslate2"
for _so in _glob.glob(str(_CT2_DIR / "libctranslate2.so.4")):
    try:
        ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

from faster_whisper import WhisperModel
from fastapi import BackgroundTasks, FastAPI, File, Query, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Dirs & constants ──────────────────────────────────────────────────────────
UPLOADS_DIR   = Path("uploads")
OUTPUTS_DIR   = Path("outputs")
SUBTITLES_DIR = Path("subtitles")
LLAMA_URL = "http://localhost:8069/v1/chat/completions"

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".m4v", ".ts"}
AUDIO_EXTS = {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"}

_AUDIO_MIME = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".aac": "audio/aac",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4",
}

UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
SUBTITLES_DIR.mkdir(exist_ok=True)

# ── Whisper model ─────────────────────────────────────────────────────────────
try:
    whisper_model = WhisperModel("medium", device="cuda", compute_type="float16")
    log.info("faster-whisper: cuda / float16")
except Exception as _we:
    log.warning("CUDA unavailable, falling back to cpu/int8: %s", _we)
    try:
        whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
        log.info("faster-whisper: cpu / int8")
    except Exception as _we2:
        log.error("Failed to load faster-whisper: %s", _we2)
        whisper_model = None

# ── In-memory session store ───────────────────────────────────────────────────
# sessions[session_id] = {
#   "messages": [...],
#   "videos":   [{"file_id", "filename", "path", "size_bytes", "metadata", "srt_path"}, ...],
#   "audios":   [{"file_id", "filename", "path", "size_bytes", "metadata", "srt_path"}, ...],
#   "images":   [{"file_id", "filename", "path", "size_bytes", "metadata"}, ...],
#   "latest_output": str | None,
# }
sessions: dict[str, dict] = {}

# ── System prompt ─────────────────────────────────────────────────────────────
_SYSTEM_TEMPLATE = """\
You are an expert FFmpeg engineer. You have access to the following media assets:

AVAILABLE ASSETS:
{asset_info}

LATEST OUTPUT (default input for edits):
{latest_output_info}

Rules:
- Respond with ONLY a single valid FFmpeg command. No explanation, no markdown, no code fences.
- Use the exact file paths shown above (the path= field) as -i inputs in your FFmpeg command.
- DEFAULT INPUT RULE: Unless the user explicitly says "use original", "use video1", "use video2", etc.,
  always use the LATEST OUTPUT path as the primary input to the FFmpeg command.
  This enables chained edits (trim → colour-grade → speed-up, etc.).
- The required output path is appended to each user message — use it exactly as given.
- Always include the -y flag to overwrite output without prompting.
- For video outputs: always use -hwaccel cuda and -c:v h264_nvenc.
- For audio-only outputs (.mp3 .aac .wav .flac .ogg .m4a): do NOT use -hwaccel cuda or -c:v flags.
- NEVER use shell operators between commands: && || ; | ` $() — these will be rejected.
- HOWEVER: ; and | ARE allowed inside quoted FFmpeg arguments such as -filter_complex "..." or -vf "...".
  Example: -filter_complex "[0:v]trim=1:4,setpts=PTS-STARTPTS[a];[1:v]trim=1:4,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[out]"
- You can only produce ONE output file per command.
- CONCAT RULES — apply to EVERY command that uses the concat filter, no exceptions:
  1. All inputs to concat MUST have identical width, height, and SAR before they reach [concat].
  2. Always append ,scale=W:H,setsar=1 to EVERY per-clip filter chain (W:H is video1's resolution).
  3. Every labeled pad produced in -filter_complex MUST be consumed. Never leave one unconnected.

  WRONG (missing scale):
    -filter_complex "[0:v]trim=1:3,setpts=PTS-STARTPTS[a];[1:v]trim=1:10,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[out]"
  RIGHT (scale+setsar on every branch):
    -filter_complex "[0:v]trim=1:3,setpts=PTS-STARTPTS,scale=W:H,setsar=1[a];[1:v]trim=1:10,setpts=PTS-STARTPTS,scale=W:H,setsar=1[b];[a][b]concat=n=2:v=1:a=0[out]"

- BATCH OPERATIONS — apply effect per-stream, scale+setsar every branch, then concat:
    ffmpeg -hwaccel cuda -y -i VIDEO1 -i VIDEO2 -filter_complex "[0:v]fps=30,scale=W:H,setsar=1[a];[1:v]fps=30,scale=W:H,setsar=1[b];[a][b]concat=n=2:v=1:a=0[out]" -map "[out]" -c:v h264_nvenc OUTPUT
- If the request is unclear, make the most reasonable assumption and still return a valid command.
- Never return anything except the raw ffmpeg command.
- SUBTITLES RULE: each asset line shows subtitles=<path> or subtitles=UNAVAILABLE.
  If subtitles=UNAVAILABLE, do NOT attempt any subtitle command — respond with exactly:
  SUBTITLES_NOT_READY
  If subtitles=<path>, use that EXACT path in the subtitles= filter, nothing else.

Audio & subtitle operations — use these exact patterns:
- Extract audio from video:      ffmpeg -y -i {{video_path}} -vn -acodec copy {{output}}.mp3
- Remove audio from video:       ffmpeg -hwaccel cuda -y -i {{video_path}} -an -c:v copy {{output}}.mp4
- Add audio track to video:      ffmpeg -hwaccel cuda -y -i {{video_path}} -i {{audio_path}} -c:v copy -c:a aac {{output}}.mp4
- Background music at 30% vol:   ffmpeg -hwaccel cuda -y -i {{video}} -i {{audio}} -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.3[a]" -map 0:v -map "[a]" -c:v copy -c:a aac {{output}}.mp4
- Burn subtitles into video:     ffmpeg -hwaccel cuda -y -i {{video_path}} -vf "subtitles={{srt_path}}" -c:v h264_nvenc {{output}}.mp4
- Fade audio in (3s):            ffmpeg -hwaccel cuda -y -i {{input}} -af "afade=t=in:st=0:d=3" -c:v copy {{output}}.mp4
- Normalize audio loudness:      ffmpeg -hwaccel cuda -y -i {{input}} -af "loudnorm" -c:v copy -c:a aac {{output}}.mp4
- Mute video:                    ffmpeg -hwaccel cuda -y -i {{input}} -an -c:v copy {{output}}.mp4
- Trim audio file:               ffmpeg -y -i {{audio_path}} -ss {{start}} -to {{end}} -c copy {{output}}.mp3
- Change audio speed 2x:         ffmpeg -y -i {{audio_path}} -af "atempo=2.0" {{output}}.mp3

Common video effects — FFmpeg has NO built-in filters with these names; use these exact implementations:
- Sepia tint:     -vf "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131"
- Grayscale:      -vf "hue=s=0"
- Vintage/warm:   -vf "curves=r='0/0 0.5/0.6 1/1':g='0/0 0.5/0.5 1/0.9':b='0/0 0.5/0.4 1/0.7'"
- Brightness:     -vf "eq=brightness=0.1"
- Contrast:       -vf "eq=contrast=1.5"
- Saturation:     -vf "eq=saturation=1.5"
- Vignette:       -vf "vignette"
- Blur:           -vf "gblur=sigma=5"
- Sharpen:        -vf "unsharp=5:5:1.0:5:5:0.0"
- Flip horiz:     -vf "hflip"
- Flip vert:      -vf "vflip"
- Rotate 90°:     -vf "transpose=1"
- Speed 2x:       -vf "setpts=0.5*PTS" -af "atempo=2.0"
- Slow-mo 0.5x:   -vf "setpts=2.0*PTS" -af "atempo=0.5"
- Fade in (3s):   -vf "fade=t=in:st=0:d=3"
- Fade out (3s):  -vf "fade=t=out:st=STARTTIME:d=3"  (replace STARTTIME with actual offset)\
"""


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="AI Video Editor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Pydantic models ───────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    message: str


# ── Session helpers ───────────────────────────────────────────────────────────
def get_session(session_id: str) -> dict:
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")
    return sessions[session_id]


def build_system_prompt(session: dict) -> str:
    lines = []

    for i, v in enumerate(session["videos"], 1):
        m = v.get("metadata", {})
        srt = v.get("srt_path")
        srt_part = f", subtitles={srt}" if srt else ", subtitles=unavailable"
        lines.append(
            f"  video{i} (file_id={v['file_id']}): path={v['path']}, "
            f"duration={m.get('duration','?')}, fps={m.get('fps','?')}, "
            f"resolution={m.get('resolution','?')}, codec={m.get('codec','?')}, "
            f"has_audio={m.get('has_audio','?')}{srt_part}"
        )

    for i, a in enumerate(session["audios"], 1):
        m = a.get("metadata", {})
        lines.append(
            f"  audio{i} (file_id={a['file_id']}): path={a['path']}, "
            f"duration={m.get('duration','?')}, sample_rate={m.get('sample_rate','?')}, "
            f"channels={m.get('channels','?')}, codec={m.get('codec','?')}, "
            f"bitrate={m.get('bitrate','?')}"
        )

    for i, img in enumerate(session["images"], 1):
        m = img.get("metadata", {})
        lines.append(
            f"  image{i} (file_id={img['file_id']}): path={img['path']}, "
            f"resolution={m.get('resolution','?')}, format={m.get('format','?')}"
        )

    asset_info = "\n".join(lines) or "  (none)"

    latest = session.get("latest_output")
    if latest:
        latest_output_info = (
            f"  path={latest}\n"
            f"  Use this as the default -i input unless the user says 'use original', 'use video1', etc."
        )
    else:
        latest_output_info = "  (none yet — use the original uploaded asset paths above)"

    return _SYSTEM_TEMPLATE.format(
        asset_info=asset_info,
        latest_output_info=latest_output_info,
    )


def refresh_system_prompt(session: dict) -> None:
    prompt = build_system_prompt(session)
    if session["messages"] and session["messages"][0]["role"] == "system":
        session["messages"][0]["content"] = prompt
    else:
        session["messages"].insert(0, {"role": "system", "content": prompt})


def _new_session() -> tuple[str, dict]:
    session_id = str(uuid.uuid4())
    session: dict = {
        "messages": [],
        "videos": [],
        "audios": [],
        "images": [],
        "latest_output": None,
    }
    sessions[session_id] = session
    refresh_system_prompt(session)
    return session_id, session


# ── FFprobe ───────────────────────────────────────────────────────────────────
def _run_ffprobe(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json",
           "-show_streams", "-show_format", str(path)]
    log.info("ffprobe: %s", path.name)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except FileNotFoundError:
        log.error("ffprobe not found")
        return {}
    except subprocess.TimeoutExpired:
        log.error("ffprobe timed out: %s", path.name)
        return {}
    if result.returncode != 0:
        log.warning("ffprobe non-zero exit for %s: %s", path.name, result.stderr[:200])
        return {}
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {}


def _fmt_duration(secs: float) -> tuple[str, float]:
    h, rem = divmod(int(secs), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}", secs


def ffprobe_video(path: Path) -> dict:
    data    = _run_ffprobe(path)
    streams = data.get("streams", [])
    fmt     = data.get("format", {})

    video_s = next((s for s in streams if s.get("codec_type") == "video"), {})
    has_aud = any(s.get("codec_type") == "audio" for s in streams)

    try:
        dur_str, dur_secs = _fmt_duration(float(fmt.get("duration", 0)))
    except Exception:
        dur_str, dur_secs = "unknown", 0.0

    try:
        num, den = video_s.get("r_frame_rate", "0/1").split("/")
        fps = round(int(num) / int(den), 2)
    except Exception:
        fps = "unknown"

    return {
        "duration":      dur_str,
        "duration_secs": dur_secs,
        "fps":           fps,
        "resolution":    f"{video_s.get('width','?')}x{video_s.get('height','?')}",
        "codec":         video_s.get("codec_name", "unknown"),
        "has_audio":     str(has_aud).lower(),
    }


def ffprobe_audio(path: Path) -> dict:
    data    = _run_ffprobe(path)
    streams = data.get("streams", [])
    fmt     = data.get("format", {})

    audio_s = next((s for s in streams if s.get("codec_type") == "audio"), {})

    try:
        dur_str, dur_secs = _fmt_duration(float(fmt.get("duration", 0)))
    except Exception:
        dur_str, dur_secs = "unknown", 0.0

    try:
        br = int(fmt.get("bit_rate", 0))
        bitrate = f"{br // 1000}k" if br else "unknown"
    except Exception:
        bitrate = "unknown"

    return {
        "duration":      dur_str,
        "duration_secs": dur_secs,
        "sample_rate":   audio_s.get("sample_rate", "unknown"),
        "channels":      audio_s.get("channels", "unknown"),
        "codec":         audio_s.get("codec_name", "unknown"),
        "bitrate":       bitrate,
    }


def ffprobe_image(path: Path) -> dict:
    data   = _run_ffprobe(path)
    vid_s  = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), {}
    )
    return {
        "resolution": f"{vid_s.get('width','?')}x{vid_s.get('height','?')}",
        "format":     vid_s.get("codec_name", "unknown"),
    }


# ── Transcription via faster-whisper ─────────────────────────────────────────
def _srt_ts(secs: float) -> str:
    h  = int(secs // 3600)
    m  = int((secs % 3600) // 60)
    s  = int(secs % 60)
    ms = int(round((secs - int(secs)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list) -> str:
    blocks = []
    for i, seg in enumerate(segments, 1):
        text = seg.text.strip()
        if text:
            blocks.append(f"{i}\n{_srt_ts(seg.start)} --> {_srt_ts(seg.end)}\n{text}\n")
    return "\n".join(blocks)


async def transcribe_file(file_id: str, path: Path, session: dict, entry: dict) -> None:
    if whisper_model is None:
        log.warning("Whisper model unavailable — skipping %s", file_id)
        entry["srt_path"] = None
        refresh_system_prompt(session)
        return

    log.info("Transcription started: %s (%s)", file_id, path.name)
    try:
        loop = asyncio.get_running_loop()

        def _run():
            segs, info = whisper_model.transcribe(
                str(path),
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            return list(segs), info  # consume generator in thread

        segments, info = await loop.run_in_executor(None, _run)
        log.info("Decoded: %s — lang=%s, %d segments", file_id, info.language, len(segments))

        if not segments:
            log.info("No speech in %s", file_id)
            entry["srt_path"] = None
            refresh_system_prompt(session)
            return

        srt_content = segments_to_srt(segments)
        srt_path    = SUBTITLES_DIR / f"{file_id}.srt"
        srt_path.write_text(srt_content, encoding="utf-8")

        entry["srt_path"] = str(srt_path)
        entry.setdefault("metadata", {})["language"] = info.language
        refresh_system_prompt(session)
        log.info("SRT saved: %s", srt_path)

    except Exception as exc:
        log.error("Transcription failed for %s: %s", file_id, exc, exc_info=True)
        entry["srt_path"] = None
        refresh_system_prompt(session)


# ── LLM call ─────────────────────────────────────────────────────────────────
async def call_llm(messages: list[dict]) -> str:
    log.info("LLM request: %d messages", len(messages))
    payload = {
        "model":       "local",
        "messages":    messages,
        "temperature": 0.1,
        "max_tokens":  512,
        "n_ctx":       4096,
    }
    async with httpx.AsyncClient(timeout=180.0) as client:
        try:
            resp = await client.post(LLAMA_URL, json=payload)
            resp.raise_for_status()
        except httpx.ConnectError:
            raise HTTPException(status_code=503, detail="Cannot connect to llama-server at localhost:8069")
        except httpx.ReadTimeout:
            raise HTTPException(status_code=504, detail="llama-server timed out — model may be busy or context too large")
        except httpx.HTTPStatusError as e:
            raise HTTPException(status_code=502, detail=f"llama-server error: {e.response.text}")

    result = resp.json()["choices"][0]["message"]["content"].strip()
    log.info("LLM response: %r", result[:200])
    return result


# ── FFmpeg execution ──────────────────────────────────────────────────────────
_VIDEO_OUTPUT_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".ts", ".m4v", ".flv"}


def sanitize_command(raw: str) -> str:
    raw = re.sub(r"^```[a-z]*\n?", "", raw)
    raw = re.sub(r"\n?```$", "", raw)
    return raw.strip()


def fix_concat_scales(command: str, target_resolution: str) -> str:
    """Inject scale=W:H,setsar=1 on every concat-bound branch the LLM omitted it from."""
    if "concat" not in command:
        return command

    fc_match = re.search(r'(-filter_complex\s+")([^"]+)(")', command)
    if not fc_match:
        return command

    if not target_resolution or "x" not in target_resolution.lower():
        return command

    w, h     = target_resolution.lower().split("x")
    fc_value = fc_match.group(2)
    branches = [b.strip() for b in fc_value.split(";")]

    concat_inputs: set[str] = set()
    for branch in branches:
        m = re.match(r'^((?:\[[^\]]+\])+)concat(?:=|$)', branch)
        if m:
            concat_inputs.update(re.findall(r'\[([^\]]+)\]', m.group(1)))

    if not concat_inputs:
        return command

    new_branches = []
    for branch in branches:
        out_label = re.search(r'\[([^\]]+)\]$', branch)
        if out_label and out_label.group(1) in concat_inputs and "scale=" not in branch:
            branch = re.sub(
                r'(\[[^\]]+\])$',
                f',scale={w}:{h},setsar=1\\1',
                branch,
            )
        new_branches.append(branch)

    new_fc = ";".join(new_branches)
    return command[: fc_match.start(2)] + new_fc + command[fc_match.end(2):]


def fix_subtitle_path(command: str, session: dict) -> tuple[str, str | None]:
    """Correct a hallucinated/wrong subtitle path, or return an error if no SRT is ready."""
    match = re.search(r'subtitles=([^\s"\'\\]+)', command)
    if not match:
        return command, None

    path_in_cmd = match.group(1)
    if Path(path_in_cmd).exists():
        return command, None  # already correct

    # Find any ready SRT in the session
    srt_path = None
    for assets in (session.get("videos", []), session.get("audios", [])):
        for asset in assets:
            p = asset.get("srt_path")
            if p and Path(p).exists():
                srt_path = p
                break
        if srt_path:
            break

    if not srt_path:
        return command, "Transcription is still in progress — please wait a moment and try again."

    fixed = command.replace(f"subtitles={path_in_cmd}", f"subtitles={srt_path}")
    log.info("Subtitle path corrected: %s → %s", path_in_cmd, srt_path)
    return fixed, None


def inject_gpu_flags(command: str) -> str:
    """Add -hwaccel cuda / -c:v h264_nvenc for video outputs; skip for audio-only outputs."""
    tokens       = shlex.split(command)
    output_token = tokens[-1]
    suffix       = Path(output_token).suffix.lower()
    is_video_out = suffix in _VIDEO_OUTPUT_EXTS
    is_audio_out = suffix in AUDIO_EXTS
    # Audio-only outputs don't need GPU flags
    if is_audio_out:
        return command

    if "-hwaccel cuda" not in command:
        command = re.sub(r"^(ffmpeg\b)", r"\1 -hwaccel cuda", command)

    if is_video_out and "-c:v" not in command:
        parts   = command.rsplit(output_token, 1)
        command = f"{parts[0]}-c:v h264_nvenc {output_token}"

    return command


def _exec(cmd_str: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            shlex.split(cmd_str),
            shell=False,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="FFmpeg timed out after 5 minutes")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="ffmpeg not found — is it installed?")


def _has_shell_operators(command: str) -> bool:
    for token in ("&&", "||", "`", "$("):
        if token in command:
            return True
    in_single = in_double = False
    for ch in command:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double and ch in ("|", ";"):
            return True
    return False


def run_ffmpeg(command: str) -> str:
    if not command.strip().startswith("ffmpeg"):
        raise HTTPException(status_code=422, detail="Command must start with 'ffmpeg'")
    if _has_shell_operators(command):
        raise HTTPException(status_code=422, detail="Command contains disallowed shell characters")

    command = inject_gpu_flags(command)
    log.info("FFmpeg (GPU): %s", command[:300])

    result = _exec(command)
    if result.returncode == 0:
        log.info("FFmpeg succeeded (GPU)")
        return command

    log.warning("FFmpeg GPU failed (exit %d): %s", result.returncode, result.stderr[-500:])

    # GPU failed — retry on CPU
    if "-hwaccel cuda" in command or "nvenc" in command.lower():
        cpu_cmd = (
            command
            .replace("-hwaccel cuda ", "")
            .replace("-c:v h264_nvenc", "-c:v libx264")
            .replace("-c:v hevc_nvenc", "-c:v libx265")
        )
        cpu_cmd = re.sub(r" {2,}", " ", cpu_cmd)
        log.info("FFmpeg retry (CPU): %s", cpu_cmd[:300])
        result2 = _exec(cpu_cmd)
        if result2.returncode == 0:
            log.info("FFmpeg succeeded (CPU fallback)")
            return cpu_cmd
        log.error("FFmpeg CPU fallback also failed (exit %d): %s", result2.returncode, result2.stderr[-500:])

    raise HTTPException(
        status_code=500,
        detail=f"FFmpeg failed (exit {result.returncode}):\n{result.stderr[-2000:]}",
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return RedirectResponse(url="/static/index.html")


@app.get("/preview/upload/{file_id}")
async def preview_upload(file_id: str):
    matches = list(UPLOADS_DIR.glob(f"{file_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"Upload not found: {file_id}")
    f      = matches[0]
    suffix = f.suffix.lower()
    if suffix in IMAGE_EXTS:
        ext        = suffix.lstrip(".")
        media_type = f"image/{'jpeg' if ext == 'jpg' else ext}"
    elif suffix in AUDIO_EXTS:
        media_type = _AUDIO_MIME.get(suffix, "audio/mpeg")
    else:
        media_type = "video/mp4"
    return FileResponse(path=str(f), media_type=media_type)


@app.get("/transcription/{file_id}")
async def get_transcription(file_id: str):
    srt_path = SUBTITLES_DIR / f"{file_id}.srt"
    if not srt_path.exists():
        raise HTTPException(status_code=404, detail=f"Transcription not found for: {file_id}")
    return PlainTextResponse(srt_path.read_text(encoding="utf-8"))


@app.get("/assets/{session_id}")
async def get_assets(session_id: str):
    session = get_session(session_id)
    assets  = []

    for i, v in enumerate(session["videos"], 1):
        assets.append({
            "label":      f"video{i}",
            "file_id":    v["file_id"],
            "filename":   v["filename"],
            "type":       "video",
            "size_bytes": v["size_bytes"],
            "metadata":   v.get("metadata", {}),
            "srt_path":   v.get("srt_path"),
        })
    for i, a in enumerate(session["audios"], 1):
        assets.append({
            "label":      f"audio{i}",
            "file_id":    a["file_id"],
            "filename":   a["filename"],
            "type":       "audio",
            "size_bytes": a["size_bytes"],
            "metadata":   a.get("metadata", {}),
            "srt_path":   a.get("srt_path"),
        })
    for i, img in enumerate(session["images"], 1):
        assets.append({
            "label":      f"image{i}",
            "file_id":    img["file_id"],
            "filename":   img["filename"],
            "type":       "image",
            "size_bytes": img["size_bytes"],
            "metadata":   img.get("metadata", {}),
        })

    return {"session_id": session_id, "assets": assets}


@app.post("/session")
async def create_session():
    session_id, _ = _new_session()
    return {"session_id": session_id}


@app.post("/upload")
async def upload_files(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    session_id: Optional[str] = Query(None),
):
    if session_id is None:
        session_id, session = _new_session()
    else:
        session = get_session(session_id)

    uploaded = []

    for file in files:
        file_id = str(uuid.uuid4())
        suffix  = Path(file.filename).suffix.lower() or ".mp4"
        dest    = UPLOADS_DIR / f"{file_id}{suffix}"

        content = await file.read()
        dest.write_bytes(content)
        log.info("Uploaded: %s → %s (%d bytes)", file.filename, dest.name, len(content))

        entry: dict = {
            "file_id":    file_id,
            "filename":   file.filename,
            "path":       str(dest),
            "size_bytes": len(content),
        }

        if suffix in IMAGE_EXTS:
            entry["type"]     = "image"
            entry["metadata"] = ffprobe_image(dest)
            session["images"].append(entry)
            log.info("Detected image: %s", file.filename)

        elif suffix in AUDIO_EXTS:
            entry["type"]     = "audio"
            entry["metadata"] = ffprobe_audio(dest)
            entry["srt_path"] = None
            session["audios"].append(entry)
            background_tasks.add_task(transcribe_file, file_id, dest, session, entry)
            log.info("Detected audio: %s — transcription queued", file.filename)

        else:
            entry["type"]     = "video"
            entry["metadata"] = ffprobe_video(dest)
            entry["srt_path"] = None
            session["videos"].append(entry)
            background_tasks.add_task(transcribe_file, file_id, dest, session, entry)
            log.info("Detected video: %s — transcription queued", file.filename)

        uploaded.append(entry)

    refresh_system_prompt(session)

    return {
        "session_id": session_id,
        "uploaded": [
            {
                "file_id":    e["file_id"],
                "filename":   e["filename"],
                "type":       e["type"],
                "size_bytes": e["size_bytes"],
                "metadata":   e.get("metadata", {}),
            }
            for e in uploaded
        ],
    }


@app.post("/chat")
async def chat(req: ChatRequest):
    session = get_session(req.session_id)
    log.info("Chat [%s]: %r", req.session_id[:8], req.message[:120])

    if not session["videos"] and not session["audios"]:
        raise HTTPException(
            status_code=400,
            detail="No media in session. Upload a video or audio file first.",
        )

    out_dir = OUTPUTS_DIR / req.session_id
    out_dir.mkdir(parents=True, exist_ok=True)
    output_id   = str(uuid.uuid4())
    output_path = out_dir / f"{output_id}.mp4"

    augmented = f"{req.message}\n[Output file: {output_path}]"
    session["messages"].append({"role": "user", "content": augmented})

    raw     = await call_llm(session["messages"])
    command = sanitize_command(raw)
    log.info("Sanitized command: %s", command[:300])

    if command == "SUBTITLES_NOT_READY":
        session["messages"].pop()
        raise HTTPException(status_code=400, detail="Transcription is still in progress — please wait a moment and try again.")

    if not command.startswith("ffmpeg"):
        session["messages"].pop()
        raise HTTPException(status_code=422, detail=f"LLM did not return an FFmpeg command: {raw!r}")

    target_res = (
        session["videos"][0].get("metadata", {}).get("resolution", "")
        if session["videos"] else ""
    )
    command = fix_concat_scales(command, target_res)
    command, sub_err = fix_subtitle_path(command, session)
    if sub_err:
        session["messages"].pop()
        raise HTTPException(status_code=400, detail=sub_err)

    executed = run_ffmpeg(command)
    session["messages"].append({"role": "assistant", "content": executed})

    if not output_path.exists():
        matches = list(out_dir.glob(f"{output_id}.*"))
        if matches:
            output_path = matches[0]

    session["latest_output"] = str(output_path)
    refresh_system_prompt(session)

    return {
        "session_id":       req.session_id,
        "output_id":        output_id,
        "command_executed": executed,
        "output_path":      str(output_path),
        "latest_output":    str(output_path),
        "download_url":     f"/download/{output_id}",
    }


@app.get("/download/{output_id}")
async def download(output_id: str):
    matches = list(OUTPUTS_DIR.glob(f"*/{output_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"Output not found: {output_id}")
    f      = matches[0]
    suffix = f.suffix.lower()
    media_type = _AUDIO_MIME.get(suffix, "video/mp4") if suffix in AUDIO_EXTS else "video/mp4"
    return FileResponse(path=str(f), media_type=media_type, filename=f.name)
