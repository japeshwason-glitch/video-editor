"""Shared media helpers — ffprobe metadata, SRT formatting, and the faster-whisper
singleton. Imported by both the chat editor (main.py) and the template pipeline so
neither duplicates logic nor loads the Whisper model twice.
"""
import ctypes
import glob as _glob
import json
import logging
import subprocess
from pathlib import Path

# Preload the GPU-compiled ctranslate2 shared lib so faster-whisper finds it
# regardless of whether LD_LIBRARY_PATH was set externally.
_CT2_DIR = Path(__file__).parent / "env/lib/python3.12/site-packages/ctranslate2"
for _so in _glob.glob(str(_CT2_DIR / "libctranslate2.so.4")):
    try:
        ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        pass

log = logging.getLogger(__name__)

# ── Extension / mime tables ───────────────────────────────────────────────────
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".flv", ".m4v", ".ts"}
AUDIO_EXTS = {".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".tif"}

_AUDIO_MIME = {
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".aac": "audio/aac",
    ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4",
}


# ── faster-whisper singleton ──────────────────────────────────────────────────
_whisper_model = None
_whisper_loaded = False
_cpu_model = None
_cpu_model_loaded = False


def get_whisper_model():
    """Load the Whisper model once (cuda/float16, cpu/int8 fallback) and cache it.
    Returns None if the model could not be loaded at all."""
    global _whisper_model, _whisper_loaded
    if _whisper_loaded:
        return _whisper_model

    _whisper_loaded = True
    from faster_whisper import WhisperModel  # imported lazily so import-time stays cheap
    try:
        _whisper_model = WhisperModel("medium", device="cuda", compute_type="float16")
        log.info("faster-whisper: cuda / float16")
    except Exception as e:
        log.warning("CUDA unavailable, falling back to cpu/int8: %s", e)
        try:
            _whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
            log.info("faster-whisper: cpu / int8")
        except Exception as e2:
            log.error("Failed to load faster-whisper: %s", e2)
            _whisper_model = None
    return _whisper_model


def _get_cpu_model():
    """Lazily load a CPU-only Whisper model for use as a CUDA failure fallback."""
    global _cpu_model, _cpu_model_loaded
    if _cpu_model_loaded:
        return _cpu_model
    _cpu_model_loaded = True
    try:
        from faster_whisper import WhisperModel
        _cpu_model = WhisperModel("medium", device="cpu", compute_type="float32")
        log.info("faster-whisper: cpu / float32 (fallback loaded)")
    except Exception as e:
        log.error("Failed to load CPU fallback whisper model: %s", e)
        _cpu_model = None
    return _cpu_model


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

    try:
        br = int(fmt.get("bit_rate", 0))
        bitrate = f"{br // 1000}k" if br else "unknown"
    except Exception:
        bitrate = "unknown"

    return {
        "duration":      dur_str,
        "duration_secs": dur_secs,
        "fps":           fps,
        "width":         video_s.get("width"),
        "height":        video_s.get("height"),
        "resolution":    f"{video_s.get('width','?')}x{video_s.get('height','?')}",
        "codec":         video_s.get("codec_name", "unknown"),
        "bitrate":       bitrate,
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


# ── SRT formatting ──────────────────────────────────────────────────────────--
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


_TRANSCRIBE_KWARGS = dict(beam_size=5, vad_filter=True, condition_on_previous_text=False)


def transcribe_segments(path: Path) -> tuple[list, object | None]:
    """Run Whisper synchronously and return (segments, info). ([], None) on failure
    or when no model is available. Safe to call from a worker thread.

    Automatically falls back to CPU if the CUDA model raises a runtime error
    (e.g. PTX version mismatch between ctranslate2 and the installed CUDA driver)."""
    model = get_whisper_model()
    if model is None:
        return [], None
    try:
        segs, info = model.transcribe(str(path), **_TRANSCRIBE_KWARGS)
        return list(segs), info
    except RuntimeError as e:
        err = str(e).lower()
        if any(kw in err for kw in ("cuda", "ptx", "gpu", "nvidiasmi")):
            log.warning("CUDA transcription failed (%s), retrying on CPU: %s", path.name, e)
            cpu = _get_cpu_model()
            if cpu is None:
                return [], None
            try:
                segs, info = cpu.transcribe(str(path), **_TRANSCRIBE_KWARGS)
                return list(segs), info
            except Exception as e2:
                log.error("CPU fallback transcription also failed for %s: %s", path.name, e2, exc_info=True)
                return [], None
        log.error("Transcription failed for %s: %s", path, e, exc_info=True)
        return [], None
    except Exception as e:
        log.error("Transcription failed for %s: %s", path, e, exc_info=True)
        return [], None
