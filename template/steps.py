"""Individual pipeline steps: FFmpeg passes, transcription, and metrics.

Each function is synchronous and safe to run in a worker thread. FFmpeg passes try
the GPU (nvenc) first and fall back to CPU (libx264) — mirroring the chat editor's
behavior in main.py.
"""
import logging
import subprocess
from pathlib import Path

from media import ffprobe_video, segments_to_srt, transcribe_segments

log = logging.getLogger(__name__)

_FFMPEG_TIMEOUT = 1800  # 30 min per pass


# ── Low-level runner ──────────────────────────────────────────────────────────
def _run(cmd: list[str]) -> tuple[bool, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=_FFMPEG_TIMEOUT)
    except FileNotFoundError:
        return False, "ffmpeg not found — is it installed?"
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timed out"
    if r.returncode == 0:
        return True, ""
    return False, (r.stderr or "")[-1500:]


def _to_cpu(cmd: list[str]) -> list[str]:
    """Strip GPU decode + swap nvenc encoder for libx264/libx265."""
    out: list[str] = []
    skip_next = False
    for i, tok in enumerate(cmd):
        if skip_next:
            skip_next = False
            continue
        if tok == "-hwaccel":
            skip_next = True   # also drop the following "cuda"
            continue
        if tok == "h264_nvenc":
            out.append("libx264"); continue
        if tok == "hevc_nvenc":
            out.append("libx265"); continue
        if tok == "p5":  # nvenc preset value → libx264 preset
            out.append("medium"); continue
        out.append(tok)
    return out


def _run_with_fallback(gpu_cmd: list[str]) -> tuple[bool, str]:
    ok, err = _run(gpu_cmd)
    if ok:
        return True, "gpu"
    log.warning("FFmpeg GPU pass failed, retrying on CPU: %s", err[-300:])
    ok2, err2 = _run(_to_cpu(gpu_cmd))
    if ok2:
        return True, "cpu"
    return False, err2


# ── Metrics ───────────────────────────────────────────────────────────────────
def probe_metrics(path: Path) -> dict:
    m = ffprobe_video(path)
    size = path.stat().st_size if path.exists() else 0
    return {
        "resolution":    m.get("resolution"),
        "width":         m.get("width"),
        "height":        m.get("height"),
        "fps":           m.get("fps"),
        "bitrate":       m.get("bitrate"),
        "duration":      m.get("duration"),
        "duration_secs": m.get("duration_secs", 0.0),
        "codec":         m.get("codec"),
        "size_bytes":    size,
        "size_mb":       round(size / 1048576, 2),
    }


# ── Step: enhance (upscale + sharpen + eq + denoise) ───────────────────────────
def enhance(src: Path, dst: Path, cfg, before: dict) -> tuple[bool, str]:
    W, H = cfg.target_wh
    src_w = before.get("width") or 0
    src_h = before.get("height") or 0
    need_scale = (isinstance(src_w, int) and isinstance(src_h, int)
                  and src_w > 0 and src_h > 0 and (src_w < W or src_h < H))

    vf: list[str] = []
    if need_scale:
        vf.append(f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos")
        vf.append(f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2")
        vf.append("setsar=1")
    # Enhancement + denoise (hqdn3d) — one decode/encode for both reported steps.
    vf.append("unsharp=5:5:0.8:5:5:0.0")
    vf.append("eq=contrast=1.05:saturation=1.08:brightness=0.02")
    vf.append("hqdn3d=1.5:1.5:6:6")
    vf_str = ",".join(vf)

    cmd = [
        "ffmpeg", "-y", "-hwaccel", "cuda", "-i", str(src),
        "-vf", vf_str,
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    ok, info = _run_with_fallback(cmd)
    detail = f"scaled→{W}x{H}" if need_scale else "enhanced at source resolution"
    return ok, (detail + f" ({info})" if ok else info)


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
        "-f", "lavfi", "-i", "aevalsrc=0:c=stereo:r=44100",
        "-loop", "1", "-i", str(logo_path),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "1:a",
        "-t", str(duration),
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-ar", "44100", "-b:a", "192k",
        str(out_path),
    ]
    return _run_with_fallback(cmd)


# ── Step: composite (logo overlay + subtitles burn + fades) ────────────────────
def _overlay_xy(position: str, pad: int) -> str:
    return {
        "top-right":    f"W-w-{pad}:{pad}",
        "top-left":     f"{pad}:{pad}",
        "bottom-right": f"W-w-{pad}:H-h-{pad}",
        "bottom-left":  f"{pad}:H-h-{pad}",
    }.get(position, f"W-w-{pad}:{pad}")


def _escape_sub_path(path: Path) -> str:
    # The subtitles filter parses ':' and '\'; quote the value to be safe.
    s = str(path).replace("\\", "\\\\").replace("'", r"\'")
    return f"subtitles=filename='{s}'"


def build_composite_filter(cfg, enhanced_meta: dict, srt_path: Path | None,
                           logo_path: Path | None) -> tuple[str, bool]:
    """Returns (filter_complex, uses_logo)."""
    W, _H = cfg.target_wh
    F = cfg.fade_seconds
    dur = float(enhanced_meta.get("duration_secs") or 0.0)
    do_fade = dur > (2 * F + 0.5)
    fade_out_st = max(0.0, dur - F)
    pad = max(8, int(W * 0.025))
    logo_w = max(48, int(W * 0.15))

    fades = ""
    if do_fade:
        fades = f",fade=t=in:st=0:d={F},fade=t=out:st={fade_out_st:.2f}:d={F}"

    use_logo = bool(logo_path)
    if use_logo:
        base = []
        if srt_path:
            base.append(_escape_sub_path(srt_path))
        base.append("setsar=1")
        base_chain = ",".join(base)
        pos = _overlay_xy(cfg.logo_position, pad)
        fc = (
            f"[0:v]{base_chain}[base];"
            f"[1:v]scale={logo_w}:-1[lg];"
            f"[base][lg]overlay={pos}[ov];"
            f"[ov]null{fades}[v]"
        )
        return fc, True

    chain = []
    if srt_path:
        chain.append(_escape_sub_path(srt_path))
    chain.append("setsar=1")
    fc = f"[0:v]{','.join(chain)}{fades}[v]"
    return fc, False


def composite(enhanced: Path, dst: Path, cfg, enhanced_meta: dict,
              srt_path: Path | None, logo_path: Path | None) -> tuple[bool, str]:
    fc, use_logo = build_composite_filter(cfg, enhanced_meta, srt_path, logo_path)

    cmd = ["ffmpeg", "-y", "-hwaccel", "cuda", "-i", str(enhanced)]
    if use_logo:
        cmd += ["-i", str(logo_path)]
    cmd += [
        "-filter_complex", fc,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    ok, info = _run_with_fallback(cmd)
    bits = []
    if logo_path:
        bits.append("logo")
    if srt_path:
        bits.append("subtitles")
    bits.append("fades")
    detail = "+".join(bits)
    return ok, (f"{detail} ({info})" if ok else info)
