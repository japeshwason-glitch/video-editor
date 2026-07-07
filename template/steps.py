"""Individual pipeline steps: FFmpeg passes, transcription, and metrics.

Each function is synchronous and safe to run in a worker thread. FFmpeg passes try
the GPU (nvenc) first and fall back to CPU (libx264) — mirroring the chat editor's
behavior in main.py.
"""
import logging
import re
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
    pops up centered (with a slight overshoot), holds, eases into a shrink toward
    `corner`, holds again, then fades out. A soft drop shadow trails the logo for
    its whole visible lifetime.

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

    # Ease-out-cubic progress for the shrink phase (0 at hold1_end, 1 at shrink_end).
    shrink_p = f"((t-{hold1_end})/{shrink_dur})"
    eased    = f"(1-pow(1-{shrink_p},3))"

    # Pop-in-with-overshoot progress for 0→hold1_end: an ease-out-back curve,
    # f(q) = 1 - c3*u^3 + c1*u^2 where u=1-q, so it runs 0→~1.1→1 as q runs 0→1.
    # Written in terms of u (always >= 0 for q in [0,1]) because ffmpeg's `pow`
    # is undefined for a negative base, and (q-1) would otherwise go negative.
    _EASE_BACK_C1 = 1.70158
    _EASE_BACK_C3 = _EASE_BACK_C1 + 1
    pop_u = f"(({hold1_end}-t)/{hold1_end})"
    pop_factor = (
        f"(1-{_EASE_BACK_C3}*pow({pop_u},3)+{_EASE_BACK_C1}*pow({pop_u},2))"
    )
    # Clamp the pop-in width away from 0 — a literal 0px width would make the
    # scale filter fail outright at t=0.
    pop_scale_w = f"max(48,{center_w}*{pop_factor})"

    scale_w = (
        f"if(lte(t,{hold1_end}),{pop_scale_w},"
        f"if(lte(t,{shrink_end}),{center_w}-{eased}*{delta_w},"
        f"{corner_w}))"
    )
    ov_x = (
        f"if(lte(t,{hold1_end}),(W-w)/2,"
        f"if(lte(t,{shrink_end}),(W-w)/2-{eased}*((W-w)/2-({corner_x})),"
        f"({corner_x})))"
    )
    ov_y = (
        f"if(lte(t,{hold1_end}),(H-h)/2,"
        f"if(lte(t,{shrink_end}),(H-h)/2-{eased}*((H-h)/2-({corner_y})),"
        f"({corner_y})))"
    )

    # Drop shadow: a blurred, darkened, dimmed, offset copy of the logo, baked
    # into a single flattened "logo+shadow" image *before* the dynamic
    # scale/fade/position animation runs. Blurring the animated (eval=frame)
    # layer directly — i.e. split it post-scale and boxblur one branch — was
    # tried first, but reliably crashed or froze ffmpeg's filtergraph scheduler
    # (confirmed empirically: boxblur on a per-frame-resizing stream corrupts
    # memory, and even a plain `lut` downstream of a `split` fed by an
    # eval=frame scale desyncs that branch and freezes it mid-animation).
    # Compositing the shadow once, on a static/padded copy of the source logo,
    # sidesteps the bug entirely — the flattened result is then scaled, faded,
    # and positioned as a single unit via the exact same pipeline the sharp
    # logo alone used before, so shadow and logo move in perfect lockstep.
    shadow_pad = 20
    shadow_dx, shadow_dy = 6, 6

    fc = (
        f"[0:v]format=yuva420p[bg];"
        f"[1:v]format=yuva420p,"
        f"pad=w=iw+{2 * shadow_pad}:h=ih+{2 * shadow_pad}:x={shadow_pad}:y={shadow_pad}:color=black@0.0,"
        f"split=2[logo_sharp][logo_shadow_src];"
        f"[logo_shadow_src]boxblur=6:2,lut=y=0:u=128:v=128:a=val*0.45[logo_shadow];"
        f"[logo_shadow][logo_sharp]overlay=x={shadow_dx}:y={shadow_dy}[logo_composed];"
        f"[logo_composed]scale=w='{scale_w}':h=-1:eval=frame,format=yuva420p,"
        f"fade=t=in:st=0:d=0.4:alpha=1,"
        f"fade=t=out:st={hold2_end}:d=0.4:alpha=1[lg];"
        f"[bg][lg]overlay=x='{ov_x}':y='{ov_y}'[v]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=black@0.0:size={W}x{H}:rate=25:d={duration},format=yuva420p",
        "-loop", "1", "-i", str(logo_path),
        "-filter_complex", fc,
        "-map", "[v]",
        "-t", str(duration),
        "-c:v", "qtrle",
        str(out_path),
    ]
    return _run(cmd)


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


def _escape_sub_path(path: Path) -> str:
    # The subtitles filter parses ':' and '\'; quote the value to be safe.
    s = str(path).replace("\\", "\\\\").replace("'", r"\'")
    return f"subtitles=filename='{s}'"


def build_composite_filter(cfg, enhanced_meta: dict, srt_path: Path | None) -> str:
    """Return a filter_complex string for subtitles + fades only.

    Logo overlay removed — logo presence is now expressed via bookend clips.
    """
    F = cfg.fade_seconds
    dur = float(enhanced_meta.get("duration_secs") or 0.0)
    do_fade = dur > (2 * F + 0.5)
    fade_out_st = max(0.0, dur - F)

    fades = ""
    if do_fade:
        fades = f",fade=t=in:st=0:d={F},fade=t=out:st={fade_out_st:.2f}:d={F}"

    chain: list[str] = []
    if srt_path:
        chain.append(_escape_sub_path(srt_path))
    chain.append("setsar=1")
    return f"[0:v]{','.join(chain)}{fades}[v]"


def composite(
    enhanced: Path,
    dst: Path,
    cfg,
    enhanced_meta: dict,
    srt_path: Path | None,
) -> tuple[bool, str]:
    """Burn subtitles and fades into the enhanced video. Logo overlay removed."""
    fc = build_composite_filter(cfg, enhanced_meta, srt_path)
    cmd = [
        "ffmpeg", "-y", "-hwaccel", "cuda", "-i", str(enhanced),
        "-filter_complex", fc,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "h264_nvenc", "-preset", "p5",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(dst),
    ]
    ok, info = _run_with_fallback(cmd)
    bits = ["subtitles"] if srt_path else []
    bits.append("fades")
    detail = "+".join(bits)
    return ok, (f"{detail} ({info})" if ok else info)
