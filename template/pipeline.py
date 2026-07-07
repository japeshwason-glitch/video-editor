"""Async orchestrator: runs the 9 template steps for a Job, updating its state.

Blocking work (FFmpeg, Whisper, provider HTTP) runs in the default executor so the
event loop stays responsive. Non-critical steps (subtitles, topic, logo_prep,
logo_reveal) degrade to 'skipped' on failure; only enhance and composite are
fatal.
"""
import asyncio
import functools
import logging
import shutil
from pathlib import Path

from . import steps
from .config import TemplateConfig
from .jobs import Job
from .providers.logo_cutout import ensure_transparent_logo
from .providers.topic import extract_topic

log = logging.getLogger(__name__)

OUTPUTS_DIR   = Path("outputs")
SUBTITLES_DIR = Path("subtitles")


class _FatalStep(Exception):
    pass


async def _ex(func, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args))


async def run_pipeline(job: Job, cfg: TemplateConfig) -> None:
    src = Path(job.source_path)
    workdir = OUTPUTS_DIR / "template" / job.id
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        job.status = "running"
        log.info("Template pipeline start: job=%s src=%s", job.id, src.name)

        # 1. Probe original
        job.set_step("probe", "running")
        before = await _ex(steps.probe_metrics, src)
        job.metrics["before"] = before
        job.set_step("probe", "done", before.get("resolution", ""))

        # 2/3. Enhance (+ denoise folded into one pass)
        job.set_step("enhance", "running")
        enhanced = workdir / "enhanced.mp4"
        ok, detail = await _ex(steps.enhance, src, enhanced, cfg, before)
        if not ok:
            job.set_step("enhance", "error", detail)
            raise _FatalStep(f"Enhancement failed: {detail}")
        job.set_step("enhance", "done", detail)
        job.set_step("denoise", "done", "hqdn3d applied in enhance pass")

        enhanced_meta = await _ex(steps.probe_metrics, enhanced)
        video_duration = float(enhanced_meta.get("duration_secs") or 0.0)
        video_w = enhanced_meta.get("width") or 0
        video_h = enhanced_meta.get("height") or 0

        # 4. Subtitles (transcribe → SRT), keeping segments for the reveal step
        job.set_step("subtitles", "running")
        srt_path = SUBTITLES_DIR / f"tmpl_{job.id}.srt"
        has_subs, segments = await _ex(steps.transcribe_srt, src, srt_path)
        job.set_step(
            "subtitles",
            "done" if has_subs else "skipped",
            "" if has_subs else "no speech detected",
        )

        # 5. Topic extraction
        job.set_step("topic", "running")
        transcript_text = srt_path.read_text(encoding="utf-8") if has_subs else ""
        topic = await _ex(extract_topic, transcript_text, cfg)
        job.topic = topic
        job.set_step("topic", "done", topic.get("topic", ""))

        # 7. Composite (subtitles + fades on main video — no logo overlay)
        job.set_step("composite", "running")
        composited = workdir / "composited.mp4"
        ok, detail = await _ex(
            steps.composite,
            enhanced,
            composited,
            cfg,
            enhanced_meta,
            srt_path if has_subs else None,
        )
        if not ok:
            job.set_step("composite", "error", detail)
            raise _FatalStep(f"Compositing failed: {detail}")
        job.set_step("composite", "done", detail)

        # 7.5. Logo prep (cut out a real transparent logo from a flattened upload)
        job.set_step("logo_prep", "running")
        logo_path = Path(job.logo_path) if job.logo_path else None
        if logo_path and logo_path.exists():
            prepped_path = workdir / "logo_prepped.png"
            prep_ok, prep_detail = await _ex(ensure_transparent_logo, logo_path, prepped_path)
            if prep_ok:
                logo_path = prepped_path
                job.set_step("logo_prep", "done", prep_detail)
            else:
                job.set_step("logo_prep", "skipped", f"using original logo — {prep_detail}")
        else:
            job.set_step("logo_prep", "skipped", "no logo provided")

        # 8. Logo reveal (timed to the keyword mention, or the video's midpoint)
        job.set_step("logo_reveal", "running")
        final = workdir / "final.mp4"
        # Render the reveal clip at the video's *actual* dimensions, not the
        # configured target — enhance() only scales up to cfg.target_wh when the
        # source is smaller than it (see steps.enhance's `need_scale`); a source
        # already at or above the target passes through untouched, so the frame
        # this gets overlaid onto is not necessarily cfg.target_wh.
        W, H = (video_w, video_h) if video_w and video_h else cfg.target_wh
        reveal_done = False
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

        if not reveal_done:
            shutil.copy2(str(composited), str(final))

        job.output_path = str(final)

        # 9. Quality metrics
        job.set_step("metrics", "running")
        after = await _ex(steps.probe_metrics, final)
        job.metrics["after"] = after
        job.set_step("metrics", "done", after.get("resolution", ""))

        job.status = "done"
        log.info("Template pipeline done: job=%s → %s", job.id, final)

    except _FatalStep as e:
        job.status = "error"
        job.error = str(e)
        log.error("Template pipeline failed: job=%s: %s", job.id, e)
    except Exception as e:
        job.status = "error"
        job.error = f"Unexpected error: {e}"
        for s in job.steps:
            if s.status == "running":
                s.status = "error"
                s.detail = str(e)
        log.error("Template pipeline crashed: job=%s: %s", job.id, e, exc_info=True)
