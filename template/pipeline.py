"""Async orchestrator: runs the 11 template steps for a Job, updating its state.

Blocking work (FFmpeg, Whisper, provider HTTP) runs in the default executor so the
event loop stays responsive. Non-critical steps (subtitles, topic, logo, bg_remove,
logo_clips) degrade to 'skipped' on failure; only enhance, composite, and assemble
are fatal.
"""
import asyncio
import functools
import logging
import shutil
from pathlib import Path

from . import steps
from .config import TemplateConfig
from .jobs import Job
from .providers.logo import get_logo_provider, remove_background_slazzer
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

        # 4. Subtitles (transcribe → SRT)
        job.set_step("subtitles", "running")
        srt_path = SUBTITLES_DIR / f"tmpl_{job.id}.srt"
        has_subs = await _ex(steps.transcribe_srt, src, srt_path)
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

        # 6. Logo generation
        job.set_step("logo", "running")
        logo_path = workdir / "logo.png"
        provider = get_logo_provider(cfg)
        logo_ok = await _ex(
            provider.generate,
            topic.get("logo_prompt", ""),
            topic.get("brand_name", "Studio"),
            logo_path,
        )
        if logo_ok:
            job.logo_path = str(logo_path)
            job.set_step("logo", "done", f"via {provider.name}")
        else:
            job.set_step("logo", "skipped", f"{provider.name}: unavailable")

        # 6a. Background removal via Slazzer
        job.set_step("bg_remove", "running")
        if logo_ok and cfg.slazzer_api_key:
            transparent = workdir / "logo_transparent.png"
            bg_ok = await _ex(
                remove_background_slazzer,
                logo_path,
                cfg.slazzer_api_key,
                transparent,
            )
            if bg_ok:
                logo_path = transparent
                job.logo_path = str(transparent)
                job.set_step("bg_remove", "done", "background removed")
            else:
                job.set_step("bg_remove", "skipped", "Slazzer unavailable — using original logo")
        elif logo_ok:
            job.set_step("bg_remove", "skipped", "SLAZZER_API_KEY not set")
        else:
            job.set_step("bg_remove", "skipped", "no logo to process")

        # 6b. Logo clips (intro + outro)
        job.set_step("logo_clips", "running")
        intro_path = workdir / "intro.mp4"
        outro_path = workdir / "outro.mp4"
        W, H = cfg.target_wh
        use_bookend = False
        if logo_ok:
            dur = cfg.logo_clip_duration
            ok_i, _ = await _ex(
                steps.create_logo_clip,
                logo_path, intro_path, W, H, dur, cfg.logo_clip_bg,
            )
            if ok_i:
                ok_o, _ = await _ex(
                    steps.create_logo_clip,
                    logo_path, outro_path, W, H, dur, cfg.logo_clip_bg,
                )
                use_bookend = ok_o
            if use_bookend:
                job.set_step("logo_clips", "done", f"intro+outro {dur}s each")
            else:
                job.set_step("logo_clips", "skipped", "clip render failed — no bookend")
        else:
            job.set_step("logo_clips", "skipped", "no logo available")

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

        # 7b. Assemble (intro + composited + outro)
        job.set_step("assemble", "running")
        final = workdir / "final.mp4"
        if use_bookend:
            has_audio = str(enhanced_meta.get("has_audio", "false")).lower() == "true"
            ok, detail = await _ex(
                steps.assemble_bookend,
                intro_path,
                composited,
                outro_path,
                final,
                has_audio,
            )
            if not ok:
                job.set_step("assemble", "error", detail)
                raise _FatalStep(f"Assembly failed: {detail}")
            job.set_step("assemble", "done", detail)
        else:
            shutil.copy2(str(composited), str(final))
            job.set_step("assemble", "skipped", "no bookend clips — composite is final output")

        job.output_path = str(final)

        # 8. Quality metrics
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
