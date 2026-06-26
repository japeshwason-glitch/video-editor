"""Async orchestrator: runs the 8 template steps for a Job, updating its state.

Blocking work (FFmpeg, Whisper, provider HTTP) runs in the default executor so the
event loop stays responsive. Non-critical steps (subtitles, topic, logo) degrade to
'skipped' on failure; only the enhance and composite passes are fatal.
"""
import asyncio
import functools
import logging
from pathlib import Path

from . import steps
from .config import TemplateConfig
from .jobs import Job
from .providers.logo import get_logo_provider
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

        # 2/3. Enhance (+ denoise, folded into one pass)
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
        job.set_step("subtitles", "done" if has_subs else "skipped",
                     "" if has_subs else "no speech detected")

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
            provider.generate, topic.get("logo_prompt", ""),
            topic.get("brand_name", "Studio"), logo_path,
        )
        if logo_ok:
            job.logo_path = str(logo_path)
            job.set_step("logo", "done", f"via {provider.name}")
        else:
            job.set_step("logo", "skipped", f"{provider.name}: unavailable")

        # 7. Composite (logo + subtitles + fades)
        job.set_step("composite", "running")
        final = workdir / "final.mp4"
        ok, detail = await _ex(
            steps.composite, enhanced, final, cfg, enhanced_meta,
            srt_path if has_subs else None,
            Path(job.logo_path) if job.logo_path else None,
        )
        if not ok:
            job.set_step("composite", "error", detail)
            raise _FatalStep(f"Compositing failed: {detail}")
        job.output_path = str(final)
        job.set_step("composite", "done", detail)

        # 8. Quality metrics + final render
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
        # Mark whichever step was running as errored.
        for s in job.steps:
            if s.status == "running":
                s.status = "error"
                s.detail = str(e)
        log.error("Template pipeline crashed: job=%s: %s", job.id, e, exc_info=True)
