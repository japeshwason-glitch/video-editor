"""FastAPI router for the template pipeline. Mounted by main.py under /template.

Endpoints:
  POST /template/run                 multipart video → {job_id}; pipeline starts async
  GET  /template/status/{job_id}     job state (steps, progress, topic, metrics, ...)
  GET  /template/result/{job_id}     stream the final video (404 until ready)
  GET  /template/logo/{job_id}       stream the generated logo PNG (404 if none)
"""
import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from media import VIDEO_EXTS
from .config import load_config
from .jobs import store
from .pipeline import run_pipeline

log = logging.getLogger(__name__)

UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

router = APIRouter(prefix="/template", tags=["template"])


@router.post("/run")
async def run(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower() or ".mp4"
    if suffix not in VIDEO_EXTS:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported video type '{suffix}'. Allowed: {sorted(VIDEO_EXTS)}")

    file_id = str(uuid.uuid4())
    dest = UPLOADS_DIR / f"tmpl_{file_id}{suffix}"
    content = await file.read()
    dest.write_bytes(content)
    log.info("Template upload: %s → %s (%d bytes)", file.filename, dest.name, len(content))

    job = store.create(source_path=str(dest), source_name=file.filename or dest.name)
    asyncio.create_task(run_pipeline(job, load_config()))
    return {"job_id": job.id}


@router.get("/status/{job_id}")
async def status(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return job.to_public_dict()


@router.get("/result/{job_id}")
async def result(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if not job.output_path or not Path(job.output_path).exists():
        raise HTTPException(status_code=404, detail="Result not ready")
    return FileResponse(path=job.output_path, media_type="video/mp4",
                        filename=f"enhanced_{job_id[:8]}.mp4")


@router.get("/logo/{job_id}")
async def logo(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    if not job.logo_path or not Path(job.logo_path).exists():
        raise HTTPException(status_code=404, detail="No logo for this job")
    return FileResponse(path=job.logo_path, media_type="image/png",
                        filename=f"logo_{job_id[:8]}.png")
