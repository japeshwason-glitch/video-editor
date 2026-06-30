"""In-memory job model + store for the template pipeline.

Consistent with the existing app, which keeps chat sessions in memory. Jobs are
keyed by a generated UUID and serialized to a plain dict for the status endpoint.
"""
import threading
import uuid
from dataclasses import dataclass, field

# Ordered pipeline steps shown in the UI. The single FFmpeg enhance pass covers
# both "enhance" and "denoise"; both are reported so the user sees each effect.
STEP_DEFS: list[tuple[str, str]] = [
    ("probe",      "Analyzing source"),
    ("enhance",    "Upscaling & enhancing"),
    ("denoise",    "Reducing noise"),
    ("subtitles",  "Generating subtitles"),
    ("topic",      "Extracting topic (AI)"),
    ("logo",       "Generating brand logo"),
    ("bg_remove",  "Removing logo background (Slazzer)"),
    ("logo_clips", "Rendering intro & outro clips"),
    ("composite",  "Compositing subtitles & fades"),
    ("assemble",   "Assembling final video with bookends"),
    ("metrics",    "Quality metrics & final render"),
]

# Statuses that count as "no longer pending" for progress.
_FINISHED = {"done", "skipped", "error"}


@dataclass
class Step:
    key: str
    label: str
    status: str = "pending"   # pending | running | done | skipped | error
    detail: str = ""

    def to_dict(self) -> dict:
        return {"key": self.key, "label": self.label, "status": self.status, "detail": self.detail}


@dataclass
class Job:
    id: str
    source_path: str
    source_name: str
    status: str = "queued"    # queued | running | done | error
    steps: list[Step] = field(default_factory=lambda: [Step(k, l) for k, l in STEP_DEFS])
    output_path: str | None = None
    logo_path: str | None = None
    topic: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    error: str | None = None

    def step(self, key: str) -> Step:
        for s in self.steps:
            if s.key == key:
                return s
        raise KeyError(key)

    def set_step(self, key: str, status: str, detail: str = "") -> None:
        s = self.step(key)
        s.status = status
        if detail:
            s.detail = detail

    @property
    def progress(self) -> float:
        done = sum(1 for s in self.steps if s.status in _FINISHED)
        return round(done / len(self.steps), 3) if self.steps else 0.0

    def to_public_dict(self) -> dict:
        from pathlib import Path
        download_ready = bool(self.output_path) and Path(self.output_path).exists()
        logo_available = bool(self.logo_path) and Path(self.logo_path).exists()
        return {
            "job_id":        self.id,
            "source_name":   self.source_name,
            "status":        self.status,
            "progress":      self.progress,
            "steps":         [s.to_dict() for s in self.steps],
            "topic":         self.topic.get("topic"),
            "summary":       self.topic.get("summary"),
            "keywords":      self.topic.get("keywords", []),
            "brand_name":    self.topic.get("brand_name"),
            "metrics":       self.metrics,
            "logo_available": logo_available,
            "download_ready": download_ready,
            "error":         self.error,
        }


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, source_path: str, source_name: str) -> Job:
        job = Job(id=str(uuid.uuid4()), source_path=source_path, source_name=source_name)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)


store = JobStore()
