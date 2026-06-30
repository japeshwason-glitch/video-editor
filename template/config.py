"""Environment-driven configuration for the template pipeline.

All secrets and tunables come from the environment (optionally a gitignored .env).
Nothing here is required for the app to import — missing keys degrade gracefully
(see providers/topic.py and providers/logo.py).
"""
import os
from dataclasses import dataclass
from pathlib import Path

# Load .env if python-dotenv is available; harmless if it isn't.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


@dataclass(frozen=True)
class TemplateConfig:
    openai_api_key: str | None
    openai_text_model: str
    logo_provider: str           # "openai" | "looka" | "none"
    looka_api_key: str | None
    slazzer_api_key: str | None  # Slazzer background-removal API key
    target_res: str              # e.g. "1920x1080"
    fade_seconds: float
    logo_position: str           # top-right | top-left | bottom-right | bottom-left
    logo_clip_duration: float    # seconds each bookend clip runs (default 4.0)
    logo_clip_bg: str            # FFmpeg color name for clip background (default "black")

    @property
    def target_wh(self) -> tuple[int, int]:
        try:
            w, h = self.target_res.lower().split("x")
            return int(w), int(h)
        except Exception:
            return 1920, 1080


def load_config() -> TemplateConfig:
    return TemplateConfig(
        openai_api_key=(os.getenv("OPENAI_API_KEY") or "").strip() or None,
        openai_text_model=os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini"),
        logo_provider=os.getenv("LOGO_PROVIDER", "openai").strip().lower(),
        looka_api_key=(os.getenv("LOOKA_API_KEY") or "").strip() or None,
        slazzer_api_key=(os.getenv("SLAZZER_API_KEY") or "").strip() or None,
        target_res=os.getenv("TEMPLATE_TARGET_RES", "1920x1080"),
        fade_seconds=float(os.getenv("TEMPLATE_FADE_SECONDS", "1.0")),
        logo_position=os.getenv("TEMPLATE_LOGO_POSITION", "top-right").strip().lower(),
        logo_clip_duration=float(os.getenv("TEMPLATE_LOGO_CLIP_DURATION", "4.0")),
        logo_clip_bg=os.getenv("TEMPLATE_LOGO_CLIP_BG", "black").strip().lower(),
    )
