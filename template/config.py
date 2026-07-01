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
    logo_provider: str           # "pollinations" | "openai" | "deepai" | "none"
    deepai_api_key: str | None
    target_res: str              # e.g. "1920x1080"
    fade_seconds: float
    logo_position: str           # top-right | top-left | bottom-right | bottom-left — corner the reveal shrinks into
    logo_reveal_duration: float  # total on-screen seconds for the reveal, pop-in through fade-out (default 4.0)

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
        logo_provider=os.getenv("LOGO_PROVIDER", "pollinations").strip().lower(),
        deepai_api_key=(os.getenv("DEEPAI_API_KEY") or "").strip() or None,
        target_res=os.getenv("TEMPLATE_TARGET_RES", "1920x1080"),
        fade_seconds=float(os.getenv("TEMPLATE_FADE_SECONDS", "1.0")),
        logo_position=os.getenv("TEMPLATE_LOGO_POSITION", "top-right").strip().lower(),
        logo_reveal_duration=float(os.getenv("TEMPLATE_LOGO_REVEAL_DURATION", "4.0")),
    )
