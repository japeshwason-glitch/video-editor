"""Logo generation providers.

A small interface so the rest of the pipeline doesn't care which service makes the
logo. Adapters:
  - OpenAILogoProvider: gpt-image-1, works today (reuses OPENAI_API_KEY).
  - LookaLogoProvider:   STUB. Looka has no public logo-generation API at time of
                         writing; implement here once API access is available.
  - NullLogoProvider:    no-op, used when no provider/key is configured.

generate() never raises — it returns True on success, False otherwise, and the
pipeline simply omits the logo overlay when False.
"""
import base64
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

log = logging.getLogger(__name__)


class LogoProvider(ABC):
    name = "base"

    @abstractmethod
    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        ...


class NullLogoProvider(LogoProvider):
    name = "none"

    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        log.info("Logo provider 'none' — skipping logo generation.")
        return False


class OpenAILogoProvider(LogoProvider):
    name = "openai"

    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        try:
            from openai import OpenAI  # lazy import; optional dependency

            client = OpenAI(api_key=self.cfg.openai_api_key)
            resp = client.images.generate(
                model="gpt-image-1",
                prompt=prompt or f"A clean minimalist logo for {brand_name}.",
                size="1024x1024",
                n=1,
            )
            b64 = resp.data[0].b64_json
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(base64.b64decode(b64))
            log.info("Logo generated (OpenAI) → %s", out_path)
            return True
        except Exception as e:
            log.warning("OpenAI logo generation failed: %s", e)
            return False


class LookaLogoProvider(LogoProvider):
    name = "looka"

    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        # Looka does not expose a public logo-generation REST API yet. When that
        # changes, implement the call here using self.cfg.looka_api_key and write
        # the returned image bytes to out_path.
        log.warning("Looka provider is not implemented (no public API) — skipping logo.")
        return False


def remove_background_slazzer(src: Path, api_key: str, dst: Path) -> bool:
    """Send a logo PNG to Slazzer's background-removal API.

    Writes the resulting transparent PNG to `dst` and returns True on success.
    Returns False on any HTTP error, network failure, or unexpected exception —
    never raises, so the pipeline can degrade gracefully.
    """
    try:
        with src.open("rb") as fh:
            resp = httpx.post(
                "https://api.slazzer.com/v2.0/remove_image_background",
                headers={"api_key": api_key},
                files={"source_image_file": (src.name, fh, "image/png")},
                timeout=60.0,
            )
        if resp.status_code != 200:
            log.warning("Slazzer returned HTTP %d: %s", resp.status_code, resp.text[:200])
            return False
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(resp.content)
        log.info("Slazzer bg removed: %s → %s (%d bytes)", src.name, dst.name, len(resp.content))
        return True
    except Exception as exc:
        log.warning("Slazzer bg removal failed: %s", exc)
        return False


def get_logo_provider(cfg) -> LogoProvider:
    provider = (cfg.logo_provider or "openai").lower()
    if provider == "none":
        return NullLogoProvider()
    if provider == "looka":
        return LookaLogoProvider(cfg)
    # Default: OpenAI, but only if a key exists; otherwise no-op.
    if cfg.openai_api_key:
        return OpenAILogoProvider(cfg)
    log.info("No OPENAI_API_KEY set — logo generation disabled.")
    return NullLogoProvider()
