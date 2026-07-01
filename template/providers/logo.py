"""Logo generation providers.

A small interface so the rest of the pipeline doesn't care which service makes the
logo. Adapters:
  - PollinationsLogoProvider: image.pollinations.ai, free and keyless — default.
  - OpenAILogoProvider:       gpt-image-1, requires OPENAI_API_KEY + Pro billing.
  - DeepAILogoProvider:       DeepAI text2img API, requires DEEPAI_API_KEY + Pro plan.
  - NullLogoProvider:         no-op, used when no provider/key is configured.

generate() never raises — it returns True on success, False otherwise, and the
pipeline simply omits the logo overlay when False.
"""
import base64
import logging
import urllib.parse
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


class DeepAILogoProvider(LogoProvider):
    name = "deepai"

    def __init__(self, cfg):
        self.cfg = cfg

    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        try:
            resp = httpx.post(
                "https://api.deepai.org/api/text2img",
                headers={"api-key": self.cfg.deepai_api_key},
                data={"text": prompt or f"A clean minimalist logo for {brand_name}."},
                timeout=60.0,
            )
            if resp.status_code != 200:
                log.warning("DeepAI returned HTTP %d: %s", resp.status_code, resp.text[:200])
                return False
            output_url = resp.json().get("output_url")
            if not output_url:
                log.warning("DeepAI response missing output_url: %s", resp.text[:200])
                return False
            image_resp = httpx.get(output_url, timeout=60.0)
            if image_resp.status_code != 200:
                log.warning("DeepAI image download failed: HTTP %d", image_resp.status_code)
                return False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(image_resp.content)
            log.info("Logo generated (DeepAI) → %s", out_path)
            return True
        except Exception as e:
            log.warning("DeepAI logo generation failed: %s", e)
            return False


class PollinationsLogoProvider(LogoProvider):
    name = "pollinations"

    def generate(self, prompt: str, brand_name: str, out_path: Path) -> bool:
        try:
            text = prompt or f"A clean minimalist logo for {brand_name}."
            url = (
                "https://image.pollinations.ai/prompt/"
                f"{urllib.parse.quote(text)}?width=1024&height=1024&nologo=true"
            )
            resp = httpx.get(url, timeout=60.0, follow_redirects=True)
            if resp.status_code != 200:
                log.warning("Pollinations returned HTTP %d", resp.status_code)
                return False
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(resp.content)
            log.info("Logo generated (Pollinations) → %s", out_path)
            return True
        except Exception as e:
            log.warning("Pollinations logo generation failed: %s", e)
            return False


def get_logo_provider(cfg) -> LogoProvider:
    provider = (cfg.logo_provider or "pollinations").lower()
    if provider == "none":
        return NullLogoProvider()
    if provider == "openai":
        if cfg.openai_api_key:
            return OpenAILogoProvider(cfg)
        log.info("No OPENAI_API_KEY set — logo generation disabled.")
        return NullLogoProvider()
    if provider == "deepai":
        if cfg.deepai_api_key:
            return DeepAILogoProvider(cfg)
        log.info("No DEEPAI_API_KEY set — logo generation disabled.")
        return NullLogoProvider()
    # Default: Pollinations — free, keyless, no billing to manage.
    return PollinationsLogoProvider()
