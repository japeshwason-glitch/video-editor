"""Tests for template.providers.logo_cutout.ensure_transparent_logo.

Mirrors the mocking conventions used elsewhere in this repo for optional,
lazily-imported dependencies (see providers/topic.py + test_topic.py): the
`rembg` dependency is faked via `sys.modules` injection so these tests don't
require the real (heavy) package to be installed.
"""
import sys
import types
from pathlib import Path

from PIL import Image


def _save_rgba(path: Path, alpha_values) -> None:
    """Save a small RGBA PNG whose alpha channel is `alpha_values` (a 2x2 grid)."""
    img = Image.new("RGBA", (2, 2), (255, 0, 0, 255))
    for i, a in enumerate(alpha_values):
        img.putpixel((i % 2, i // 2), (255, 0, 0, a))
    img.save(path)


def test_ensure_transparent_logo_passthrough_when_already_transparent(tmp_path):
    from template.providers.logo_cutout import ensure_transparent_logo

    src = tmp_path / "logo.png"
    dst = tmp_path / "logo_prepped.png"
    _save_rgba(src, [0, 255, 0, 255])  # real variance: half transparent, half opaque

    ok, reason = ensure_transparent_logo(src, dst)

    assert ok is True
    assert reason == "already transparent"
    assert dst.read_bytes() == src.read_bytes()


def test_ensure_transparent_logo_runs_rembg_when_flattened(tmp_path, monkeypatch):
    from template.providers.logo_cutout import ensure_transparent_logo

    src = tmp_path / "logo.png"
    dst = tmp_path / "logo_prepped.png"
    # Flattened: fully opaque, uniform alpha (the common real-world case).
    Image.new("RGB", (10, 10), (200, 100, 50)).save(src)

    def fake_remove(img):
        out = Image.new("RGBA", img.size, (200, 100, 50, 0))
        # Give the cutout a real, non-uniform alpha channel (a solid "subject"
        # in the middle of a transparent frame), like a real rembg cutout would.
        for x in range(3, 7):
            for y in range(3, 7):
                out.putpixel((x, y), (200, 100, 50, 255))
        return out

    fake_rembg = types.ModuleType("rembg")
    fake_rembg.remove = fake_remove
    monkeypatch.setitem(sys.modules, "rembg", fake_rembg)

    ok, reason = ensure_transparent_logo(src, dst)

    assert ok is True
    assert reason == "cutout via rembg"
    assert dst.exists()
    lo, hi = Image.open(dst).convert("RGBA").getchannel("A").getextrema()
    assert hi - lo > 5  # real transparency now, unlike the flattened source


def test_ensure_transparent_logo_falls_back_on_rembg_exception(tmp_path, monkeypatch):
    from template.providers.logo_cutout import ensure_transparent_logo

    src = tmp_path / "logo.png"
    dst = tmp_path / "logo_prepped.png"
    Image.new("RGB", (10, 10), (10, 20, 30)).save(src)

    def fake_remove(img):
        raise RuntimeError("model download failed")

    fake_rembg = types.ModuleType("rembg")
    fake_rembg.remove = fake_remove
    monkeypatch.setitem(sys.modules, "rembg", fake_rembg)

    ok, reason = ensure_transparent_logo(src, dst)

    assert ok is False
    assert "model download failed" in reason
    assert dst.read_bytes() == src.read_bytes()  # fell back to a plain copy


def test_ensure_transparent_logo_falls_back_on_corrupt_image(tmp_path):
    from template.providers.logo_cutout import ensure_transparent_logo

    src = tmp_path / "logo.png"
    dst = tmp_path / "logo_prepped.png"
    src.write_bytes(b"not a real png")

    ok, reason = ensure_transparent_logo(src, dst)

    assert ok is False
    assert reason
    assert dst.read_bytes() == src.read_bytes()
