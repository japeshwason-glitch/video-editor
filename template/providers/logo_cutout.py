"""Logo cutout: ensure an uploaded logo has real alpha transparency.

Many uploaded logo PNGs are already flattened — the image visually looks like it
has a transparent checkerboard background, but that checkerboard pattern is
baked into the RGB pixels themselves and the alpha channel is uniformly opaque
(255 everywhere). Compositing that straight onto a video (see
`steps.render_logo_reveal_clip`) draws the whole rectangular image — checkerboard
included — as an ugly opaque box instead of a transparent cutout.

Primary path: detect real transparency by alpha-channel variance. If the alpha
channel is (near-)constant, lazy-import `rembg` and run background removal to
produce a proper cutout, then feather its edges with a slight blur applied to
just the alpha channel so the cutout doesn't look jagged/stickered.

Degrades gracefully on any failure (missing dependency, model download failure,
corrupt image, etc.) by copying the source unchanged — matching the pattern in
`providers/topic.py`: never raises, logs at info/warning, always returns a plain
(bool, str) tuple.
"""
import logging
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

# Alpha channel is treated as "no real transparency" when its min/max spread is
# below this — flattened images have alpha uniformly ~255 (spread of 0), while
# real cutouts have a wide spread (fully transparent to fully opaque regions).
_ALPHA_SPREAD_TOLERANCE = 5

# Radius (px) of the blur applied to just the alpha channel of a fresh rembg
# cutout, to feather hard cutout edges — kept small per the "~1-2px" spec.
_FEATHER_RADIUS = 1.5


def _has_real_alpha(rgba) -> bool:
    lo, hi = rgba.getchannel("A").getextrema()
    return (hi - lo) > _ALPHA_SPREAD_TOLERANCE


def ensure_transparent_logo(src: Path, dst: Path) -> tuple[bool, str]:
    """Make sure `dst` is a logo PNG with real alpha transparency.

    Returns (True, reason) when `dst` was written successfully (either a direct
    copy of an already-transparent `src`, or a fresh rembg cutout). Returns
    (False, reason) when anything went wrong, in which case `dst` is still a
    plain copy of `src` so callers can fall back to using it unchanged. Never
    raises.
    """
    try:
        from PIL import Image

        with Image.open(src) as im:
            rgba = im.convert("RGBA")

            if _has_real_alpha(rgba):
                shutil.copy2(str(src), str(dst))
                log.info("Logo %s already has real transparency, using as-is", src.name)
                return True, "already transparent"

            log.info(
                "Logo %s has flat/opaque alpha, running background removal", src.name
            )

            from rembg import remove  # lazy import; optional dependency
            from PIL import ImageFilter

            cutout = remove(rgba)
            if cutout.mode != "RGBA":
                cutout = cutout.convert("RGBA")

            r, g, b, a = cutout.split()
            a = a.filter(ImageFilter.GaussianBlur(radius=_FEATHER_RADIUS))
            feathered = Image.merge("RGBA", (r, g, b, a))

            dst.parent.mkdir(parents=True, exist_ok=True)
            feathered.save(dst)
            return True, "cutout via rembg"

    except Exception as e:
        log.warning("Logo background removal failed for %s, using original: %s", src, e)
        try:
            shutil.copy2(str(src), str(dst))
        except Exception as copy_err:
            log.warning("Fallback copy of %s also failed: %s", src, copy_err)
            return False, f"background removal failed ({e}); fallback copy also failed ({copy_err})"
        return False, str(e)
