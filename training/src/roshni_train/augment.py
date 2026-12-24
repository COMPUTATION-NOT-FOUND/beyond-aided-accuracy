"""Augmentations that imitate how a blind user's photos go wrong. Backlog P3-04.

Rotation because the note is rarely square to the lens. Blur because the hand moves.
Brightness because shops are dim. Glare because packaging is glossy. Partial crop
because the item is rarely centred. Each takes a seed so a run is repeatable.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class AugmentConfig:
    max_rotation_degrees: float = 25.0
    max_blur_radius: float = 2.5
    brightness_range: tuple[float, float] = (0.35, 1.3)
    glare_probability: float = 0.3
    max_glare_fraction: float = 0.25
    crop_probability: float = 0.4
    min_crop_fraction: float = 0.55


def rotate(image: Image.Image, degrees: float) -> Image.Image:
    return image.rotate(
        degrees, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0)
    )


def blur(image: Image.Image, radius: float) -> Image.Image:
    if radius <= 0:
        return image
    return image.filter(ImageFilter.GaussianBlur(radius))


def brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def glare(image: Image.Image, centre: tuple[float, float], fraction: float) -> Image.Image:
    """A soft white ellipse covering `fraction` of the shorter side, blended over the image."""
    out = image.convert("RGB")
    overlay = Image.new("L", out.size, 0)
    radius = int(min(out.size) * fraction)
    cx, cy = int(centre[0] * out.width), int(centre[1] * out.height)
    ImageDraw.Draw(overlay).ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=255)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius / 2))
    white = Image.new("RGB", out.size, (255, 255, 255))
    return Image.composite(white, out, overlay)


def partial_crop(image: Image.Image, fraction: float, anchor: tuple[float, float]) -> Image.Image:
    """Keep a window of `fraction` of each side, placed by `anchor` in 0 to 1, resized back."""
    w, h = image.size
    cw, ch = max(1, int(w * fraction)), max(1, int(h * fraction))
    left = int((w - cw) * anchor[0])
    top = int((h - ch) * anchor[1])
    return image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)


DEFAULT_CONFIG = AugmentConfig()


def augment(image: Image.Image, seed: int, config: AugmentConfig = DEFAULT_CONFIG) -> Image.Image:
    """One random augmentation chain, fully determined by the seed."""
    rng = random.Random(seed)
    out = image.convert("RGB")
    out = rotate(out, rng.uniform(-config.max_rotation_degrees, config.max_rotation_degrees))
    if rng.random() < config.crop_probability:
        out = partial_crop(
            out, rng.uniform(config.min_crop_fraction, 1.0), (rng.random(), rng.random())
        )
    out = brightness(out, rng.uniform(*config.brightness_range))
    if rng.random() < config.glare_probability:
        out = glare(out, (rng.random(), rng.random()), rng.uniform(0.05, config.max_glare_fraction))
    out = blur(out, rng.uniform(0.0, config.max_blur_radius))
    return out
