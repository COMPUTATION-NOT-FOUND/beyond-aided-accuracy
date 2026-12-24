"""Backlog P3-04. Registry T-016. Augmentations on a synthetic image."""

import numpy as np
from PIL import Image

from roshni_train.augment import (
    AugmentConfig,
    augment,
    blur,
    brightness,
    glare,
    partial_crop,
    rotate,
)


def checker(size: int = 64) -> Image.Image:
    a = np.indices((size, size)).sum(axis=0) // 8 % 2 * 200 + 20
    return Image.fromarray(np.stack([a, a, a], axis=-1).astype(np.uint8), "RGB")


def mean(image: Image.Image) -> float:
    return float(np.asarray(image.convert("L"), dtype=np.float64).mean())


def sharpness(image: Image.Image) -> float:
    g = np.asarray(image.convert("L"), dtype=np.float64)
    return float(np.abs(np.diff(g, axis=1)).mean())


def test_same_seed_same_output() -> None:
    a = augment(checker(), seed=42)
    b = augment(checker(), seed=42)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_different_seeds_differ() -> None:
    a = augment(checker(), seed=1)
    b = augment(checker(), seed=2)
    assert not np.array_equal(np.asarray(a), np.asarray(b))


def test_size_is_preserved() -> None:
    assert augment(checker(), seed=3).size == (64, 64)


def test_blur_reduces_sharpness() -> None:
    assert sharpness(blur(checker(), 2.0)) < sharpness(checker())


def test_zero_blur_is_identity() -> None:
    assert np.array_equal(np.asarray(blur(checker(), 0.0)), np.asarray(checker()))


def test_brightness_moves_mean() -> None:
    base = mean(checker())
    assert mean(brightness(checker(), 0.5)) < base
    assert mean(brightness(checker(), 1.3)) > base


def test_glare_adds_white() -> None:
    lit = glare(checker(), (0.5, 0.5), 0.3)
    assert mean(lit) > mean(checker())
    centre = np.asarray(lit.convert("L"))[32, 32]
    assert centre > 200


def test_partial_crop_keeps_size_and_zooms() -> None:
    cropped = partial_crop(checker(), 0.5, (0.0, 0.0))
    assert cropped.size == (64, 64)
    assert sharpness(cropped) < sharpness(checker())


def test_rotate_fills_corners_black() -> None:
    rotated = rotate(checker(), 30.0)
    assert np.asarray(rotated.convert("L"))[0, 0] == 0


def test_config_can_disable_everything_random() -> None:
    config = AugmentConfig(
        max_rotation_degrees=0.0,
        max_blur_radius=0.0,
        brightness_range=(1.0, 1.0),
        glare_probability=0.0,
        crop_probability=0.0,
    )
    out = augment(checker(), seed=5, config=config)
    assert np.array_equal(np.asarray(out), np.asarray(checker()))
