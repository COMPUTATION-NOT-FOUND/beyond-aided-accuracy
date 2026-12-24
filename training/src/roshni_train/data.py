"""Manifest backed image dataset for PyTorch. Backlog P3-04.

Loads images by manifest row, applies the seeded augmentation chain to training rows
only, and returns tensors in the shape the backbone expects. Validation, test and
unknown rows are never augmented. Labels are indices into the manifest's sorted class
list, so the class order is the manifest's and nothing else.

Images are turned upright from their EXIF tag and shrunk on load by whole number box
averaging, keeping the short side at IMAGE_SIZE or more. Phone photos and 1024 pixel
Dollar Street photos then cost little to augment, and the final BOX resize matches the
phone's ModelInput. The augmentation seed includes the epoch, so each pass sees new
variations, and stays reproducible from the run seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler

from roshni_train.augment import DEFAULT_CONFIG, AugmentConfig, augment
from roshni_train.manifest import Manifest, Row

IMAGE_SIZE = 224
# ImageNet statistics, which the torchvision backbones were trained with.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_tensor(image: Image.Image) -> torch.Tensor:
    """Resize to the model input, scale to 0 to 1, normalise, channels first.

    BOX resampling, which averages the source pixels under each output pixel. The phone
    does the same in core ModelInput, so training and inference see the same image.
    """
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BOX)
    array = (np.asarray(resized, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def load_image(path: Path, size: int = IMAGE_SIZE) -> Image.Image:
    """Upright RGB, shrunk by a whole number factor with the short side kept at `size` or more."""
    with Image.open(path) as opened:
        w, h = opened.size
        factor = max(1, min(w, h) // size)
        if factor > 1:
            opened.draft("RGB", (w // factor, h // factor))
        image = ImageOps.exif_transpose(opened).convert("RGB")
    remaining = max(1, min(image.size) // size)
    return image.reduce(remaining) if remaining > 1 else image


class ManifestDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        manifest: Manifest,
        split: str,
        root: Path,
        augment_rows: bool = False,
        seed: int = 0,
        config: AugmentConfig = DEFAULT_CONFIG,
    ) -> None:
        self.rows: tuple[Row, ...] = manifest.split(split)
        self.root = root
        self.augment_rows = augment_rows
        self.seed = seed
        self.config = config
        self.class_to_index = {label: i for i, label in enumerate(manifest.classes)}
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = load_image(self.root / row.path)
        if self.augment_rows:
            seed = ((self.seed * 1_000_003) + self.epoch) * 10_000_019 + index
            image = augment(image, seed=seed, config=self.config)
        # Unknown rows have no class. They carry -1 and are only ever scored, never trained on.
        label = self.class_to_index.get(row.label, -1)
        return to_tensor(image), label


def loader(
    dataset: ManifestDataset,
    batch_size: int,
    shuffle: bool,
    sampler: Sampler[int] | None = None,
    workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, int]]:
    """A DataLoader. Workers are recreated every pass, so they see the dataset's epoch."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=workers,
        persistent_workers=False,
    )
