"""Transfer learning on a small backbone. Backlog P3-04, D-040.

A torchvision backbone pretrained on ImageNet with a new classifier head for the
manifest's classes. The backbone weights carry torchvision's licence, BSD-3-Clause,
recorded in docs/LICENSES.md. Practices from the sample notebook, D-040. Label
smoothing, separate learning rates for backbone and head, a OneCycle schedule, early
stopping, and an optional sampler that evens out class counts.

Every run writes a JSON report with the manifest digest, the class list, the config,
per epoch numbers, the confusion matrix, accuracy per source and, for notes, accuracy
on the value alone. It also saves the logits for the validation and unknown splits so
that calibration can run on them.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler

from roshni_train import metrics
from roshni_train.data import ManifestDataset, loader
from roshni_train.manifest import Manifest

BACKBONES = ("mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 1e-3
    backbone_learning_rate: float = 3e-4
    label_smoothing: float = 0.1
    patience: int = 5
    balanced: bool = False
    backbone: str = "mobilenet_v3_small"
    seed: int = 0
    freeze_backbone_epochs: int = 3
    pretrained: bool = True
    workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(
    num_classes: int, pretrained: bool = True, backbone: str = "mobilenet_v3_small"
) -> nn.Module:
    """A torchvision backbone with a fresh head. Pretrained weights download once."""
    from torchvision import models

    if backbone not in BACKBONES:
        raise ValueError(f"backbone {backbone} is not one of {', '.join(BACKBONES)}")
    weights = {
        "mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "mobilenet_v3_large": models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
        "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    }[backbone]
    model: nn.Module = getattr(models, backbone)(weights=weights if pretrained else None)
    classifier = model.classifier
    assert isinstance(classifier, nn.Sequential)
    last = classifier[-1]
    assert isinstance(last, nn.Linear)
    classifier[-1] = nn.Linear(last.in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, parameter in model.named_parameters():
        if not name.startswith("classifier"):
            parameter.requires_grad = trainable


def parameter_groups(model: nn.Module, config: TrainConfig) -> list[dict[str, Any]]:
    """Head and backbone get their own learning rates, the notebook's two rate setup."""
    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    return [
        {"params": body, "lr": config.backbone_learning_rate},
        {"params": head, "lr": config.learning_rate},
    ]


def balanced_weights(labels: list[int]) -> list[float]:
    """One over the class count for each row, so every class is drawn equally often."""
    counts = np.bincount(np.array(labels, dtype=np.int64))
    return [1.0 / float(counts[label]) for label in labels]


@torch.no_grad()
def collect_logits(
    model: nn.Module, dataset: ManifestDataset, batch_size: int, device: str, workers: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Logits and labels for a whole split, in manifest order."""
    model.eval()
    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for images, batch_labels in loader(dataset, batch_size, shuffle=False, workers=workers):
        logits.append(model(images.to(device)).cpu().numpy())
        labels.append(batch_labels.numpy())
    if not logits:
        return np.zeros((0, 0)), np.zeros((0,), dtype=np.int64)
    return np.concatenate(logits), np.concatenate(labels)


def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    return float((logits.argmax(axis=1) == labels).mean())


class EarlyStop:
    """Better means higher accuracy, or equal accuracy with lower loss. Stops after patience."""

    def __init__(self, patience: int) -> None:
        self.patience = patience
        self.best_accuracy = -1.0
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def improved(self, accuracy_now: float, loss_now: float) -> bool:
        better = accuracy_now > self.best_accuracy or (
            accuracy_now == self.best_accuracy and loss_now < self.best_loss
        )
        if better:
            self.best_accuracy, self.best_loss, self.bad_epochs = accuracy_now, loss_now, 0
        else:
            self.bad_epochs += 1
        return better

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


DEFAULT_CONFIG = TrainConfig()


def train(
    manifest: Manifest, root: Path, out_dir: Path, config: TrainConfig = DEFAULT_CONFIG
) -> dict[str, Any]:
    """Train, evaluate each epoch, keep the best weights, write a report. Returns the report."""
    torch.manual_seed(config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = manifest.classes
    model = build_model(len(classes), config.pretrained, config.backbone).to(config.device)
    train_set = ManifestDataset(manifest, "train", root, augment_rows=True, seed=config.seed)
    val_set = ManifestDataset(manifest, "val", root)
    test_set = ManifestDataset(manifest, "test", root)
    unknown_set = ManifestDataset(manifest, "unknown", root)
    sampler = None
    if config.balanced:
        labels = [train_set.class_to_index[r.label] for r in train_set.rows]
        generator = torch.Generator().manual_seed(config.seed)
        sampler = WeightedRandomSampler(
            balanced_weights(labels), len(labels), replacement=True, generator=generator
        )
    batches = loader(
        train_set,
        config.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        workers=config.workers,
    )

    def logits_of(dataset: ManifestDataset) -> tuple[np.ndarray, np.ndarray]:
        return collect_logits(model, dataset, config.batch_size, config.device, config.workers)

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimiser = torch.optim.AdamW(parameter_groups(model, config), weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        max_lr=[config.backbone_learning_rate, config.learning_rate],
        total_steps=max(1, config.epochs * len(batches)),
        pct_start=0.15,
    )

    history: list[dict[str, float]] = []
    stop = EarlyStop(config.patience)
    started = time.time()
    for epoch in range(config.epochs):
        set_backbone_trainable(model, epoch >= config.freeze_backbone_epochs)
        train_set.epoch = epoch
        model.train()
        total_loss = 0.0
        seen = 0
        for images, labels_batch in batches:
            optimiser.zero_grad()
            loss = criterion(model(images.to(config.device)), labels_batch.to(config.device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            total_loss += loss.item() * len(labels_batch)
            seen += len(labels_batch)
        val_logits, val_labels = logits_of(val_set)
        val_accuracy = accuracy(val_logits, val_labels)
        val_loss = metrics.cross_entropy(val_logits, val_labels)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(seen, 1),
                "val_accuracy": val_accuracy,
                "val_loss": val_loss,
            }
        )
        print(
            f"epoch {epoch} loss {total_loss / max(seen, 1):.4f} val accuracy {val_accuracy:.4f}",
            flush=True,
        )
        if stop.improved(val_accuracy, val_loss):
            torch.save(model.state_dict(), out_dir / "best.pt")
        elif stop.should_stop:
            break

    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=config.device))
    val_logits, val_labels = logits_of(val_set)
    test_logits, test_labels = logits_of(test_set)
    unknown_logits, _ = logits_of(unknown_set)
    np.savez(
        out_dir / "logits.npz",
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        unknown_logits=unknown_logits,
    )

    predicted = val_logits.argmax(axis=1) if len(val_labels) else val_labels
    test_predicted = test_logits.argmax(axis=1) if len(test_labels) else test_labels
    weights_digest = hashlib.sha256((out_dir / "best.pt").read_bytes()).hexdigest()[:16]
    report: dict[str, Any] = {
        "manifest_digest": manifest.digest(),
        "classes": list(classes),
        "config": asdict(config),
        "history": history,
        "epochs_run": len(history),
        "best_val_accuracy": stop.best_accuracy,
        "val_accuracy_by_source": metrics.accuracy_by(
            [r.source for r in val_set.rows], predicted, val_labels
        ),
        "val_denomination_accuracy": metrics.denomination_accuracy(classes, predicted, val_labels),
        "val_confusion_matrix": metrics.confusion_matrix(predicted, val_labels, len(classes)),
        "test_count": len(test_labels),
        "test_accuracy": accuracy(test_logits, test_labels) if len(test_labels) else None,
        "test_accuracy_by_source": metrics.accuracy_by(
            [r.source for r in test_set.rows], test_predicted, test_labels
        ),
        "test_denomination_accuracy": metrics.denomination_accuracy(
            classes, test_predicted, test_labels
        ),
        "test_confusion_matrix": metrics.confusion_matrix(
            test_predicted, test_labels, len(classes)
        ),
        "weights_digest": weights_digest,
        "seconds": round(time.time() - started, 1),
        "backbone": f"torchvision {config.backbone} ImageNet weights, BSD-3-Clause",
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
