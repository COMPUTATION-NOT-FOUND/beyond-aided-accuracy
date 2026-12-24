"""Backlog P3-04. Registry T-019. Data loading and a two epoch training run on synthetic images."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from roshni_train.data import IMAGE_SIZE, ManifestDataset, to_tensor
from roshni_train.export import export
from roshni_train.manifest import Manifest, Row, validate
from roshni_train.train import TrainConfig, accuracy, build_model, train


def synthetic_dataset(root: Path, per_class: int = 20) -> Manifest:
    """Two classes that differ in colour, plus grey unknowns. Solid with a little noise."""
    rng = np.random.default_rng(0)
    rows: list[Row] = []
    colours = {"pkr_500": (200, 60, 60), "pkr_5000": (60, 60, 200)}

    def save(path: str, colour: tuple[int, int, int]) -> None:
        pixels = np.clip(np.array(colour) + rng.normal(0, 20, (32, 32, 3)), 0, 255).astype(np.uint8)
        full = root / path
        full.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels, "RGB").save(full)

    for label, colour in colours.items():
        for i in range(per_class):
            path = f"{label}/train_{i}.png"
            save(path, colour)
            rows.append(Row(path, label, "normal", "train", False))
        for i in range(5):
            path = f"{label}/val_{i}.png"
            save(path, colour)
            rows.append(Row(path, label, "normal", "val", False))
    for i in range(6):
        path = f"unknown/{i}.png"
        save(path, (128, 128, 128))
        rows.append(Row(path, "unknown", "normal", "unknown", False))
    manifest = Manifest(tuple(rows))
    validate(manifest, min_per_class=per_class, check_files=root)
    return manifest


def test_to_tensor_shape_and_normalisation() -> None:
    white = Image.new("RGB", (50, 30), (255, 255, 255))
    tensor = to_tensor(white)
    assert tuple(tensor.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert float(tensor[0].mean()) > 2.0


def test_dataset_labels_and_unknowns(tmp_path: Path) -> None:
    manifest = synthetic_dataset(tmp_path, per_class=20)
    train_set = ManifestDataset(manifest, "train", tmp_path, augment_rows=True)
    unknown_set = ManifestDataset(manifest, "unknown", tmp_path)
    assert len(train_set) == 40
    assert {train_set[i][1] for i in range(40)} == {0, 1}
    assert unknown_set[0][1] == -1
    assert train_set.class_to_index == {"pkr_500": 0, "pkr_5000": 1}


def test_augmentation_only_on_training_rows(tmp_path: Path) -> None:
    manifest = synthetic_dataset(tmp_path, per_class=20)
    plain = ManifestDataset(manifest, "train", tmp_path, augment_rows=False)
    augmented = ManifestDataset(manifest, "train", tmp_path, augment_rows=True, seed=1)
    assert not torch.equal(plain[0][0], augmented[0][0])
    again = ManifestDataset(manifest, "train", tmp_path, augment_rows=True, seed=1)
    assert torch.equal(augmented[0][0], again[0][0])


def test_model_head_matches_classes() -> None:
    model = build_model(7, pretrained=False)
    out = model(torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert tuple(out.shape) == (2, 7)


def test_accuracy_helper() -> None:
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
    assert accuracy(logits, np.array([0, 1, 1])) == pytest.approx(2 / 3)
    assert accuracy(np.zeros((0, 2)), np.zeros((0,), dtype=np.int64)) == 0.0


@pytest.mark.slow
def test_two_epoch_run_writes_weights_logits_and_report(tmp_path: Path) -> None:
    manifest = synthetic_dataset(tmp_path / "data", per_class=20)
    out = tmp_path / "run"
    config = TrainConfig(
        epochs=2, batch_size=8, pretrained=False, freeze_backbone_epochs=0, device="cpu"
    )
    report = train(manifest, tmp_path / "data", out, config)

    assert (out / "best.pt").exists()
    assert (out / "train_report.json").exists()
    assert report["classes"] == ["pkr_500", "pkr_5000"]
    assert report["manifest_digest"] == manifest.digest()
    assert len(report["history"]) == 2
    assert "BSD-3-Clause" in report["backbone"]

    logits = np.load(out / "logits.npz")
    assert logits["val_logits"].shape == (10, 2)
    assert logits["val_labels"].shape == (10,)
    assert logits["unknown_logits"].shape == (6, 2)


def test_export_refuses_outside_linux(tmp_path: Path) -> None:
    if sys.platform == "linux":
        pytest.skip("this test covers the Windows and macOS refusal, P3-04")
    with pytest.raises(RuntimeError, match="Linux only"):
        export(tmp_path / "best.pt", ["a", "b"], tmp_path / "model.tflite")


# Notebook practices, D-040. Registry T-019.


@pytest.mark.parametrize(
    "backbone", ["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"]
)
def test_each_backbone_gives_one_logit_per_class(backbone: str) -> None:
    model = build_model(5, pretrained=False, backbone=backbone).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 5)


def test_unknown_backbone_is_refused() -> None:
    with pytest.raises(ValueError, match="not one of"):
        build_model(2, pretrained=False, backbone="resnet50")


def test_head_and_backbone_get_their_own_rates() -> None:
    from roshni_train.train import parameter_groups

    model = build_model(3, pretrained=False)
    groups = parameter_groups(model, TrainConfig(learning_rate=1e-3, backbone_learning_rate=1e-4))
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    head = {id(p) for n, p in model.named_parameters() if n.startswith("classifier")}
    assert {id(p) for p in groups[1]["params"]} == head


def test_balanced_weights_even_out_counts() -> None:
    from roshni_train.train import balanced_weights

    weights = balanced_weights([0, 0, 0, 1])
    assert weights == [1 / 3, 1 / 3, 1 / 3, 1.0]


def test_early_stop_counts_epochs_without_gain() -> None:
    from roshni_train.train import EarlyStop

    stop = EarlyStop(patience=2)
    assert stop.improved(0.5, 1.0)
    assert stop.improved(0.5, 0.9)
    assert not stop.improved(0.5, 0.95)
    assert not stop.should_stop
    assert not stop.improved(0.4, 0.5)
    assert stop.should_stop


# Metadata for Product mode, P4-05. Registry T-019.


def test_metadata_merges_calibration_and_names(tmp_path: Path) -> None:
    from roshni_train.export import merge_metadata, read_names

    names_csv = tmp_path / "names.csv"
    names_csv.write_text(
        "id,urdu,transliteration,signed_off\ncup,کپ,cup,\nplate,,plate,\nspoon,چمچ,chamach,\n",
        encoding="utf-8",
    )
    names = read_names(names_csv, ["cup", "plate"])
    assert names == {"cup": {"urdu": "کپ", "transliteration": "cup"}}
    calibration = {
        "temperature": 1.5,
        "chosen": {"threshold": 0.7, "known_accuracy": 0.8, "unknown_rejected": 0.9},
        "high": {"threshold": 0.9},
    }
    out = merge_metadata({"classes": ["cup", "plate"]}, calibration, names)
    assert out["threshold"] == 0.7
    assert out["high_threshold"] == 0.9
    assert out["names"] == names
    assert out["names_missing"] == ["plate"]


def test_metadata_without_high_or_names() -> None:
    from roshni_train.export import merge_metadata

    calibration = {"temperature": 1.0, "chosen": None, "high": None}
    out = merge_metadata({"classes": ["a"]}, calibration, {})
    assert out["threshold"] is None
    assert out["high_threshold"] is None
    assert "names" not in out


# Loading at scale, 2026-10-03. Registry T-019.


def test_load_image_shrinks_but_keeps_the_short_side(tmp_path: Path) -> None:
    from roshni_train.data import load_image

    Image.new("RGB", (1024, 768), (10, 20, 30)).save(tmp_path / "big.jpg")
    Image.new("RGB", (300, 200), (10, 20, 30)).save(tmp_path / "small.png")
    big = load_image(tmp_path / "big.jpg")
    assert min(big.size) >= IMAGE_SIZE
    assert max(big.size) < 1024
    assert load_image(tmp_path / "small.png").size == (300, 200)


def test_load_image_turns_photos_upright(tmp_path: Path) -> None:
    from roshni_train.data import load_image

    image = Image.new("RGB", (400, 300))
    exif = image.getexif()
    exif[0x0112] = 6
    image.save(tmp_path / "turned.jpg", exif=exif)
    assert load_image(tmp_path / "turned.jpg").size == (300, 400)


def test_shrunk_tensor_matches_the_full_size_path(tmp_path: Path) -> None:
    from roshni_train.data import load_image

    x = np.linspace(0, 255, 896, dtype=np.float32)
    pixels = np.stack([np.tile(x, (672, 1))] * 3, axis=2).astype(np.uint8)
    Image.fromarray(pixels).save(tmp_path / "ramp.png")
    full = to_tensor(Image.open(tmp_path / "ramp.png"))
    shrunk = to_tensor(load_image(tmp_path / "ramp.png"))
    assert float((full - shrunk).abs().mean()) < 0.02


def test_augmentation_changes_with_the_epoch(tmp_path: Path) -> None:
    manifest = synthetic_dataset(tmp_path, per_class=20)
    dataset = ManifestDataset(manifest, "train", tmp_path, augment_rows=True, seed=1)
    first = dataset[0][0]
    again = dataset[0][0]
    dataset.epoch = 1
    later = dataset[0][0]
    assert torch.equal(first, again)
    assert not torch.equal(first, later)


@pytest.mark.slow
def test_workers_load_the_same_batches(tmp_path: Path) -> None:
    from roshni_train.data import loader

    manifest = synthetic_dataset(tmp_path, per_class=20)
    dataset = ManifestDataset(manifest, "val", tmp_path)
    plain = [b[0] for b in loader(dataset, 4, shuffle=False)]
    parallel = [b[0] for b in loader(dataset, 4, shuffle=False, workers=2)]
    assert all(torch.equal(a, b) for a, b in zip(plain, parallel, strict=True))
