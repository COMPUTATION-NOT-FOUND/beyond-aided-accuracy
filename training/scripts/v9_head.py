"""Widens home26's class head from 98 to 108 classes without losing what it knows, D-098.

Ultralytics resets a class head whose size does not match the data, and a reset head is
where forgetting starts. This copies home26 and grows only the six final class convs,
keeping rows 0 to 97 (one-to-many and one-to-one). Rows 98 to 107
start with zero weights and a low bias.

    uv run python scripts/v9_head.py [--weights runs/home26/weights/last.pt]
        [--table tables/v9_detect.csv] [--out runs/v9_start.pt]
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from ultralytics.models import YOLO
from ultralytics.nn.tasks import DetectionModel

from roshni_train import detect


def widen(old: DetectionModel, names: list[str]) -> tuple[DetectionModel, dict[str, int]]:
    """Copy of old with only the six final class convs grown to len(names) rows.

    The hidden class branch keeps home26's width (80). Ultralytics load() rebuilds the
    branch at the source width, so training keeps every hidden layer too.
    """
    nc = len(names)
    new = copy.deepcopy(old)
    head = new.model[-1]
    counts = {"convs": 0}
    for attr in ("cv3", "one2one_cv3"):
        branch = getattr(head, attr, None)
        if branch is None:
            continue
        for seq in branch:
            last = seq[-1]
            if last.out_channels > nc:
                raise ValueError(f"{attr}: {last.out_channels} rows do not fit {nc}")
            grown = torch.nn.Conv2d(last.in_channels, nc, 1).to(
                last.weight.device, last.weight.dtype
            )
            # new classes start as unlikely as the rarest old one
            with torch.no_grad():
                grown.bias.fill_(float(last.bias.min()))
                grown.weight.zero_()
                grown.weight[: last.out_channels] = last.weight
                grown.bias[: last.out_channels] = last.bias
            seq[-1] = grown
            counts["convs"] += 1
    head.nc = nc
    head.no = nc + head.reg_max * 4
    new.yaml["nc"] = nc
    new.nc = nc
    new.names = dict(enumerate(names))
    return new, counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/home26/weights/last.pt")
    p.add_argument("--table", default="tables/v9_detect.csv")
    p.add_argument("--out", default="runs/v9_start.pt")
    args = p.parse_args()
    names = [c.label for c in detect.read_classes(Path(args.table))]
    yolo = YOLO(args.weights)
    old = yolo.model
    assert isinstance(old, DetectionModel)
    old_names = list(old.names.values())
    if names[: len(old_names)] != old_names:
        raise ValueError("the table's first classes are not the old model's classes in order")
    new, counts = widen(old.float(), names)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    ckpt.update(
        {"model": new.half(), "ema": None, "optimizer": None, "epoch": -1, "best_fitness": None}
    )
    ckpt.pop("train_results", None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"{args.out}: {len(names)} classes, {counts}")


if __name__ == "__main__":
    main()
