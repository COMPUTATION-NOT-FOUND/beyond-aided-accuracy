"""Open Images boxes for the everyday model. D-050.

Open Images V7 has 600 boxed classes. Its validation and test splits come with public box
lists and image lists, and the images download without an account. Annotations are CC BY
4.0 by Google, images are listed as CC BY 2.0, and each image's author and licence are
kept in a credits file because Google asks users to check each one.

A table, training/tables/openimages_labels.csv, says what each Open Images class becomes.

    one of our labels   the class trains as that label
    person              the person class, D-038 and P9-01
    unknown             kinds of thing held back as unknowns, so refusal is measured on more
    skip                broad parents that may hold our own objects, never used

A class not in the table feeds the other class, a few boxes from each of hundreds of
unrelated kinds, so the model learns what an unfamiliar object looks like. That is called
outlier exposure.

Only boxes of real objects are kept, not drawings or groups, at least MIN_SIDE of the
image on each side, from images that need no rotation. Downloads take the Flickr
thumbnail of about 300 thousand pixels first and the full image from the public bucket
when the thumbnail is gone, because the link here is slow.
"""

from __future__ import annotations

import csv
import random
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from roshni_train.boxes import Box
from roshni_train.manifest import UNKNOWN

OTHER = "other"
PERSON = "person"
SKIP = "skip"
MIN_SIDE = 0.08
BUCKET = "https://s3.amazonaws.com/open-images-dataset"

Fetch = Callable[[str], bytes]


@dataclass(frozen=True)
class OiBox:
    split: str
    image_id: str
    target: str
    source_class: str
    x0: float
    x1: float
    y0: float
    y1: float


@dataclass(frozen=True)
class OiImage:
    image_id: str
    split: str
    thumbnail: str
    rotation: str
    license: str
    author: str
    landing: str


def class_names(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row[0]: row[1] for row in csv.reader(f) if len(row) >= 2}


def read_table(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["display_name"].strip(): r["to"].strip() for r in csv.DictReader(f)}


def boxes_in(
    box_csv: Path, split: str, names: dict[str, str], table: dict[str, str]
) -> Iterator[OiBox]:
    """Usable boxes from one split's box list, each with its target label."""
    with box_csv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["IsDepiction"] != "0" or r["IsGroupOf"] != "0":
                continue
            x0, x1, y0, y1 = (float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax"))
            if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
                continue
            name = names.get(r["LabelName"])
            if name is None:
                continue
            target = table.get(name, OTHER)
            if target == SKIP:
                continue
            yield OiBox(split, r["ImageID"], target, name, x0, x1, y0, y1)


def select(
    found: list[OiBox],
    per_class: int,
    person: int,
    other_per_class: int,
    other_total: int,
    unknown_per_class: int,
    seed: int = 0,
) -> list[OiBox]:
    """A capped, seeded sample. Caps apply per target label, and per source class for other
    and unknown so that no single kind dominates them."""
    rng = random.Random(seed)
    by_key: dict[tuple[str, str], list[OiBox]] = defaultdict(list)
    for b in found:
        key = (b.target, b.source_class if b.target in (OTHER, UNKNOWN) else "")
        by_key[key].append(b)
    chosen: list[OiBox] = []
    others: list[OiBox] = []
    for (target, _), group in sorted(by_key.items()):
        rng.shuffle(group)
        if target == OTHER:
            others += group[:other_per_class]
        elif target == UNKNOWN:
            chosen += group[:unknown_per_class]
        elif target == PERSON:
            chosen += group[:person]
        else:
            chosen += group[:per_class]
    rng.shuffle(others)
    return chosen + others[:other_total]


def image_index(image_csv: Path, wanted: set[str]) -> dict[str, OiImage]:
    out: dict[str, OiImage] = {}
    with image_csv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] in wanted:
                out[r["ImageID"]] = OiImage(
                    r["ImageID"],
                    r["Subset"],
                    r.get("Thumbnail300KURL", ""),
                    r.get("Rotation", ""),
                    r.get("License", ""),
                    r.get("Author", ""),
                    r.get("OriginalLandingURL", ""),
                )
    return out


def upright(image: OiImage) -> bool:
    return image.rotation in ("", "0", "0.0")


def http_fetch(url: str) -> bytes:  # pragma: no cover, network
    with urllib.request.urlopen(url, timeout=60) as response:
        data: bytes = response.read()
        return data


def download(
    images: list[OiImage], out_dir: Path, fetch: Fetch = http_fetch, workers: int = 16
) -> dict[str, Path]:
    """Each image to out_dir/<id>.jpg, thumbnail first, bucket original if that fails.
    Files already present are kept. Returns the images that are on disk."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(image: OiImage) -> tuple[str, Path | None]:
        path = out_dir / f"{image.image_id}.jpg"
        if path.is_file() and path.stat().st_size > 0:
            return image.image_id, path
        urls = [u for u in (image.thumbnail, f"{BUCKET}/{image.split}/{image.image_id}.jpg") if u]
        for url in urls:
            try:
                data = fetch(url)
            except OSError:
                continue
            if len(data) > 1000:
                path.write_bytes(data)
                return image.image_id, path
        return image.image_id, None

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, images))
    return {i: p for i, p in results if p is not None}


def to_boxes(chosen: list[OiBox], paths: dict[str, Path]) -> Iterator[Box]:
    """Pixel boxes on the downloaded files, in a stable order, for boxes.boxes."""
    sizes: dict[str, tuple[int, int]] = {}
    for b in sorted(chosen, key=lambda b: (b.image_id, b.target, b.x0, b.y0)):
        path = paths.get(b.image_id)
        if path is None:
            continue
        if b.image_id not in sizes:
            with Image.open(path) as image:
                sizes[b.image_id] = image.size
        w, h = sizes[b.image_id]
        yield Box(path, b.target, b.x0 * w, b.y0 * h, b.x1 * w, b.y1 * h)


def write_credits(images: dict[str, OiImage], paths: dict[str, Path], out: Path) -> None:
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image_id", "author", "license", "landing_url"])
        for image_id in sorted(paths):
            i = images[image_id]
            writer.writerow([i.image_id, i.author, i.license, i.landing])
