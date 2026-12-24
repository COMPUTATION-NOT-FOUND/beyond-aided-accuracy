"""The v9 detector's dataset: home26's 98 classes plus 10 new ones, D-098, 2026-11-16.

v7 trained on Roboflow close-ups alone and forgot home scenes. v9 keeps the base set and
the home frames and adds every Roboflow VOC zip through a cleaner:

    copies        identical files dropped, near copies (dHash within 6 bits) kept once,
                  and a copy group never spans two splits
    bad boxes     tiny, near full image, very thin or empty boxes dropped
    missing       home26 boxes added where a set left an object unlabelled
    confusion     an old class box that home26 calls something else is listed for review. It
                  still trains unless marked n in review.csv
    empties       at most 10% of a source's training images may have no box

Every result is kept in a jsonl cache keyed by the image file's SHA256. A rerun only works
on images the cache lacks, and home26 boxes are worked out again only for a new model.
The cache keeps the raw label names, so a table change needs no new scan.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roshni_train import detect, student

OLD_CLASSES = 98
ANY = "*"
NEAR_BITS = 6
BANDS = 7
MIN_AREA = 0.001
MAX_AREA = 0.98
MAX_ASPECT = 15.0
CONFUSE_SCORE = 0.6
CONFUSE_OVERLAP = 0.7
EMPTY_SHARE = 0.10
NEW_CAP = 4000
OLD_PER_CLASS = 600
REPEAT_TARGET = 2000
MAX_REPEAT = 4
HOME_REPEATS = 10
SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NUMBER = re.compile(r"^\d+$")

Raw = tuple[str, float, float, float, float]
Corners = tuple[float, float, float, float]


@dataclass
class Row:
    """One image in the cache. Boxes are corner fractions with their raw label names."""

    sha: str
    source: str
    rel: str
    size: int
    dhash: int
    boxes: list[Raw]
    pseudo: dict[str, list[tuple[int, float, float, float, float, float]]] = field(
        default_factory=dict
    )

    def to_json(self) -> str:
        data = {
            "sha": self.sha,
            "source": self.source,
            "rel": self.rel,
            "size": self.size,
            "dhash": f"{self.dhash:016x}",
            "boxes": [list(b) for b in self.boxes],
            "pseudo": {k: [list(p) for p in v] for k, v in self.pseudo.items()},
        }
        return json.dumps(data, ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> Row:
        d = json.loads(text)
        return Row(
            d["sha"],
            d["source"],
            d["rel"],
            d["size"],
            int(d["dhash"], 16),
            [(str(b[0]), *map(float, b[1:])) for b in d["boxes"]],  # type: ignore[misc]
            {
                k: [(int(p[0]), *map(float, p[1:])) for p in v]  # type: ignore[misc]
                for k, v in d["pseudo"].items()
            },
        )


def load_cache(path: Path) -> dict[tuple[str, str], Row]:
    rows: dict[tuple[str, str], Row] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = Row.from_json(line)
                rows[(row.source, row.rel)] = row
    return rows


def save_cache(path: Path, rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(r.to_json() + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def dhash_of(gray: Any) -> int:  # noqa: ANN401
    """A 64 bit difference hash from a 9 by 8 grayscale PIL image."""
    px = list(gray.getdata())
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(px[y * 9 + x] > px[y * 9 + x + 1])
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def copy_groups(hashes: dict[str, int], bits: int = NEAR_BITS) -> dict[str, str]:
    """Each key to its group's leader. Keys go in sorted order. A key joins the first leader
    whose hash is within `bits`, else it leads a new group. Groups do not chain, so a slow
    pan of similar photos does not fold into one image.

    Two hashes within 6 bits agree on at least one of 7 bands, so only leaders that share
    a band value are compared.
    """
    width = math.ceil(64 / BANDS)
    mask = (1 << width) - 1
    buckets: list[dict[int, list[str]]] = [defaultdict(list) for _ in range(BANDS)]
    out: dict[str, str] = {}
    for k in sorted(hashes):
        h = hashes[k]
        bands = [(h >> (band * width)) & mask for band in range(BANDS)]
        near = {
            lead
            for band, value in enumerate(bands)
            for lead in buckets[band].get(value, ())
            if hamming(hashes[lead], h) <= bits
        }
        if near:
            out[k] = min(near)
            continue
        out[k] = k
        for band, value in enumerate(bands):
            buckets[band][value].append(k)
    return out


def group_split(splits: Iterable[str]) -> str:
    """A group with any test image is test, then val, else train. No copy leaks into test."""
    found = set(splits)
    for split in ("test", "val"):
        if split in found:
            return split
    return "train"


def good_box(x0: float, y0: float, x1: float, y1: float) -> bool:
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return False
    if not MIN_AREA <= w * h <= MAX_AREA:
        return False
    return max(w / h, h / w) <= MAX_ASPECT


def target_of(label: str, labels: dict[str, str]) -> str:
    """The table's target for a raw label. A `*` row catches every label of its source."""
    key = label.strip().lower()
    if key in labels:
        return labels[key]
    if ANY in labels:
        return labels[ANY]
    raise ValueError(f"label {label!r} is not in the v9 table")


def odd_name(source: str, label: str, labels: dict[str, str]) -> bool:
    """A wildcard source's label that is not a plain number, such as a README line."""
    key = label.strip().lower()
    return key not in labels and ANY in labels and not NUMBER.match(key)


def confused(rows: list[tuple[int, Corners]], pseudo: Iterable[tuple[int, float, Corners]]) -> bool:
    """True when an old class box is a sure home26 box of another class."""
    for cls, box in rows:
        if cls >= OLD_CLASSES:
            continue
        for p_cls, score, p_box in pseudo:
            if (
                p_cls != cls
                and score >= CONFUSE_SCORE
                and student.iou(box, p_box) >= CONFUSE_OVERLAP
            ):
                return True
    return False


def cap_empty(names: list[str], empty: set[str], share: float = EMPTY_SHARE) -> list[str]:
    """All images with boxes, plus a stable choice of empty ones up to `share` of the result."""
    full = [n for n in names if n not in empty]
    room = int(len(full) * share / (1 - share))
    return full + student.capped([n for n in names if n in empty], room)


def cap_classes(images: dict[str, list[int]], cap: int, only: set[int] | None = None) -> list[str]:
    """A stable choice of images so no class passes `cap` boxes by much.

    An image is kept while any of its classes is still under the cap. Classes outside `only`
    are counted but never keep an image on their own.
    """
    counts: Counter[int] = Counter()
    kept = []
    for name in student.capped(list(images), len(images)):
        classes = images[name]
        wanted = [c for c in classes if only is None or c in only]
        if not wanted or any(counts[c] < cap for c in wanted):
            kept.append(name)
            counts.update(classes)
    return kept


def per_class_sample(classes_of: dict[str, set[int]], per_class: int) -> list[str]:
    """Up to `per_class` stable images for each class, joined."""
    by_class: dict[int, list[str]] = defaultdict(list)
    for name, classes in classes_of.items():
        for c in classes:
            by_class[c].append(name)
    chosen: set[str] = set()
    for names in by_class.values():
        chosen.update(student.capped(names, per_class))
    return sorted(chosen)


def repeat_factor(classes: Iterable[int], counts: Counter[int], target: int) -> int:
    """sqrt(target / count), rounded, for the image's rarest class, from 1 to MAX_REPEAT."""
    found = [counts[c] for c in classes if counts[c] > 0]
    if not found:
        return 1
    return max(1, min(MAX_REPEAT, math.floor(math.sqrt(target / min(found)) + 0.5)))


def voc_images(folder: Path) -> Iterator[tuple[Path, list[Raw]]]:
    """Every VOC image with its boxes as fractions, empty images too."""
    from PIL import Image

    for xml in sorted(folder.rglob("*.xml")):
        root = ET.parse(xml).getroot()
        name = root.findtext("filename") or ""
        image = xml.parent / name if name else None
        if image is None or not image.is_file():
            image = next((c for s in SUFFIXES if (c := xml.with_suffix(s)).is_file()), None)
        if image is None:
            continue
        width = float(root.findtext("size/width") or 0)
        height = float(root.findtext("size/height") or 0)
        if width <= 0 or height <= 0:
            with Image.open(image) as im:
                width, height = im.size
        found: list[Raw] = []
        for obj in root.iter("object"):
            b = obj.find("bndbox")
            if b is None:
                continue
            x0, y0 = float(b.findtext("xmin") or 0), float(b.findtext("ymin") or 0)
            x1, y1 = float(b.findtext("xmax") or 0), float(b.findtext("ymax") or 0)
            found.append(
                (obj.findtext("name") or "", x0 / width, y0 / height, x1 / width, y1 / height)
            )
        yield image, found


def scan(folder: Path, source: str, cache: dict[tuple[str, str], Row]) -> tuple[list[Row], int]:
    """Rows for one unpacked set. Cached rows are reused when the file size matches."""
    from PIL import Image

    rows, new = [], 0
    for image, found in voc_images(folder):
        rel = image.relative_to(folder).as_posix()
        size = image.stat().st_size
        old = cache.get((source, rel))
        if old is not None and old.size == size:
            old.boxes = found
            rows.append(old)
            continue
        data = image.read_bytes()
        with Image.open(image) as im:
            gray = im.convert("L").resize((9, 8))
        row = Row(hashlib.sha256(data).hexdigest(), source, rel, size, dhash_of(gray), found)
        cache[(source, rel)] = row
        rows.append(row)
        new += 1
    return rows, new


def model_key(weights: Path) -> str:
    return hashlib.sha256(weights.read_bytes()).hexdigest()[:16]


def pseudo_boxes(
    weights: Path, folders: dict[str, Path], rows: list[Row], key: str
) -> int:  # pragma: no cover
    """home26 boxes for rows that lack them for this model. Returns images run."""
    from ultralytics.models import YOLO

    todo = [r for r in rows if key not in r.pseudo]
    if not todo:
        return 0
    model = YOLO(str(weights))
    for start in range(0, len(todo), 64):
        chunk = todo[start : start + 64]
        paths = [str(folders[r.source] / r.rel) for r in chunk]
        results = model.predict(paths, imgsz=320, conf=student.PSEUDO_SCORE, verbose=False)
        for row, result in zip(chunk, results, strict=True):
            b = getattr(result, "boxes", None)
            row.pseudo = {
                key: [
                    (int(c), round(float(s), 3), *(round(float(v), 5) for v in xy))  # type: ignore[misc]
                    for c, s, xy in zip(b.cls, b.conf, b.xyxyn, strict=True)
                ]
                if b is not None
                else []
            }
    return len(todo)


@dataclass
class Clean:
    """One kept image after cleaning, ready to place."""

    row: Row
    split: str
    lines: list[str]
    labelled: list[int]
    flags: list[str]


def clean(
    rows: list[Row],
    labels: dict[str, str],
    index: dict[str, int],
    has_test: bool,
    key: str | None,
) -> tuple[list[Clean], Counter[str]]:
    """One source's rows, cleaned. Flagged images come back too, so they can be listed."""
    notes: Counter[str] = Counter()
    by_sha: dict[str, Row] = {}
    for r in rows:
        if r.sha in by_sha:
            notes["identical"] += 1
        else:
            by_sha[r.sha] = r
    groups = copy_groups({s: r.dhash for s, r in by_sha.items()})
    members: dict[str, list[Row]] = defaultdict(list)
    for sha, head in groups.items():
        members[head].append(by_sha[sha])
    out = []
    for group in members.values():
        split = group_split(student.split_for(r.rel, has_test) for r in group)
        row = min(group, key=lambda r: r.sha)
        notes["near copy"] += len(group) - 1
        lines, labelled, flags = [], [], []
        for label, x0, y0, x1, y1 in row.boxes:
            target = target_of(label, labels)
            if target == student.SKIP:
                continue
            if not good_box(x0, y0, x1, y1):
                notes["bad box"] += 1
                continue
            if odd_name(row.source, label, labels):
                flags.append("odd name")
            line = detect.yolo_line(index[target], x0, y0, x1, y1)
            if line is not None:
                lines.append(line)
                labelled.append(index[target])
        found = [(c, s, (a, b, cc, d)) for c, s, a, b, cc, d in row.pseudo.get(key or "", [])]
        if found and confused([(int(ln.split()[0]), student.corners(ln)) for ln in lines], found):
            flags.append("confused")
            notes["confused"] += 1
        if found and split != "test":
            lines = student.add_pseudo(lines, [p for p in found if p[0] < OLD_CLASSES])
        out.append(Clean(row, split, lines, labelled, sorted(set(flags))))
    return out, notes


def write_review(path: Path, items: list[Clean], marks: dict[str, str] | None = None) -> None:
    """The flagged images, with any keep mark the user gave in an earlier review.csv."""
    marks = marks or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["sha", "source", "rel", "split", "flags", "keep"])
        for c in items:
            w.writerow(
                [
                    c.row.sha,
                    c.row.source,
                    c.row.rel,
                    c.split,
                    "|".join(c.flags),
                    marks.get(c.row.sha, ""),
                ]
            )


def read_marks(path: Path) -> dict[str, str]:
    """SHA to the keep mark (y or n) the user gave in an earlier review.csv.

    Flagged images train unless marked n. The review sheets showed that most "confused"
    images are right and home26 is wrong (a backpack it calls a suitcase), so they are
    the examples v9 needs.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        marks = {r["sha"]: (r.get("keep") or "").strip().lower() for r in rows}
    return {k: v for k, v in marks.items() if v in {"y", "n"}}


def contact_sheets(
    folder: Path, items: list[Clean], roots: dict[str, Path], names: list[str], per: int = 16
) -> int:  # pragma: no cover
    """One 4 by 4 sheet per source and flag, spread over that group, boxes drawn."""
    from PIL import Image, ImageDraw

    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("sheet_*.jpg"):
        old.unlink()
    groups: dict[str, list[Clean]] = defaultdict(list)
    for c in items:
        groups[f"{c.row.source}_{'_'.join(c.flags)}".replace(" ", "-")].append(c)
    sheets = 0
    for key, group in sorted(groups.items()):
        step = max(1, len(group) // per)
        sheet = Image.new("RGB", (4 * 256, 4 * 256), "white")
        for i, c in enumerate(group[::step][:per]):
            with Image.open(roots[c.row.source] / c.row.rel) as im:
                tile = im.convert("RGB").resize((256, 256))
            draw = ImageDraw.Draw(tile)
            for line in c.lines:
                x0, y0, x1, y1 = (v * 256 for v in student.corners(line))
                draw.rectangle((x0, y0, x1, y1), outline="red", width=2)
                draw.text((x0 + 2, y0 + 2), names[int(line.split()[0])], fill="red")
            draw.text((2, 244), f"{c.row.source} {'|'.join(c.flags)}", fill="blue")
            sheet.paste(tile, ((i % 4) * 256, (i // 4) * 256))
        sheet.save(folder / f"sheet_{key}.jpg", quality=85)
        sheets += 1
    return sheets


def _link(src: Path, dst: Path) -> None:
    import os

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            dst.write_bytes(src.read_bytes())


def place(
    out: Path, split: str, name: str, image: Path, lines: list[str], repeats: int = 1
) -> None:
    """Hard links for the image, `repeats` times under r<n>_ names when repeated."""
    for r in range(repeats):
        stem = name if r == 0 else f"r{r}_{name}"
        _link(image, out / "images" / split / f"{stem}{image.suffix.lower()}")
        label = out / "labels" / split / f"{stem}.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")


def classes_in(text: str) -> list[int]:
    return [int(line.split()[0]) for line in text.splitlines() if line.strip()]


def build(  # pragma: no cover
    zips: Path,
    extract_root: Path,
    cache_dir: Path,
    out: Path,
    base: Path,
    home: Path,
    weights: Path | None,
    table: dict[str, dict[str, str]],
    names: list[str],
    dry_run: bool,
) -> dict[str, Any]:
    """The whole v9 set. With dry_run only the cache, review list and counts are made."""
    import shutil

    index = {n: i for i, n in enumerate(names)}
    cache_path = cache_dir / "images.jsonl"
    cache = load_cache(cache_path)
    report: dict[str, Any] = {}
    rows_of: dict[str, list[Row]] = {}
    folders: dict[str, Path] = {}
    for zip_path in sorted(zips.glob("*.voc.zip")):
        source = student.source_key(zip_path.name)
        if source not in table:
            raise ValueError(f"{zip_path.name}: source {source!r} is not in the v9 table")
        folders[source] = student.extract(zip_path, extract_root)
        rows_of[source], new = scan(folders[source], source, cache)
        print(source, len(rows_of[source]), "images,", new, "new", flush=True)
        save_cache(cache_path, cache.values())
    key = model_key(weights) if weights else None
    has_test = {s: (f / "test").is_dir() for s, f in folders.items()}
    if weights and key:
        heads = []
        for source, rows in rows_of.items():
            done, _ = clean(rows, table[source], index, has_test[source], None)
            heads += [c.row for c in done if c.split != "test"]
        ran = pseudo_boxes(weights, folders, heads, key)
        print("home26 run on", ran, "images", flush=True)
        save_cache(cache_path, cache.values())
    marks = read_marks(cache_dir / "review.csv")
    kept: list[Clean] = []
    review: list[Clean] = []
    for source, rows in rows_of.items():
        done, notes = clean(rows, table[source], index, has_test[source], key)
        report[f"clean {source}"] = dict(notes)
        for c in done:
            if c.flags:
                review.append(c)
            if marks.get(c.row.sha) == "n":
                continue
            kept.append(c)
    write_review(cache_dir / "review.csv", review, marks)
    report["review"] = dict(Counter("|".join(c.flags) for c in review))
    report["sheets"] = contact_sheets(cache_dir / "review", review, folders, names)

    train = [c for c in kept if c.split == "train"]
    by_name = {f"{c.row.source}_{c.row.sha[:12]}": c for c in train}
    chosen: list[str] = []
    for source in rows_of:
        mine = [n for n, c in by_name.items() if c.row.source == source]
        empty = {n for n in mine if not by_name[n].labelled}
        chosen += cap_empty(mine, empty)
    before = Counter(c for n in chosen for c in by_name[n].labelled)
    chosen = cap_classes({n: by_name[n].labelled for n in chosen}, NEW_CAP)
    after = Counter(c for n in chosen for c in by_name[n].labelled)
    report["labelled boxes"] = {names[c]: [before[c], after[c]] for c in sorted(before)}

    base_text: dict[str, str] = {}
    for label in (base / "labels" / "train").glob("*.txt"):
        base_text[label.stem] = label.read_text(encoding="utf-8")
    replay = per_class_sample({s: set(classes_in(t)) for s, t in base_text.items()}, OLD_PER_CLASS)
    home_text = {
        p.stem: p.read_text(encoding="utf-8") for p in (home / "labels" / "train").glob("*.txt")
    }
    counts: Counter[int] = Counter()
    for n in chosen:
        counts.update(classes_in("\n".join(by_name[n].lines)))
    for s in replay:
        counts.update(classes_in(base_text[s]))
    for t in home_text.values():
        counts.update(classes_in(t) * HOME_REPEATS)
    repeats = {n: repeat_factor(set(by_name[n].labelled), counts, REPEAT_TARGET) for n in chosen}
    repeats |= {
        f"base_{s}": repeat_factor(set(classes_in(base_text[s])), counts, REPEAT_TARGET)
        for s in replay
    }
    report["train images"] = {
        "new": len(chosen),
        "base": len(replay),
        "home": len(home_text) * HOME_REPEATS,
        "listed with repeats": sum(repeats.values()) + len(home_text) * HOME_REPEATS,
    }
    report["repeats"] = dict(sorted(Counter(repeats.values()).items()))
    report["all boxes"] = {names[c]: counts[c] for c in sorted(counts)}
    report["held out"] = dict(
        Counter(f"{c.split} {c.row.source}" for c in kept if c.split != "train")
    )
    if dry_run:
        return report

    for part in ("images", "labels"):
        shutil.rmtree(out / part, ignore_errors=True)
    for n in chosen:
        c = by_name[n]
        place(out, "train", n, folders[c.row.source] / c.row.rel, c.lines, repeats[n])
    base_images = {p.stem: p for p in (base / "images" / "train").iterdir()}
    for s in replay:
        if s in base_images:
            place(
                out,
                "train",
                f"base_{s}",
                base_images[s],
                base_text[s].splitlines(),
                repeats[f"base_{s}"],
            )
    for p in (home / "images" / "train").iterdir():
        if p.stem in home_text:
            place(out, "train", f"home_{p.stem}", p, home_text[p.stem].splitlines(), HOME_REPEATS)
    for c in kept:
        if c.split != "train":
            place(
                out,
                c.split,
                f"{c.row.source}_{c.row.sha[:12]}",
                folders[c.row.source] / c.row.rel,
                c.lines,
            )
    for p in (base / "images" / "val").iterdir():
        label = base / "labels" / "val" / f"{p.stem}.txt"
        text = label.read_text(encoding="utf-8") if label.exists() else ""
        place(out, "val", f"base_{p.stem}", p, text.splitlines())
    lines = "".join(f"  {i}: {json.dumps(n)}\n" for i, n in enumerate(names))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        f"test: images/test\nnames:\n{lines}",
        encoding="utf-8",
    )
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
