"""Handwriting OCR comparison, D-099. Test only, nothing here changes the app.

It reads a fixed sample of name crops from the Kaggle handwritten names test split. Each
crop is one name line, so no detection runs. Every engine reads the same crops and gets
character error rate (CER), exact match and ms per crop. Truth and reads are uppercased
and spaces are collapsed before scoring.

    uv run --with transformers --with sentencepiece python scripts/hw_compare.py
        [--zip ../handwriting_names.zip] [--truth ../handwriting_names_test.csv]
        [--count 500] [--export D:/RoshniData/hw_test] [--skip-trocr]

--export also writes the crops and truth.csv, so the ML Kit run on the emulator
(OcrComparisonTest) can use the same sample later.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import time
import zipfile
from pathlib import Path

import numpy as np

from roshni_train import ocr

MODELS = Path("D:/RoshniData/models")
PADDLE = {
    "app small_ascii_rec (v6)": MODELS / "ppocrv6/small_ascii_rec",
    "v6 small_rec": MODELS / "ppocrv6/small_rec",
    "v6 tiny_rec": MODELS / "ppocrv6/tiny_rec",
    "v5 server_rec": MODELS / "hw/v5_server_rec",
    "v5 en_mobile_rec": MODELS / "hw/v5_en_mobile_rec",
}
TROCR = MODELS / "hw/trocr_small"


def norm(text: str) -> str:
    return " ".join(text.upper().split())


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def sample(truth: Path, count: int) -> list[tuple[str, str]]:
    """count (file, name) pairs, picked by hash of the file name so every run gets the same."""
    with truth.open(encoding="utf-8") as f:
        rows = [(r["FILENAME"], norm(r["IDENTITY"] or "")) for r in csv.DictReader(f)]
    rows = [r for r in rows if r[1] and r[1] not in {"UNREADABLE", "EMPTY"}]
    rows.sort(key=lambda r: hashlib.sha1(r[0].encode()).hexdigest())
    return rows[:count]


def score(name: str, reads: list[str], truth: list[str], seconds: float) -> dict[str, object]:
    edits = sum(distance(r, t) for r, t in zip(reads, truth, strict=True))
    chars = sum(len(t) for t in truth)
    exact = sum(r == t for r, t in zip(reads, truth, strict=True))
    return {
        "engine": name,
        "cer": round(edits / chars, 4),
        "exact": round(exact / len(truth), 4),
        "ms_per_crop": round(1000 * seconds / len(truth), 1),
    }


def paddle_reads(folder: Path, crops: list[np.ndarray]) -> tuple[list[str], float]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(folder / "inference.onnx"), options, providers=["CPUExecutionProvider"]
    )
    feed = session.get_inputs()[0].name
    first = session.run(None, {feed: ocr.rec_input(crops[:1])})[0]
    characters = ocr.characters_from(folder / "inference.yml", int(first.shape[-1]))
    allowed = np.array([i == 0 or ocr.is_printable_ascii(c) for i, c in enumerate(characters)])
    reads = []
    start = time.perf_counter()
    for c in crops:  # one at a time, as the app reads one line per call
        probs = session.run(None, {feed: ocr.rec_input([c])})[0]
        reads.append(norm(ocr.ctc_decode(probs, characters, allowed)[0][0]))
    return reads, time.perf_counter() - start


def trocr_reads(crops: list[np.ndarray]) -> tuple[list[str], float]:
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    torch.set_num_threads(4)
    processor = TrOCRProcessor.from_pretrained(TROCR)
    model = VisionEncoderDecoderModel.from_pretrained(TROCR).eval()
    reads = []
    start = time.perf_counter()
    with torch.no_grad():
        for c in crops:
            image = Image.fromarray(c[:, :, ::-1].copy())
            pixels = processor(images=image, return_tensors="pt").pixel_values
            ids = model.generate(pixels, max_new_tokens=24)
            reads.append(norm(processor.batch_decode(ids, skip_special_tokens=True)[0]))
    return reads, time.perf_counter() - start


def main() -> None:
    import cv2

    p = argparse.ArgumentParser()
    p.add_argument("--zip", default="../handwriting_names.zip")
    p.add_argument("--truth", default="../handwriting_names_test.csv")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--export", default="")
    p.add_argument("--out", default="D:/RoshniData/hw_compare.csv")
    p.add_argument("--skip-trocr", action="store_true")
    args = p.parse_args()

    picked = sample(Path(args.truth), args.count)
    truth = [t for _, t in picked]
    crops = []
    with zipfile.ZipFile(args.zip) as z:
        for name, _ in picked:
            data = np.frombuffer(z.read(f"test_v2/test/{name}"), np.uint8)
            crops.append(cv2.imdecode(data, cv2.IMREAD_COLOR))
    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["file", "truth"])
        for (name, t), c in zip(picked, crops, strict=True):
            cv2.imwrite(str(out / name), c)
            w.writerow([name, t])
        (out / "truth.csv").write_text(buf.getvalue(), encoding="utf-8")

    results, reads_by = [], {}
    for label, folder in PADDLE.items():
        if not (folder / "inference.onnx").exists():
            print(f"skip {label}, no model")
            continue
        reads, seconds = paddle_reads(folder, crops)
        reads_by[label] = reads
        results.append(score(label, reads, truth, seconds))
        print(results[-1])
    if not args.skip_trocr:
        reads, seconds = trocr_reads(crops)
        reads_by["trocr-small-handwritten"] = reads
        results.append(score("trocr-small-handwritten", reads, truth, seconds))
        print(results[-1])

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "truth", *reads_by])
        for i, (name, t) in enumerate(picked):
            w.writerow([name, t, *(r[i] for r in reads_by.values())])
    print(f"\n{'engine':28} {'CER':>7} {'exact':>7} {'ms':>7}")
    for r in sorted(results, key=lambda r: r["cer"]):
        print(f"{r['engine']:28} {r['cer']:7.3f} {r['exact']:7.3f} {r['ms_per_crop']:7.1f}")


if __name__ == "__main__":
    main()
