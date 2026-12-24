"""Command line entry point. Backlog P3-04.

Stages. `manifest validate`, `manifest summary`, `manifest group`, `frames`,
`intake folders`, `intake boxes`, `train`, `calibrate`, `names`, `export`, `baseline`, `report`,
`detect build`, `detect train`, `detect export`, `notes seed`, `notes cut`, `notes build`,
`notes train`, `notes export`, `notes gate`, `ocr set`, `ocr eval`, `ocr trim`, `ocr pack`,
`ocr score`.
Train needs the train dependency group. Export needs the export group and Linux,
which means WSL on this team's machines, D-018.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from roshni_train import calibration, manifest

VERSION = "0.1.0"


def _manifest_validate(args: argparse.Namespace) -> int:
    m = manifest.read(Path(args.csv))
    try:
        manifest.validate(
            m, min_per_class=args.min_per_class, check_files=Path(args.root) if args.root else None
        )
    except manifest.ManifestError as error:
        print(f"invalid: {error}")
        return 1
    print(f"valid, {len(m.rows)} rows, {len(m.classes)} classes, digest {m.digest()}")
    return 0


def _manifest_summary(args: argparse.Namespace) -> int:
    m = manifest.read(Path(args.csv))
    print(json.dumps({"digest": m.digest(), **manifest.summary(m)}, indent=2, sort_keys=True))
    return 0


def _manifest_group(args: argparse.Namespace) -> int:
    """Hash every image, chain near duplicates into groups, deal groups to splits. D-040."""
    from roshni_train import grouping

    m = manifest.read(Path(args.csv))
    if args.session_gap > 0:
        m = grouping.group_sessions(m, args.session_gap)
    known = grouping.known_indices(m)
    bits = grouping.hash_rows(m, Path(args.root), known, report=True)
    grouped = grouping.regroup(m, bits, args.max_distance, known)
    split = grouping.assign_splits(grouped, args.val, args.test, args.seed)
    manifest.write(split, Path(args.out or args.csv))
    groups = len({r.group_key for r in split.rows})
    print(f"{len(split.rows)} rows in {groups} groups, digest {split.digest()}")
    return 0


def _video_sample(args: argparse.Namespace) -> int:
    """Plain video to full size stills and a frames.csv per run. D-075."""
    from roshni_train import frames, video

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[video.Sampled] = []
    for clip in frames.clips_in(Path(args.clips)):
        done = video.sample(clip, out, args.rate, args.blur_share, args.max_distance)
        kept = [r for r in done if r.status == video.KEPT]
        print(f"{clip.name}: {len(done)} sampled, {len(kept)} kept")
        names = [out / clip.stem / r.name for r in kept]
        video.contact_sheet(names, out / f"{clip.stem}_sheet.jpg")
        rows.extend(done)
    video.write_rows(rows, out / "frames.csv")
    print(f"{sum(r.status == video.KEPT for r in rows)} frames kept of {len(rows)}")
    return 0


def _frames(args: argparse.Namespace) -> int:
    """Clips to frames and manifest rows, then splits dealt by clip. P4-07, D-036."""
    from roshni_train import frames, grouping

    root = Path(args.root)
    path = Path(args.manifest) if args.manifest else root / "manifest.csv"
    existing = manifest.read(path) if path.is_file() else manifest.Manifest(())
    try:
        merged, log = frames.extract(Path(args.clips), root, existing, args.rate)
    except frames.ClipNameError as error:
        print(f"stopped: {error}")
        return 1
    for line in log:
        print(line)
    clips_per_label: dict[str, set[str]] = {}
    for r in merged.rows:
        if r.label != manifest.UNKNOWN:
            clips_per_label.setdefault(r.label, set()).add(r.group_key)
    for label, clips in sorted(clips_per_label.items()):
        if len(clips) < 3:
            print(f"warning: {label} has {len(clips)} clips, film at least three")
    split = grouping.assign_splits(merged, args.val, 0.0, args.seed)
    manifest.write(split, path)
    print(f"{len(split.rows)} rows, digest {split.digest()}, manifest {path}")
    return 0


def _intake_folders(args: argparse.Namespace) -> int:
    """A public set laid out one folder per class. P4-08, P4-12."""
    from roshni_train import intake

    root = Path(args.root)
    path = Path(args.manifest) if args.manifest else root / "manifest.csv"
    existing = manifest.read(path) if path.is_file() else manifest.Manifest(())
    try:
        result = intake.folders(
            Path(args.dir),
            root,
            args.source,
            existing,
            args.naming,
            intake.read_holdout(Path(args.holdout) if args.holdout else None),
            args.all_unknown,
        )
    except intake.IntakeError as error:
        print(f"stopped: {error}")
        return 1
    for folder in result.skipped_folders:
        print(f"skipped folder {folder}, its name is not a {args.naming} class")
    for label, count in sorted(result.added.items()):
        print(f"{label}: {count} added")
    manifest.write(result.manifest, path)
    print(f"{len(result.manifest.rows)} rows in {path}, run manifest group next")
    return 0


def _baseline(args: argparse.Namespace) -> int:
    """A foreign tflite model on our splits, P4-11. Linux only, like export."""
    from roshni_train import baseline

    if sys.platform != "linux":
        print("baseline runs under Linux only, use WSL, see docs/DECISIONS.md D-018")
        return 1
    m = manifest.read(Path(args.csv))
    report = baseline.evaluate(
        baseline.tflite_predictor(Path(args.model)),
        baseline.read_labels(Path(args.labels)),
        m,
        Path(args.root),
        args.preprocess,
        args.layout,
        args.split,
    )
    Path(args.out).write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    print(f"known accuracy {report.known_accuracy:.3f} on {report.known_count}, report {args.out}")
    return 0


def _intake_openimages(args: argparse.Namespace) -> int:
    """Open Images boxes chosen, downloaded and cropped into the manifest. D-050."""
    from roshni_train import boxes, openimages

    meta = Path(args.meta)
    root = Path(args.root)
    path = Path(args.manifest) if args.manifest else root / "manifest.csv"
    existing = manifest.read(path) if path.is_file() else manifest.Manifest(())
    names = openimages.class_names(meta / "oidv7-class-descriptions-boxable.csv")
    table = openimages.read_table(Path(args.table))
    found: list[openimages.OiBox] = []
    image_csvs = []
    for split in args.splits:
        box_csv = meta / f"{split}-annotations-bbox.csv"
        found += openimages.boxes_in(box_csv, split, names, table)
        image_csvs.append(meta / f"{split}-images-with-rotation.csv")
    index: dict[str, openimages.OiImage] = {}
    wanted = {b.image_id for b in found}
    for image_csv in image_csvs:
        index.update(openimages.image_index(image_csv, wanted))
    usable = [b for b in found if b.image_id in index and openimages.upright(index[b.image_id])]
    chosen = openimages.select(
        usable, args.per_class, args.person, args.other_per_class, args.other, args.unknown
    )
    images = sorted({b.image_id for b in chosen})
    print(f"{len(chosen)} boxes from {len(images)} images, downloading", flush=True)
    image_dir = root / "public" / "openimages" / "images"
    paths = openimages.download([index[i] for i in images], image_dir, workers=args.workers)
    print(f"{len(paths)} of {len(images)} images on disk", flush=True)
    openimages.write_credits(index, paths, root / "public" / "openimages" / "credits.csv")
    merged, counts = boxes.boxes(
        image_dir, root, "open_images", existing, found=openimages.to_boxes(chosen, paths)
    )
    for label, count in sorted(counts.items()):
        print(f"{label}: {count} crops")
    manifest.write(merged, path)
    print(f"{len(merged.rows)} rows in {path}, run manifest prune and group next")
    return 0


def _intake_boxes(args: argparse.Namespace) -> int:
    """A public set with object boxes, VOC or COCO, cropped to images. P4-08, D-039."""
    from roshni_train import boxes, intake

    root = Path(args.root)
    path = Path(args.manifest) if args.manifest else root / "manifest.csv"
    existing = manifest.read(path) if path.is_file() else manifest.Manifest(())
    holdout = intake.read_holdout(Path(args.holdout) if args.holdout else None)
    relabel = boxes.read_relabel(Path(args.labels) if args.labels else None)
    try:
        if args.holdout_count:
            labels = boxes.labels_in(Path(args.dir), relabel)
            picked = boxes.pick_holdout(labels, args.holdout_count)
            holdout = holdout | picked
            record = root / f"{args.source}_holdout.txt"
            record.write_text("".join(f"{label}\n" for label in sorted(holdout)), encoding="utf-8")
            print(f"held out as unknown, listed in {record}: {', '.join(sorted(holdout))}")
        merged, counts = boxes.boxes(Path(args.dir), root, args.source, existing, holdout, relabel)
    except intake.IntakeError as error:
        print(f"stopped: {error}")
        return 1
    for label, count in sorted(counts.items()):
        print(f"{label}: {count} crops")
    manifest.write(merged, path)
    print(f"{len(merged.rows)} rows in {path}, run manifest group next")
    return 0


def _names(args: argparse.Namespace) -> int:
    """Draft Urdu names for the manifest's classes, keeping rows already there. P4-01."""
    from roshni_train import names

    classes = list(manifest.read(Path(args.csv)).classes)
    out = Path(args.out)
    drafted, missing = names.draft(
        classes, names.read_csv(Path(args.dictionary)), names.read_csv(out)
    )
    names.write_csv(drafted, out)
    unsigned = sum(1 for n in drafted if n.urdu and not n.signed_off)
    print(f"{len(drafted)} classes in {out}, {unsigned} drafts await native sign off")
    for c in missing:
        print(f"no name for {c}, it will never be spoken until one is written")
    return 0


def _manifest_prune(args: argparse.Namespace) -> int:
    """Rare classes become unknown rows. Run after intake and before group."""
    m = manifest.read(Path(args.csv))
    pruned, rare = manifest.prune(m, args.min_per_class)
    manifest.write(pruned, Path(args.csv))
    for label in rare:
        print(f"{label} has under {args.min_per_class} training rows, moved to unknown")
    print(f"{len(pruned.classes)} classes kept, digest {pruned.digest()}")
    return 0


def _manifest_extend(args: argparse.Namespace) -> int:
    """Extra sets added to a base manifest whose rows stay untouched. D-066."""
    from roshni_train import boxes, extend, intake

    base = manifest.read(Path(args.base))
    relabel = boxes.read_relabel(Path(args.labels) if args.labels else None)
    try:
        merged, counts = extend.extend(
            base, manifest.read(Path(args.extra)), relabel, args.cap, args.seed
        )
    except intake.IntakeError as error:
        print(f"stopped: {error}")
        return 1
    for label, count in sorted(counts.items()):
        print(f"{label}: {count} added")
    manifest.write(merged, Path(args.out))
    print(f"{len(merged.rows)} rows in {args.out}, digest {merged.digest()}")
    return 0


def _report(args: argparse.Namespace) -> int:
    """A run folder written up as markdown for docs/reports."""
    from roshni_train import report

    report.write(Path(args.run_dir), Path(args.out), args.title)
    print(f"wrote {args.out}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    """Reads the logits npz from train and writes the report as JSON.

    When the npz has a test split, the unknowns are halved by position. Even rows help
    choose the threshold with validation, odd rows and the test split measure it.
    """
    data = np.load(args.npz)
    reject_index = None
    report_path = Path(args.npz).with_name("train_report.json")
    if args.reject_class and report_path.is_file():
        classes = json.loads(report_path.read_text(encoding="utf-8"))["classes"]
        if args.reject_class in classes:
            reject_index = classes.index(args.reject_class)
    unknown = np.asarray(data["unknown_logits"], dtype=np.float64)
    has_test = "test_labels" in data.files and len(data["test_labels"]) > 0
    report = calibration.calibrate(
        np.asarray(data["val_logits"], dtype=np.float64),
        np.asarray(data["val_labels"], dtype=np.int64),
        unknown[0::2] if has_test else unknown,
        min_unknown_rejected=args.min_unknown_rejected,
        reject_index=reject_index,
    )
    written = report.as_dict()
    written["reject_class"] = args.reject_class if reject_index is not None else None
    if has_test:
        written["held_out"] = calibration.held_out(
            report,
            np.asarray(data["test_logits"], dtype=np.float64),
            np.asarray(data["test_labels"], dtype=np.int64),
            unknown[1::2],
            reject_index,
        )
    Path(args.out).write_text(json.dumps(written, indent=2), encoding="utf-8")
    chosen = report.chosen
    if chosen is None:
        wanted = f"{args.min_unknown_rejected:.0%}"
        print(f"no threshold rejects {wanted} of unknowns, report in {args.out}")
        return 1
    print(
        f"temperature {report.temperature:.3f}, threshold {chosen.threshold:.3f}, "
        f"known accuracy {chosen.known_accuracy:.3f}, known rejected {chosen.known_rejected:.3f}, "
        f"unknown rejected {chosen.unknown_rejected:.3f}, report in {args.out}"
    )
    return 0


def _train(args: argparse.Namespace) -> int:
    """Imports torch lazily so the other stages work without the train group installed."""
    from roshni_train.train import TrainConfig, train

    m = manifest.read(Path(args.csv))
    manifest.validate(m, min_per_class=args.min_per_class, check_files=Path(args.root))
    defaults = TrainConfig()
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        freeze_backbone_epochs=args.freeze_epochs,
        backbone=args.backbone,
        backbone_learning_rate=args.backbone_learning_rate,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
        balanced=args.balanced,
        workers=args.workers,
        pretrained=not args.no_pretrained,
        device=args.device or defaults.device,
    )
    report = train(m, Path(args.root), Path(args.out), config)
    print(
        f"best val accuracy {report['best_val_accuracy']:.3f} in {report['seconds']} s on "
        f"{config.device}, weights {report['weights_digest']}, report in {args.out}"
    )
    return 0


def _export(args: argparse.Namespace) -> int:
    """Reads classes and weights from a training run directory."""
    from roshni_train.export import export

    run = Path(args.run_dir)
    train_report = json.loads((run / "train_report.json").read_text(encoding="utf-8"))
    calibration = Path(args.calibration) if args.calibration else None
    try:
        backbone = train_report.get("config", {}).get("backbone", "mobilenet_v3_small")
        classes = list(train_report["classes"])
        names = Path(args.names) if args.names else None
        report = export(run / "best.pt", classes, Path(args.out), calibration, backbone, names)
    except RuntimeError as error:
        print(f"export failed: {error}")
        return 1
    print(f"wrote {args.out}, {report['bytes']} bytes, digest {report['model_digest']}")
    return 0


def _detect_build(args: argparse.Namespace) -> int:
    """One YOLO dataset from COCO, Objects365 and Open Images, plan of 2026-10-25."""
    import yaml
    from ultralytics.utils import ROOT as ULTRALYTICS

    from roshni_train import detect

    classes = detect.read_classes(Path(args.table))
    out = Path(args.out)
    public = Path(args.public)
    with (ULTRALYTICS / "cfg" / "datasets" / "coco.yaml").open(encoding="utf-8") as f:
        coco_names = [name for _, name in sorted(yaml.safe_load(f)["names"].items())]
    counts = {
        "coco": detect.build_coco(public / "coco", out, detect.coco_index(classes, coco_names)),
        "objects365": detect.build_objects365(
            public / "objects365", out, detect.index_by(classes, "objects365")
        ),
    }
    if not args.skip_openimages:
        counts["openimages"] = detect.build_openimages(
            public / "openimages" / "meta", public / "openimages" / "detect", out, classes
        )
    detect.write_yaml(out, classes)
    print(json.dumps({"classes": len(classes), "images": counts}, indent=2))
    return 0


def _detect_student(args: argparse.Namespace) -> int:
    """The 10 class student set for the y26 side app, D-097."""
    import yaml

    from roshni_train import detect, student

    classes = detect.read_classes(Path(args.table))
    index = {c.label: i for i, c in enumerate(classes)}
    table = student.read_map(Path(args.map))
    out, base = Path(args.out), Path(args.base)
    counts: dict[str, object] = {}
    for zip_path in sorted(Path(args.zips).glob("*.voc.zip")):
        key = student.source_key(zip_path.name)
        folder = student.extract(zip_path, Path(args.extract))
        counts[key] = dict(student.build_roboflow(folder, key, out, table[key], index))
        print(key, counts[key], flush=True)
    with (base / "data.yaml").open(encoding="utf-8") as f:
        names = [n for _, n in sorted(yaml.safe_load(f)["names"].items())]
    mapping = student.base_mapping(names, table[student.BASE], index)
    counts["base"] = dict(student.build_base(base, out, mapping, index, student.CAPS))
    counts["home"] = dict(student.remap_home(Path(args.home), Path(args.home_out), mapping))
    if not args.skip_pseudo:
        counts["pseudo boxes"] = student.pseudo_label(Path(args.weights), out, mapping, index)
    data = detect.write_yaml(out, classes)
    data.write_text(data.read_text(encoding="utf-8") + "test: images/test\n", encoding="utf-8")
    detect.write_yaml(Path(args.home_out), classes)
    print(json.dumps(counts, indent=1))
    return 0


def _detect_v9(args: argparse.Namespace) -> int:
    """home26's 98 classes plus 10 new ones, cleaned and cached, D-098."""
    from roshni_train import detect, student, v9data

    names = [c.label for c in detect.read_classes(Path(args.table))]
    report = v9data.build(
        Path(args.zips),
        Path(args.extract),
        Path(args.cache),
        Path(args.out),
        Path(args.base),
        Path(args.home),
        None if args.skip_pseudo else Path(args.weights),
        student.read_map(Path(args.map)),
        names,
        args.dry_run,
    )
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


def _detect_train(args: argparse.Namespace) -> int:
    from roshni_train import detect

    best = detect.train(
        Path(args.data),
        Path(args.project),
        args.epochs,
        args.imgsz,
        args.batch,
        args.optimizer,
        args.workers,
        args.name,
        args.weights,
        args.lr0,
        args.patience,
    )
    print(f"best weights {best}")
    return 0


def _detect_home(args: argparse.Namespace) -> int:
    from roshni_train import detect, home

    classes = detect.read_classes(Path(args.table))
    print(home.build(Path(args.frames), classes, Path(args.out)))
    return 0


def _detect_mix(args: argparse.Namespace) -> int:
    from roshni_train import home

    counts = home.mix(
        Path(args.home),
        Path(args.public),
        Path(args.out),
        args.repeats,
        args.count,
        args.per_class,
        names=Path(args.names) if args.names else None,
    )
    print(counts)
    return 0


def _detect_score(args: argparse.Namespace) -> int:
    from roshni_train import detect, home

    names = [c.label for c in detect.read_classes(Path(args.table))]
    root = Path(args.home)
    images = sorted((root / "images" / args.split).iterdir())
    found = home.predict(Path(args.weights), images, args.imgsz, args.input, 0.05, args.nms)
    results = {}
    for cut in args.cuts:
        for need in (home.HIT_OVERLAP, 0.3):
            tallies = home.score(root, args.split, found, cut, args.cross, need)
            results[f"cut {cut} overlap {need}"] = home.report(tallies, names)
    print(json.dumps(results, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


def _detect_export(args: argparse.Namespace) -> int:
    """Float TFLite, then objects.json beside it. The app's assets are left alone."""
    import shutil

    from roshni_train import detect

    classes = detect.read_classes(Path(args.table))
    tflite = detect.export(Path(args.weights), Path(args.data), args.imgsz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = out / "objects.tflite"
    shutil.copyfile(tflite, model)
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    meta = detect.objects_json(
        classes, current, model.name, detect.sha256(model), args.imgsz, args.model_text, args.input
    )
    (out / "objects.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {model} and objects.json, {len(classes)} classes, {len(meta['names'])} named")
    return 0


def _notes_seed(args: argparse.Namespace) -> int:
    from roshni_train import note_detect

    print(note_detect.build_seed(Path(args.rf), Path(args.out)))
    return 0


def _notes_cut(args: argparse.Namespace) -> int:
    from roshni_train import note_detect

    records = note_detect.cut_stage(
        Path(args.manifest), Path(args.root), Path(args.rf), Path(args.seed), Path(args.out)
    )
    print(f"{len(records)} cutouts")
    return 0


def _notes_build(args: argparse.Namespace) -> int:
    from roshni_train import note_detect

    sizes = {"train": args.train, "val": args.val, "test": args.test}
    counts = note_detect.build(
        Path(args.cutouts),
        Path(args.manifest),
        Path(args.root),
        Path(args.rf),
        Path(args.out),
        sizes,
    )
    print(json.dumps(counts, indent=2, sort_keys=True))
    return 0


def _notes_train(args: argparse.Namespace) -> int:
    from roshni_train import detect

    best = detect.train(
        Path(args.data),
        Path(args.project),
        args.epochs,
        args.imgsz,
        args.batch,
        workers=args.workers,
        name=args.name,
    )
    print(f"best weights {best}")
    return 0


def _notes_export(args: argparse.Namespace) -> int:
    """Float TFLite, then note_boxes.json beside it. The app's assets are left alone."""
    import shutil

    from roshni_train import detect, note_detect

    tflite = detect.export(Path(args.weights), Path(args.data), args.imgsz)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = out / "note_boxes.tflite"
    shutil.copyfile(tflite, model)
    meta = note_detect.note_json(model.name, detect.sha256(model), args.imgsz)
    (out / "note_boxes.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {model} and note_boxes.json")
    return 0


def _notes_fresh(args: argparse.Namespace) -> int:
    from roshni_train import note_detect

    drawn = note_detect.fresh(
        Path(args.cutouts),
        Path(args.manifest),
        Path(args.root),
        Path(args.rf),
        Path(args.out),
        args.count,
        args.seed,
    )
    print(f"{drawn} scenes in {args.out}")
    return 0


def _notes_gate(args: argparse.Namespace) -> int:
    from roshni_train import note_detect, note_gate

    manifest, root = Path(args.manifest), Path(args.root)
    unknowns = note_detect.background_rows(manifest, root)["test"]
    unknowns += note_detect.other_rows(manifest, root).get("test", [])
    result = note_gate.run_gate(
        Path(args.dataset), Path(args.weights), Path(args.classifier), unknowns, args.min_score
    )
    text = json.dumps(result, indent=2, sort_keys=True)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(result["passed"].values()) else 1


def _ocr_set(args: argparse.Namespace) -> int:
    """The seeded COCO-Text test sample, written once so every engine sees the same photos."""
    from roshni_train import ocr_eval

    items = ocr_eval.build_set(Path(args.cocotext), args.count, args.seed)
    ocr_eval.write_set(items, Path(args.out))
    print(f"{len(items)} photos, {sum(len(i.key) for i in items)} key words, written to {args.out}")
    return 0


def _ocr_eval(args: argparse.Namespace) -> int:
    """PP-OCRv6 on the test sample. Prints recall, precision and time per photo."""
    import cv2

    from roshni_train import ocr, ocr_eval

    models = Path(args.models)
    engine = ocr.PaddleOcr(models / f"{args.det}_det", models / f"{args.rec}_rec", args.threads)
    if args.ascii:
        engine.ascii_only()
    items = ocr_eval.read_set(Path(args.set))
    rows, millis = [], []
    for item in items:
        image = cv2.imread(str(Path(args.images) / item.file))
        if image is None:
            continue
        lines, timing = engine.read(image, args.max_side, args.rotated)
        kept = [line.text for line in lines if line.confidence >= args.min_confidence]
        rows.append(ocr_eval.score(kept, item))
        millis.append(timing["det_ms"] + timing["rec_ms"])
    result = {
        "det": args.det,
        "rec": args.rec,
        "max_side": args.max_side,
        "rotated": args.rotated,
        "ascii": args.ascii,
        "min_confidence": args.min_confidence,
        **ocr_eval.summarise(rows, millis),
    }
    print(json.dumps(result))
    return 0


def _ocr_trim(args: argparse.Namespace) -> int:
    """D-069. Writes <rec>_ascii_rec next to the original, for ocr eval and ocr pack."""
    from roshni_train import ocr

    models = Path(args.models)
    dst = models / f"{args.rec}_ascii_rec"
    classes = ocr.trim_head(models / f"{args.rec}_rec", dst)
    print(f"wrote {dst}, {classes} classes")
    return 0


def _ocr_pack(args: argparse.Namespace) -> int:
    """The app's OCR assets: both models and ocr.json with digests, the ASCII map and settings."""
    import shutil

    import onnxruntime as ort

    from roshni_train import detect, ocr

    models, out = Path(args.models), Path(args.out)
    det, rec = models / f"{args.det}_det", models / f"{args.rec}_rec"
    shutil.copyfile(det / "inference.onnx", out / "ocr_det.onnx")
    shutil.copyfile(rec / "inference.onnx", out / "ocr_rec.onnx")
    classes = int(ort.InferenceSession(str(rec / "inference.onnx")).get_outputs()[0].shape[-1])
    chars = ocr.characters_from(rec / "inference.yml", classes)
    ascii_map = {str(i): c for i, c in enumerate(chars) if i > 0 and ocr.is_printable_ascii(c)}
    meta = {
        "det_file": "ocr_det.onnx",
        "rec_file": "ocr_rec.onnx",
        "det_digest": detect.sha256(out / "ocr_det.onnx"),
        "rec_digest": detect.sha256(out / "ocr_rec.onnx"),
        "model": f"PP-OCRv6 {args.det} detection and {args.rec} recognition, PaddleOCR, "
        "Apache-2.0, official ONNX from huggingface.co/PaddlePaddle. An ascii recogniser "
        "keeps only the blank and printable ASCII columns of the last layer, D-069.",
        "classes": classes,
        "characters": ascii_map,
        "long_side": args.max_side,
        "thresh": ocr.DB_THRESH,
        "box_thresh": ocr.DB_BOX_THRESH,
        "unclip": ocr.DB_UNCLIP,
        "min_confidence": args.min_confidence,
        "note": "Settings chosen on 500 COCO-Text photos, 2026-10-26, see docs/reports.",
    }
    if args.hand:
        # D-102. A second, handwriting recogniser for the lines the first is unsure of.
        hand = Path(args.hand)
        shutil.copyfile(hand / "inference.onnx", out / "ocr_hand.onnx")
        hand_classes = int(
            ort.InferenceSession(str(hand / "inference.onnx")).get_outputs()[0].shape[-1]
        )
        hand_chars = ocr.characters_from(hand / "inference.yml", hand_classes)
        meta |= {
            "hand_file": "ocr_hand.onnx",
            "hand_digest": detect.sha256(out / "ocr_hand.onnx"),
            "hand_model": "PP-OCRv5 en_mobile recognition, PaddleOCR, Apache-2.0, ASCII head.",
            "hand_classes": hand_classes,
            "hand_characters": {
                str(i): c for i, c in enumerate(hand_chars) if i > 0 and ocr.is_printable_ascii(c)
            },
            "hand_below": args.hand_below,
        }
    (out / "ocr.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(
        f"packed {args.det} and {args.rec} into {out}, "
        f"{len(ascii_map)} characters kept of {classes}"
    )
    return 0


def _ocr_score(args: argparse.Namespace) -> int:
    """Scores the app's OcrComparisonTest output, every engine on the same photos."""
    from roshni_train import ocr_eval

    items = {i.file: i for i in ocr_eval.read_set(Path(args.set))}
    rows = json.loads(Path(args.results).read_text(encoding="utf-8"))
    engines = sorted({k for r in rows for k in r if k != "file" and not k.endswith("_ms")})
    for engine in engines:
        scored = [ocr_eval.score(r[engine], items[r["file"]]) for r in rows if r["file"] in items]
        millis = [float(r[f"{engine}_ms"]) for r in rows if r["file"] in items]
        print(json.dumps({"engine": engine, **ocr_eval.summarise(scored, millis)}))
    return 0


def _notes_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """The note finder, D-073."""
    rf, data = "D:/RoshniData/public/rf_pkr_detection", "D:/RoshniData/dataset/note_boxes"
    n = sub.add_parser("notes", help="the note finder, one class YOLO11n, D-073").add_subparsers(
        dest="notes_command", required=True
    )
    ns = n.add_parser("seed", help="the Roboflow photos as a first finder's dataset")
    ns.add_argument("--rf", default=rf)
    ns.add_argument("--out", default="D:/RoshniData/dataset/notes_seed")
    ns.set_defaults(run=_notes_seed)
    nc = n.add_parser("cut", help="box pk_currency and outline every note with SAM")
    nc.add_argument("--manifest", default="D:/RoshniData/notes.csv")
    nc.add_argument("--root", default="D:/RoshniData")
    nc.add_argument("--rf", default=rf)
    nc.add_argument("--seed", default="runs/notes_seed/weights/best.pt")
    nc.add_argument("--out", default="D:/RoshniData/note_cutouts")
    nc.set_defaults(run=_notes_cut)
    nb = n.add_parser("build", help="real photos, negatives and composite scenes")
    nb.add_argument("--cutouts", default="D:/RoshniData/note_cutouts")
    nb.add_argument("--manifest", default="D:/RoshniData/notes.csv")
    nb.add_argument("--root", default="D:/RoshniData")
    nb.add_argument("--rf", default=rf)
    nb.add_argument("--out", default=data)
    nb.add_argument("--train", type=int, default=12000)
    nb.add_argument("--val", type=int, default=1000)
    nb.add_argument("--test", type=int, default=1000)
    nb.set_defaults(run=_notes_build)
    nf = n.add_parser("fresh", help="new test scenes, for rules tuned on the old ones")
    nf.add_argument("--cutouts", default=nb.get_default("cutouts"))
    nf.add_argument("--manifest", default=nb.get_default("manifest"))
    nf.add_argument("--root", default=nb.get_default("root"))
    nf.add_argument("--rf", default=nb.get_default("rf"))
    nf.add_argument("--out", required=True)
    nf.add_argument("--count", type=int, default=1200)
    nf.add_argument("--seed", type=int, required=True)
    nf.set_defaults(run=_notes_fresh)
    nt = n.add_parser("train", help="fine tune YOLO11n on the GPU")
    nt.add_argument("--data", default=f"{data}/data.yaml")
    nt.add_argument("--project", default="runs")
    nt.add_argument("--name", default="note_boxes")
    nt.add_argument("--epochs", type=int, default=60)
    nt.add_argument("--imgsz", type=int, default=320)
    nt.add_argument("--batch", type=int, default=128)
    nt.add_argument("--workers", type=int, default=2)
    nt.set_defaults(run=_notes_train)
    ne = n.add_parser("export", help="Float TFLite and note_boxes.json, Linux only")
    ne.add_argument("--weights", default="runs/note_boxes/weights/best.pt")
    ne.add_argument("--data", default=f"{data}/data.yaml")
    ne.add_argument("--out", default="runs/note_boxes/app")
    ne.add_argument("--imgsz", type=int, default=320)
    ne.set_defaults(run=_notes_export)
    ng = n.add_parser("gate", help="score the whole chain as the app runs it")
    ng.add_argument("--dataset", default=data)
    ng.add_argument("--weights", default="runs/note_boxes/weights/best.pt")
    ng.add_argument("--classifier", default="runs/notes")
    ng.add_argument("--manifest", default="D:/RoshniData/notes.csv")
    ng.add_argument("--root", default="D:/RoshniData")
    ng.add_argument("--min-score", type=float, default=0.6)
    ng.add_argument("--out", default="runs/note_boxes/gate.json")
    ng.set_defaults(run=_notes_gate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="roshni-train")
    parser.add_argument("--version", action="version", version=f"roshni-train {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("manifest", help="dataset manifest checks").add_subparsers(
        dest="manifest_command", required=True
    )
    v = m.add_parser("validate", help="apply the dataset rules")
    v.add_argument("csv")
    v.add_argument(
        "--root", help="directory the paths are relative to, checks that every file exists"
    )
    v.add_argument("--min-per-class", type=int, default=20)
    v.set_defaults(run=_manifest_validate)
    s = m.add_parser("summary", help="counts per split, condition and label")
    s.add_argument("csv")
    s.set_defaults(run=_manifest_summary)
    pr = m.add_parser("prune", help="classes with too few training rows become unknown")
    pr.add_argument("csv")
    pr.add_argument("--min-per-class", type=int, default=40)
    pr.set_defaults(run=_manifest_prune)
    ex = m.add_parser("extend", help="add grouped extra sets to a base left as it is, D-066")
    ex.add_argument("base", help="the manifest to keep, its rows and splits unchanged")
    ex.add_argument("extra", help="extra rows, already grouped and split with manifest group")
    ex.add_argument("--out", required=True)
    ex.add_argument("--labels", help="from,to table, to is a base class, unknown or skip")
    ex.add_argument("--cap", type=int, default=0, help="most rows per source and class, 0 none")
    ex.add_argument("--seed", type=int, default=0)
    ex.set_defaults(run=_manifest_extend)
    g = m.add_parser("group", help="near duplicate groups and a group aware split")
    g.add_argument("csv")
    g.add_argument("--root", required=True, help="directory the paths are relative to")
    g.add_argument("--out", help="write here instead of over the input")
    g.add_argument("--max-distance", type=int, default=12, help="Hamming bits of 256")
    g.add_argument(
        "--session-gap", type=int, default=120, help="seconds between shots of one session, 0 off"
    )
    g.add_argument("--val", type=float, default=0.15)
    g.add_argument("--test", type=float, default=0.0)
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(run=_manifest_group)

    f = sub.add_parser("frames", help="video clips to frames and manifest rows, P4-07")
    f.add_argument("clips", help="folder of mp4 or mov clips named <label>_<condition>_<nn>")
    f.add_argument("--root", required=True, help="dataset directory, frames go under frames/")
    f.add_argument("--manifest", help="manifest to extend, default <root>/manifest.csv")
    f.add_argument("--rate", type=float, default=2.0, help="frames kept per second")
    f.add_argument("--val", type=float, default=0.34, help="share of each label's clips in val")
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(run=_frames)

    vid = sub.add_parser("video", help="plain video to stills, D-075").add_subparsers(
        dest="video_command", required=True
    )
    vs = vid.add_parser("sample", help="sharp, distinct full size frames and contact sheets")
    vs.add_argument("clips", help="folder of clips")
    vs.add_argument("--out", required=True, help="frames go under <out>/<clip>/")
    vs.add_argument("--rate", type=float, default=2.0, help="frames sampled per second")
    vs.add_argument("--blur-share", type=float, default=0.4, help="part of the clip median")
    vs.add_argument("--max-distance", type=int, default=10, help="Hamming bits of 256")
    vs.set_defaults(run=_video_sample)

    i = sub.add_parser("intake", help="public datasets to manifest rows").add_subparsers(
        dest="intake_command", required=True
    )
    fo = i.add_parser("folders", help="one folder per class, P4-08 and P4-12")
    fo.add_argument("dir", help="the public set's class folders, under the dataset root")
    fo.add_argument("--root", required=True, help="dataset directory the paths are relative to")
    fo.add_argument("--source", required=True, help="name of the public set, kept on every row")
    fo.add_argument("--naming", choices=["plain", "currency"], default="plain")
    fo.add_argument("--holdout", help="file of labels to send to the unknown split")
    fo.add_argument("--manifest", help="manifest to extend, default <root>/manifest.csv")
    fo.add_argument(
        "--all-unknown", action="store_true", help="every image is something the model must refuse"
    )
    fo.set_defaults(run=_intake_folders)
    bx = i.add_parser("boxes", help="object boxes cropped to images, VOC or COCO, P4-08")
    bx.add_argument("dir", help="the public set, annotations and photos under it")
    bx.add_argument("--root", required=True, help="dataset directory, crops go under crops/")
    bx.add_argument("--source", required=True, help="name of the public set, kept on every row")
    bx.add_argument("--holdout", help="file of labels to send to the unknown split")
    bx.add_argument(
        "--holdout-count", type=int, default=0, help="hold out this many labels, chosen by seed"
    )
    bx.add_argument("--labels", help="from,to table merging labels or sending them to unknown")
    bx.add_argument("--manifest", help="manifest to extend, default <root>/manifest.csv")
    bx.set_defaults(run=_intake_boxes)
    oi = i.add_parser("openimages", help="Open Images boxes, chosen by table, D-050")
    oi.add_argument("--meta", required=True, help="folder with the box, image and class CSVs")
    oi.add_argument("--table", required=True, help="display_name,to table")
    oi.add_argument("--root", required=True)
    oi.add_argument("--manifest", help="manifest to extend, default <root>/manifest.csv")
    oi.add_argument("--splits", nargs="+", default=["validation", "test"])
    oi.add_argument("--per-class", type=int, default=250)
    oi.add_argument("--person", type=int, default=600)
    oi.add_argument("--other-per-class", type=int, default=30)
    oi.add_argument("--other", type=int, default=5000)
    oi.add_argument("--unknown", type=int, default=60, help="boxes per held back kind")
    oi.add_argument("--workers", type=int, default=16)
    oi.set_defaults(run=_intake_openimages)

    t = sub.add_parser("train", help="transfer learning on the manifest, writes weights and logits")
    t.add_argument("csv")
    t.add_argument(
        "--root", required=True, help="dataset directory the manifest paths are relative to"
    )
    t.add_argument("--out", default="runs/latest")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--learning-rate", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--freeze-epochs", type=int, default=3)
    t.add_argument(
        "--backbone",
        default="mobilenet_v3_small",
        choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"],
    )
    t.add_argument("--backbone-learning-rate", type=float, default=3e-4)
    t.add_argument("--label-smoothing", type=float, default=0.1)
    t.add_argument("--patience", type=int, default=5, help="epochs without gain before stopping")
    t.add_argument("--balanced", action="store_true", help="draw every class equally often")
    t.add_argument(
        "--workers", type=int, default=0, help="loader processes, 0 loads in the main one"
    )
    t.add_argument("--min-per-class", type=int, default=20)
    t.add_argument("--no-pretrained", action="store_true", help="random init, for tests only")
    t.add_argument("--device", help="cuda or cpu, default picks cuda when available")
    t.set_defaults(run=_train)

    x = sub.add_parser("export", help="convert a run's best weights to a LiteRT model, Linux only")
    x.add_argument("run_dir")
    x.add_argument("--out", default="model.tflite")
    x.add_argument(
        "--calibration", help="calibration.json from the calibrate stage, merged into the metadata"
    )
    x.add_argument("--names", help="CSV of id, urdu, transliteration, signed_off for the classes")
    x.set_defaults(run=_export)

    b = sub.add_parser("baseline", help="score a foreign tflite model on our splits, P4-11")
    b.add_argument("model")
    b.add_argument("--labels", required=True, help="one of our class ids per model output")
    b.add_argument("--csv", required=True)
    b.add_argument("--root", required=True)
    b.add_argument("--layout", choices=["nhwc", "nchw"], default="nhwc")
    b.add_argument("--preprocess", choices=["imagenet", "resnet_v2", "unit"], default="resnet_v2")
    b.add_argument("--split", default="test", help="known split to score, test by default")
    b.add_argument("--out", default="baseline_report.json")
    b.set_defaults(run=_baseline)

    nm = sub.add_parser("names", help="draft Urdu names for the classes, P4-01")
    nm.add_argument("csv", help="the manifest the model is trained on")
    nm.add_argument("--out", required=True, help="names CSV, existing rows are kept")
    nm.add_argument(
        "--dictionary",
        default=str(Path(__file__).resolve().parents[2] / "tables" / "urdu_dictionary.csv"),
    )
    nm.set_defaults(run=_names)

    rp = sub.add_parser("report", help="write a run up as markdown for docs/reports")
    rp.add_argument("run_dir")
    rp.add_argument("--out", required=True)
    rp.add_argument("--title", required=True)
    rp.set_defaults(run=_report)

    d = sub.add_parser("detect", help="the Around me detector, YOLO11n").add_subparsers(
        dest="detect_command", required=True
    )
    db = d.add_parser("build", help="one YOLO dataset from COCO, Objects365, Open Images")
    db.add_argument("--table", default="tables/detect_classes.csv")
    db.add_argument("--public", default="D:/RoshniData/public")
    db.add_argument("--out", default="D:/RoshniData/dataset/detect")
    db.add_argument("--skip-openimages", action="store_true")
    db.set_defaults(run=_detect_build)
    dt = d.add_parser("train", help="fine tune YOLO11n on the GPU")
    dt.add_argument("--data", default="D:/RoshniData/dataset/detect/data.yaml")
    dt.add_argument("--project", default="runs")
    dt.add_argument("--epochs", type=int, default=60)
    dt.add_argument("--imgsz", type=int, default=320)
    dt.add_argument("--batch", type=int, default=128)
    dt.add_argument("--optimizer", default="SGD")
    dt.add_argument("--workers", type=int, default=2)
    dt.add_argument("--name", default="detect")
    dt.add_argument("--weights", default="yolo11n.pt", help="the weights to start from")
    dt.add_argument("--lr0", type=float, default=0.01)
    # 0 turns early stopping off. YOLO26n peaked at epoch 1 and was stopped at 16 of 60, 2026-11-10.
    dt.add_argument("--patience", type=int, default=15)
    dt.set_defaults(run=_detect_train)
    ds = d.add_parser("student", help="the 10 class student set for the y26 app, D-097")
    ds.add_argument("--zips", default="..")
    ds.add_argument("--table", default="tables/student_detect.csv")
    ds.add_argument("--map", default="tables/student_classes.csv")
    ds.add_argument("--base", default="D:/RoshniData/dataset/detect")
    ds.add_argument("--home", default="D:/RoshniData/dataset/home/yolo")
    ds.add_argument("--extract", default="D:/RoshniData/public/student")
    ds.add_argument("--out", default="D:/RoshniData/dataset/student")
    ds.add_argument("--home-out", default="D:/RoshniData/dataset/student_home")
    ds.add_argument("--weights", default="runs/home26/weights/last.pt")
    ds.add_argument("--skip-pseudo", action="store_true")
    ds.set_defaults(run=_detect_student)
    d9 = d.add_parser("v9", help="home26 classes plus student and home items, cleaned, D-098")
    d9.add_argument("--zips", default="..")
    d9.add_argument("--table", default="tables/v9_detect.csv")
    d9.add_argument("--map", default="tables/v9_classes.csv")
    d9.add_argument("--base", default="D:/RoshniData/dataset/detect")
    d9.add_argument("--home", default="D:/RoshniData/dataset/home/yolo")
    d9.add_argument("--extract", default="D:/RoshniData/public/student")
    d9.add_argument("--cache", default="D:/RoshniData/cache/v9")
    d9.add_argument("--out", default="D:/RoshniData/dataset/v9")
    d9.add_argument("--weights", default="runs/home26/weights/last.pt")
    d9.add_argument("--skip-pseudo", action="store_true")
    d9.add_argument("--dry-run", action="store_true", help="cache, review list and counts only")
    d9.set_defaults(run=_detect_v9)
    dh = d.add_parser("home", help="the labelled home frames as a YOLO set")
    dh.add_argument("--frames", default="D:/RoshniData/dataset/home/frames")
    dh.add_argument("--table", default="tables/detect_classes.csv")
    dh.add_argument("--out", default="D:/RoshniData/dataset/home/yolo")
    dh.set_defaults(run=_detect_home)
    dm = d.add_parser("mix", help="repeated home frames plus a public sample, hard links")
    dm.add_argument("--home", default="D:/RoshniData/dataset/home/yolo")
    dm.add_argument("--public", default="D:/RoshniData/dataset/detect")
    dm.add_argument("--out", default="D:/RoshniData/dataset/home/mix")
    dm.add_argument("--repeats", type=int, default=40)
    dm.add_argument("--count", type=int, default=20000)
    dm.add_argument("--per-class", type=int, default=300)
    dm.add_argument("--names", help="data.yaml with the class names, default the home set")
    dm.set_defaults(run=_detect_mix)
    dc = d.add_parser("score", help="recall on home frames, the way the app runs the model")
    dc.add_argument("--weights", default="runs/detect/weights/best.pt")
    dc.add_argument("--home", default="D:/RoshniData/dataset/home/yolo")
    dc.add_argument("--table", default="tables/detect_classes.csv")
    dc.add_argument("--split", default="calibrate", choices=["train", "calibrate", "test"])
    dc.add_argument("--imgsz", type=int, default=320)
    dc.add_argument("--input", default="squash", choices=["squash", "pad"])
    dc.add_argument("--cuts", type=float, nargs="+", default=[0.25, 0.4, 0.6])
    dc.add_argument("--nms", type=float, default=0.45)
    dc.add_argument("--cross", type=float, default=None, help="overlap limit across classes")
    dc.add_argument("--out")
    dc.set_defaults(run=_detect_score)
    de = d.add_parser("export", help="Float TFLite, NMS in the app, and the app's objects.json")
    de.add_argument("--weights", default="runs/detect/weights/best.pt")
    de.add_argument("--data", default="D:/RoshniData/dataset/detect/data.yaml")
    de.add_argument("--table", default="tables/detect_classes.csv")
    de.add_argument("--model-text", help="model line for objects.json, default YOLO11n")
    de.add_argument("--current", default="../app/src/main/assets/objects.json")
    de.add_argument("--out", default="runs/detect/app")
    de.add_argument("--imgsz", type=int, default=320)
    de.add_argument("--input", default="squash", choices=["squash", "pad"], help="app input, D-101")
    de.set_defaults(run=_detect_export)
    _notes_parsers(sub)
    o = sub.add_parser("ocr", help="offline OCR, PP-OCRv6 against COCO-Text").add_subparsers(
        dest="ocr_command", required=True
    )
    os_ = o.add_parser("set", help="write the seeded COCO-Text test sample")
    os_.add_argument("--cocotext", default="D:/RoshniData/public/cocotext/cocotext.v2.json")
    os_.add_argument("--count", type=int, default=500)
    os_.add_argument("--seed", type=int, default=0)
    os_.add_argument("--out", default="D:/RoshniData/public/cocotext/ocr_set.json")
    os_.set_defaults(run=_ocr_set)
    oe = o.add_parser("eval", help="score PP-OCRv6 on the sample")
    oe.add_argument("--set", default="D:/RoshniData/public/cocotext/ocr_set.json")
    oe.add_argument("--images", default="D:/RoshniData/public/coco/images/train2017")
    oe.add_argument("--models", default="D:/RoshniData/models/ppocrv6")
    oe.add_argument("--det", default="tiny", choices=["tiny", "small"])
    oe.add_argument("--rec", default="tiny", help="tiny, small, or a trimmed one like small_ascii")
    oe.add_argument("--max-side", type=int, default=960)
    oe.add_argument("--rotated", action="store_true")
    oe.add_argument("--min-confidence", type=float, default=0.0)
    oe.add_argument("--threads", type=int, default=4)
    oe.add_argument("--ascii", action="store_true", help="decode printable ASCII only")
    oe.set_defaults(run=_ocr_eval)
    otr = o.add_parser("trim", help="copy a recogniser keeping only the blank and ASCII outputs")
    otr.add_argument("--models", default="D:/RoshniData/models/ppocrv6")
    otr.add_argument("--rec", default="small", choices=["tiny", "small"])
    otr.set_defaults(run=_ocr_trim)
    op = o.add_parser("pack", help="copy the chosen models and ocr.json into the app's assets")
    op.add_argument("--models", default="D:/RoshniData/models/ppocrv6")
    op.add_argument("--det", default="tiny", choices=["tiny", "small"])
    op.add_argument("--rec", default="small_ascii", help="small with the ASCII head, D-069")
    op.add_argument("--max-side", type=int, default=960)
    op.add_argument("--min-confidence", type=float, default=0.8)
    op.add_argument("--out", default="../app/src/main/assets")
    op.add_argument("--hand", default="", help="a trimmed handwriting recogniser folder, D-102")
    op.add_argument("--hand-below", type=float, default=0.95)
    op.set_defaults(run=_ocr_pack)
    osc = o.add_parser("score", help="score the app's OcrComparisonTest output")
    osc.add_argument("--set", default="D:/RoshniData/public/cocotext/ocr_set.json")
    osc.add_argument("--results", required=True)
    osc.set_defaults(run=_ocr_score)
    c = sub.add_parser("calibrate", help="fit temperature and choose the reject threshold")
    c.add_argument("npz", help="npz with val_logits, val_labels, unknown_logits")
    c.add_argument("--min-unknown-rejected", type=float, default=0.9)
    c.add_argument(
        "--reject-class", default="other", help="trained class that means refuse, if the run has it"
    )
    c.add_argument("--out", default="calibration.json")
    c.set_defaults(run=_calibrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    result: int = args.run(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
