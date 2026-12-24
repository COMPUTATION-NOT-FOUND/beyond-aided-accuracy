# training

Python pipeline for the on device recognisers. Track B.

Setup. `cd training && uv sync --group train`. That installs Python 3.12, CUDA torch on Windows, CPU torch on Linux, OpenCV for video and the Kaggle CLI. Export needs Linux, so it runs under WSL with `--group export` as well, D-018.

Checks. `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, `uv run pytest`.

Datasets live outside the repository, under one dataset root such as `D:/RoshniData`. The manifest at `<root>/manifest.csv` is the only thing the pipeline reads. Every path in it is relative to the root.

## From clips and public sets to a model on the phone

1. Film. One clip per item per condition, 20 to 30 seconds, slow movement, no faces. Name it `<label>_<condition>_<nn>.mp4`, for example `pkr_5000_front_worn_01.mp4` or `shan_biryani_front_02.mp4`. Things the model must refuse are `unknown_<what>_<nn>.mp4`. Conditions are normal, dark, blur, glare, partial, folded, worn, and the shoot words clean, dirty and lowlight. D-036.
2. Frames. `uv run roshni-train frames <clips folder> --root <root>`. Two frames a second, the clip is the group, splits dealt by clip. It warns when a label has fewer than three clips.
3. Public sets. Put your own `kaggle.json` in `~/.kaggle`, never in the repository, then `bash scripts/fetch_public.sh`. Add a set with `uv run roshni-train intake folders <root>/public/<set> --root <root> --source <set name>`, with `--naming currency` for folders like `500_front` and `--holdout <file>` for labels kept back as unknowns. Record each set's licence before you download it. The sets behind the shipped models are listed in [DATASETS.md](../DATASETS.md).
4. Groups and splits. `uv run roshni-train manifest group <root>/manifest.csv --root <root>`. Near copies share a group, no group spans two splits, D-040. Then `manifest validate` and `manifest summary`.
5. Train. `uv run roshni-train train <root>/manifest.csv --root <root> --out runs/<name> --backbone mobilenet_v3_large`. The report has the confusion matrix, accuracy per source and, for notes, accuracy on the value alone.
6. Calibrate. `uv run roshni-train calibrate runs/<name>/logits.npz --out runs/<name>/calibration.json`. Known accuracy and unknown rejection are two numbers, never one. The high cut for plain speech is reported when the data earns it.
7. Export under WSL. `uv run roshni-train export runs/<name> --out <model>.tflite --calibration runs/<name>/calibration.json --names tables/<name>_names.csv`. Copy the tflite and json into `app/src/main/assets` as `notes`, `products` or `everyday`. The app checks the digest at load.
8. Compare. `uv run roshni-train baseline <foreign>.tflite --labels <txt> --csv <root>/manifest.csv --root <root>` scores a model we did not train on the same splits, D-041.

## Meeting day, the whole run

Proven end to end on synthetic clips on 2026-10-02: frames, grouping, GPU training, calibration, WSL export and packaging into the app.

Before. The lead's `kaggle.json` in `C:\Users\USMAN\.kaggle`. Clips copied to `D:\RoshniData\clips`. Phone plugged in, unlocked, USB debugging allowed. From Git Bash in the repository root:

```bash
export ROSHNI_DATA=/d/RoshniData
cd training

# 1. Data in. Clips, then the public sets.
bash scripts/fetch_public.sh
uv run roshni-train frames $ROSHNI_DATA/clips --root $ROSHNI_DATA
uv run roshni-train intake boxes $ROSHNI_DATA/public/dollar_street --root $ROSHNI_DATA --source dollar_street --holdout-count 15 --manifest $ROSHNI_DATA/everyday.csv
uv run roshni-train intake folders $ROSHNI_DATA/public/<note set> --root $ROSHNI_DATA --source <note set> --naming currency
uv run roshni-train intake folders $ROSHNI_DATA/public/dollar_street --root $ROSHNI_DATA --source dollar_street --all-unknown

# 2. Groups and splits for both manifests.
uv run roshni-train manifest group $ROSHNI_DATA/manifest.csv --root $ROSHNI_DATA
uv run roshni-train manifest group $ROSHNI_DATA/everyday.csv --root $ROSHNI_DATA
cd ..

# 3. Models into the app, then the app onto the phone.
bash training/scripts/build_model.sh notes /d/RoshniData/manifest.csv --backbone efficientnet_b0 --balanced
bash training/scripts/build_model.sh everyday /d/RoshniData/everyday.csv --backbone mobilenet_v3_large --balanced
bash scripts/install_app.sh
```

The note manifest is `manifest.csv`, our clips plus the public note set, with Dollar Street photos as the things to refuse. The everyday manifest is `everyday.csv`, Dollar Street crops. Box intake holds 15 classes back as unknowns, chosen by seed and listed in `dollar_street_holdout.txt` under the dataset root, so calibration has real things to refuse. The person class is never held back. If calibration finds no threshold that refuses 90 percent of unknowns, the build stops and the model does not ship. That is the safety rule working, not a bug.

## Training the note model again

The shipped `notes.tflite` was trained on the Pakistani Currency Notes Image dataset on Kaggle (CC0, see [DATASETS.md](../DATASETS.md)), with Dollar Street photos as things to refuse. To train again, download the Kaggle set, add your own note photos in folders named like `500_front` and `500_back` if you have them, then run steps 1 to 7 above with `--naming currency`, or the `build_model.sh notes` line in the run above. The app reads its cuts from `notes.json`, which the calibration step writes. The shipped model speaks a plain answer only at 0.92 or above.
