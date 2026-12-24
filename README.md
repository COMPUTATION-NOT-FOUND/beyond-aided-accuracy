# Roshni

Roshni is an offline Android app for blind and low vision Urdu speakers in Pakistan. Point the camera, press a volume key, and hear a short answer in Urdu, with vibration patterns that say how sure the app is. Every model runs on the phone. The app has no network permission at all.

This repository is the artifact for the paper:

> **Beyond Aided Accuracy: Decoupling Independence and Perception in an Offline Urdu Assistive Vision Pilot**
> Muhammad Hamza Arif, Muhammad Usman and Sagar Lekhraj, IBA Karachi, 2026.

## What it does

| Mode | Model on the phone | How it answers |
|---|---|---|
| **Around Me** | YOLO26n detector, 108 classes, 320 px letterbox input. MobileNetV3 everyday classifier, 56 classes | Names objects by direction (left, ahead, right, or all) with rough distance bands in Urdu. |
| **Expiry Date** | PP-OCRv6 over several frames, with the rule based `ExpiryDateParser` and `DateVote` | Tells the expiry date apart from the manufacture date. Leaves an unclear day and month unguessed. Needs two frames to agree. |
| **Read Text** | PP-OCRv6, with PP-OCRv5 as the handwriting fallback, and `OcrCorrector` | Votes on words across frames, mends misreads with a word list of about 30,000 words, reads in chunks of 12 words, and gives a summary of up to 20 words first. |
| **Banknote** | MobileNetV3 classifier, 14 classes, 7 PKR notes front and back | Says the value only above 0.92 calibrated confidence, with no hedged answer. Warns when two notes are in view. |

### Controls without the screen

- **Volume Down, short press under 500 ms.** Moves to the next control, or to the next chunk while reading. A count of ticks and an Urdu label say where you are.
- **Volume Up, short press under 500 ms.** Runs the control in focus or starts a scan. While reading, it repeats the chunk.
- **Hold either key 500 ms or more.** Changes the media volume, faster the longer you hold. It stops above level 1, so speech can never be muted.
- **Both volume keys.** Goes back to Home, or leaves a chunked page. The app never closes.
- **Double press within 700 ms while scanning.** Cancels the scan, then ignores keys for 700 ms.
- **Touch and TalkBack.** With TalkBack off, the first tap speaks a control and the second tap within 10 s runs it. With TalkBack on, taps go straight through, so TalkBack's own double tap works as usual.
- **Vibration.** Four routes cover phones with weak motors. Patterns differ by count and length: capture 200 ms, a beat of 120 ms each second while searching, a sure answer 900 ms, an unsure answer two pulses of 250 ms.

## Privacy by design

- `INTERNET`, `ACCESS_NETWORK_STATE` and background sync permissions are removed with `tools:node="remove"` in `app/src/main/AndroidManifest.xml`.
- `ManifestPermissionsTest` fails the build if any library brings a network permission back.
- Camera frames stay in memory. The local Room log keeps only random session IDs, mode names, quality flags and timings. It never stores images or recognised text. The one exception is the opt in Expert Testing Mode, which a researcher turns on for consented study sessions. It saves frames and model outputs on the phone for manual export, and is off by default.
- Every bundled `.tflite` and `.onnx` file is checked against its SHA-256 at load. A file that fails the check does not load, and its mode does not appear. See [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Repository layout

```text
roshni/
├── app/                     Android app (Kotlin, Jetpack Compose, CameraX, LiteRT, ONNX Runtime)
│   └── src/main/assets/     on device models, their metadata, and the OCR word list
├── core/                    pure Kotlin logic (Urdu phrases, OCR correction, date parsing, chunking, frame quality)
├── training/                Python pipeline for training, calibration, manifest checks and export
├── study/forms/             blank study forms (questionnaire, session sheet, printed sample cards)
├── scripts/                 build, install and Python licence check helpers
├── docs/                    architecture, setup and threat model
├── LICENSE                  GNU AGPL-3.0 text
├── NOTICE                   copyright, which licence covers what, required notices
├── THIRD_PARTY_LICENSES.md  every library and bundled model with its licence
├── DATASETS.md              every dataset behind the weights, with owner, link and licence
└── CITATION.cff             how to cite this work
```

Comments in the code cite IDs such as D-070 or P6-04. They point to the team's internal decision log and backlog, which are not published. Each comment says enough on its own to follow the code.

## Quick start

**You need** JDK 21, the Android SDK (`compileSdk 37`, `minSdk 26`) and an Android phone or emulator (`arm64-v8a` or `x86_64`). Full steps are in [docs/SETUP.md](docs/SETUP.md). Urdu speech needs the Google TTS Urdu (Pakistan) voice, downloaded once in the phone's settings.

```bash
# Pure Kotlin unit tests, fast, no emulator needed
./gradlew :core:test

# Android unit tests, including ManifestPermissionsTest
./gradlew :app:testDebugUnitTest

# Build the debug APK
./gradlew :app:assembleDebug

# Check the licences of the Android runtime libraries
./gradlew :app:licenseeRelease
```

## Known limits

- **Banknotes.** The paper's model covers the 7 circulating PKR notes (Rs 10, 20, 50, 100, 500, 1000, 5000). It does not cover the Rs 75 commemorative note, coins, or the redesigned notes approved in 2026. Foreign notes may confuse it.
- **Objects and text.** The vocabulary is fixed, 108 object classes and 56 everyday classes. OCR reads printed Latin text only. There is no on device Urdu Nastaliq OCR.
- **Not a mobility aid.** Roshni may say a person is ahead, but it is not built or tested for walking or avoiding obstacles.
- **Study scope.** The Karachi lab pilot (n = 5, Redmi Note 15 Pro, indoor light) tested the controls, the Urdu wording and acceptance. It did not measure recognition accuracy in everyday life.

## Study data

No participant data is in this repository. That means no recordings, no completed forms, no session logs and no participant IDs. `study/forms/` holds blank forms only. Frames saved by Testing Mode during the consented study sessions stayed on the study phone and are not published.

## Datasets and licences

The full list, with links and the use of each set, is in [DATASETS.md](DATASETS.md). No dataset images are stored here or in the APK.

| Dataset | Licence | Used for |
|---|---|---|
| COCO 2017 | annotations CC BY 4.0, images under Flickr terms | object detector |
| Objects365 v2 | non commercial research use only | object detector |
| Open Images V7 | annotations CC BY 4.0, images CC BY 2.0 | object detector |
| 13 Roboflow Universe sets (backpack, bottle, calculator, charger, ID card, laptop, medicine, notebook, phone, plate, pot, stationery, wallet) | 12 CC BY 4.0, 1 Public Domain | object detector |
| Team's own home video frames | the authors', not released | object detector |
| Dollar Street (Gapminder images, Humans in the Loop boxes) | images CC BY 4.0, annotations CC0 1.0 | everyday classifier, and things for the banknote classifier to refuse |
| FrequencyWords by Hermit Dave | CC BY-SA 4.0 | OCR word list |
| Pakistani Currency Notes Image dataset (Kaggle, Muhammad Ammar Abid) | CC0 Public Domain | banknote classifier |

## Licence

| Part | Licence |
|---|---|
| Source code | **GNU AGPL-3.0**, see [LICENSE](LICENSE). The authors add a section 7 permission to link Google ML Kit, see [NOTICE](NOTICE). |
| Docs, logo and blank study forms | **CC BY 4.0** |
| Model weights | **research use**. `objects.tflite` is AGPL-3.0 because Ultralytics licenses weights trained from its checkpoints that way, and it was trained partly on Objects365, which allows non commercial research use only. Other files keep their upstream licences, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). |

The AGPL-3.0 was chosen because the bundled Ultralytics detector requires it. A closed source or store release would need another detector and retraining without Objects365.

If you own a dataset listed here and want something changed, please open an issue.

## Citation

```bibtex
@inproceedings{arif2026roshni,
  title     = {Beyond Aided Accuracy: Decoupling Independence and Perception in an Offline Urdu Assistive Vision Pilot},
  author    = {Arif, Muhammad Hamza and Usman, Muhammad and Lekhraj, Sagar},
  year      = {2026}
}
```

See also [CITATION.cff](CITATION.cff).
