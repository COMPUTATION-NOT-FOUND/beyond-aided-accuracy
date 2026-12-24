# Third party licences

This file lists the libraries in the APK and the models bundled in `app/src/main/assets/`, each with its licence. The data behind the models is in [DATASETS.md](DATASETS.md). The licence of Roshni's own code and docs, and the notices that third party licences require, are in [NOTICE](NOTICE).

Two build checks keep this list honest. `licensee` in `app/build.gradle.kts` fails the build if a library outside the allow list reaches the APK. `scripts/check_python_licences.py` does the same for the training environment.

## 1. Libraries in the APK

| Component | Version | Licence | Note |
|---|---|---|---|
| Kotlin standard library, kotlinx-coroutines | 2.4.20, 1.11.0 | Apache-2.0 | |
| AndroidX Compose, Activity, Room | BOM 2026.09.00, 1.13.0, 2.8.5 | Apache-2.0 | UI and the local SQLite log |
| AndroidX CameraX (core, camera2, lifecycle, view) | 1.6.2 | Apache-2.0, with BSD-3-Clause parts | camera frames |
| Google LiteRT (`com.google.ai.edge.litert`) | 2.2.0 | Apache-2.0 | runs the TFLite models. The Play Core delivery libraries it pulls in are excluded |
| Microsoft ONNX Runtime Android | 1.30.0 | MIT | runs the PaddleOCR models |
| Google ML Kit Text Recognition | 16.0.1 | ML Kit Terms of Service, proprietary | Latin OCR fallback. Linking is allowed by the section 7 permission in NOTICE |
| Google Play services base, basement, tasks, ODML image | 18.5.0, 18.4.0, 18.2.0, 1.0.0-beta1 | Android SDK License Agreement, proprietary | pulled in by ML Kit |
| Google datatransport (`transport-backend-cct` and related) | 2.3.3 | Apache-2.0 | ML Kit's metrics uploader. It can not reach the network, because the app has no `INTERNET` permission |

Test and build tools such as JUnit (EPL-1.0), Robolectric (MIT), Gradle, ktlint and detekt never reach the APK.

## 2. Models and data files in `app/src/main/assets/`

All weights here are for **research use**. The reasons are in the `objects.tflite` row.

| File | What it is | Licence | Note |
|---|---|---|---|
| `objects.tflite`, `objects.json` | Ultralytics YOLO26n, 108 classes, retrained by us from `yolo26n.pt` | **AGPL-3.0** | Ultralytics licenses weights trained from its checkpoints under AGPL-3.0, so the app source stays public under the same licence. The training data includes Objects365, which allows non commercial research use only. A closed source or commercial release would need another detector, or an Ultralytics enterprise licence, and retraining without Objects365. |
| `everyday.tflite`, `everyday.json` | torchvision MobileNetV3 Large, fine tuned on Dollar Street | BSD-3-Clause for the backbone | Dollar Street images are CC BY 4.0 by Gapminder, annotations CC0 1.0 by Humans in the Loop. No images are bundled. |
| `ocr_det.onnx`, `ocr_rec.onnx` | PaddleOCR PP-OCRv6 tiny detection and small recognition | Apache-2.0 | notice in NOTICE |
| `ocr_hand.onnx` | PaddleOCR PP-OCRv5 en_mobile recognition | Apache-2.0 | handwriting fallback, notice in NOTICE |
| `ocr.json` | digests and settings for the OCR models | AGPL-3.0, ours | |
| `words.txt` | OCR correction word list from Hermit Dave's FrequencyWords, plus 134 words of ours | **CC BY-SA 4.0** | changes stay under CC BY-SA 4.0, notice in NOTICE |
| `notes.tflite`, `notes.json` | torchvision MobileNetV3 Large, fine tuned on PKR banknotes | BSD-3-Clause for the backbone | trained on the CC0 Kaggle note set, see DATASETS.md section 3. No images are bundled. |

`app/src/androidTest/assets/coffee.jpg` is the scikit-image coffee sample (CC0). It is used by instrumented tests only and never ships.
