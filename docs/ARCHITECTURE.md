# Roshni architecture

## 1. Module split

**`core/`** is pure Kotlin with no Android code, so its tests run in seconds without an emulator.

| Package | What it holds |
|---|---|
| `core/quality/` | `FrameQuality` (brightness at least 40, sharpness at least 6, contrast at least 12) and `Hotspot` glare detection. |
| `core/aim/` | `AimingMonitor`, `SubjectCheck` (texture in the centre of the frame) and `SwayDetector`. |
| `core/tier/` | `TierPolicy`, which maps calibrated probabilities to `HIGH`, `MEDIUM` and `LOW`, and `HapticCue`. |
| `core/expiry/`, `core/read/` | `ExpiryDateParser`, `DateVote`, `ReadingFusion`, `DocumentChunker` (blocks of up to 12 words) and `Summary` (an extractive summary of up to 20 words). |
| `core/text/` | `OcrCorrector` (look alike swaps, frequency based splits, one edit lookup), `Abbreviations` and `SpokenDigits` (Pakistani CNIC 5-7-1, mobile 4-3-4, currency kept as is). |
| `core/phrase/`, `core/urdu/` | The fixed catalogue of Urdu phrases, each up to 8 words, and the number speller (*sau*, *hazar*, *lakh*). |

**`app/`** is the Android app, built with Jetpack Compose.

| Package | What it holds |
|---|---|
| `ui/` | `KeyMapping` (the `VolumePress` state machine), `CancelPress`, `TapPolicy`, `AppController` and the high contrast screens. |
| `camera/` | `CameraXFrameSource` (`ImageAnalysis`, 1280x960 RGBA, latest frame only). |
| `flow/` | `CaptureFlow` (torch on in the dark, search and gather over several frames, settle guard), `AimingController` and `SwaySensor`. |
| `modes/` | `NoteHandler`, `ExploreHandler`, `ProductHandler`, `ExpiryHandler` and `ReadHandler`. |
| `recognise/`, `text/` | LiteRT and ONNX Runtime wrappers that check each model's SHA-256 before loading, plus the ML Kit fallback. |
| `haptic/`, `speech/` | The `Haptics` engine with four routes, and `TtsSpeaker` with the offline Urdu voice `ur-pk-x-cfn-local`. |
| `log/`, `testing/` | The Room SQLite logger, which stores only IDs and timings, and the opt in Expert Testing Mode. |

A mode appears only when its model and metadata are in `app/src/main/assets` and pass the digest check.

## 2. From physical keys to actions

1. **Key interception in `MainActivity`.** Only `KEYCODE_VOLUME_DOWN` (`STEP`) and `KEYCODE_VOLUME_UP` (`CAPTURE`) are taken, and only while the app is in the foreground. Power and system keys pass through.
2. **Action on release (`VolumePress`).** Nothing happens on key down.
   - Release under 500 ms. `Short(STEP)` moves through `controlsFor(screen)`, or to `NextPart` inside chunked text, with `modeSignature(index + 1)` ticks. `Short(CAPTURE)` runs the focused control or `mainActionFor(screen)`, or `RepeatPart` inside chunked text.
   - Hold of 500 ms or more. Changes `AudioManager.STREAM_MUSIC` with a repeat that speeds up from 300 ms to 80 ms. Volume Down only lowers the level while it is above 1 (`level > 1`), so speech can not be muted.
   - Both keys together. `Both` runs `goHome()`. It leaves a chunked page or returns to `Home`, and never closes the app.
3. **Cancel from any input (`CancelPress`).** Two taps or two Volume Up presses within 700 ms while a scan is running cancel it. A 700 ms lockout follows.
4. **Touch and TalkBack (`TapPolicy`).** With TalkBack off, the first tap speaks the control and arms it for 10 s, or for the system accessibility timeout if that is longer. The second tap runs it. With TalkBack touch exploration on, taps run directly, so the TalkBack double tap is not doubled.
