# Setup

The state of the team's build machine, with the command that proves each line. Re-run the commands when something changes and update the table.

Last verified 2026-09-20 on the primary machine, Windows 11 Pro 10.0.26200, Ryzen 7 7800X3D, 15.2 GB RAM.

## Tools

| Tool | Version | Proof | Installed by |
|---|---|---|---|
| Git | 2.55.0.windows.5 | `git --version` | already present |
| JDK | Temurin 21.0.12.1+1 | `java -version` | zip from adoptium.net unpacked to `%LOCALAPPDATA%\Java`. Temurin 17 is also installed under Program Files but is not used, see D-012. |
| Android command line tools | 15859902 | `sdkmanager --version` | zip from dl.google.com, unpacked to `%LOCALAPPDATA%\Android\Sdk\cmdline-tools\latest` |
| Android platform tools, adb | 37.0.1 | `adb version` | sdkmanager |
| Android platform | android-36 and android-37.0 | `sdkmanager --list_installed` | sdkmanager |
| Android build tools | 36.0.0 | `sdkmanager --list_installed` | sdkmanager |
| Android emulator | 37.1.11 | `emulator -version` | sdkmanager |
| System image | android-36, google_apis, x86_64 | `sdkmanager --list_installed` | sdkmanager |
| AVD | roshni_api36, Pixel 6a profile | `avdmanager list avd` | avdmanager |
| Hardware acceleration | WHPX, usable | `emulator -accel-check` | Windows feature, already on |
| uv | 0.12.13 | `uv --version` | already present |
| Python | CPython 3.12.14 managed by uv | `uv python list --only-installed` | already present |
| PyTorch | 2.13.0+cu130, torchvision 0.28.0+cu130 | `uv run python -c "import torch; print(torch.cuda.is_available())"` in training | `uv sync --group train`, about 3 GB, 2026-09-20 |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB, driver 610.74, compute capability 12.0 | `nvidia-smi` | present |
| WSL | 2.7.14 with Ubuntu 26.04.1, root only, uv installed, training synced into /root/roshni-venv with the train and export groups | `wsl -d Ubuntu -u root -- bash -lc 'cd /mnt/d/Code/HCI/training && uv run roshni-train --version'` | `wsl --install` elevated, reboot, `wsl --install -d Ubuntu`, 2026-09-20 |
| pre-commit | 4.6.2 | `pre-commit --version` | `uv tool install pre-commit` |
| GitHub CLI | 2.100.0 | `gh --version` | winget, GitHub.cli |
| Gradle | 9.7.1 through the wrapper | `./gradlew --version` | P1-01 |
| Kotlin | 2.4.20 through AGP built in Kotlin | build output | P1-01 |
| Node | 24.19.0 | `node --version` | already present, not used by this project |

## Not installed, by choice

| Item | Reason |
|---|---|
| Android Studio | 1.5 GB. The team uses VS Code. The command line tools, Gradle wrapper and emulator cover building, installing and debugging. |

## Environment variables

Set at user level with `setx`. Open a new terminal before they take effect.

| Variable | Value |
|---|---|
| JAVA_HOME | `C:\Users\USMAN\AppData\Local\Java\jdk-21.0.12.1+1` |
| ANDROID_HOME | `C:\Users\USMAN\AppData\Local\Android\Sdk` |
| PATH additions | `%ANDROID_HOME%\platform-tools`, `%ANDROID_HOME%\cmdline-tools\latest\bin`, `%ANDROID_HOME%\emulator`, `%JAVA_HOME%\bin` |

## Emulator

Start headless. `emulator -avd roshni_api36 -no-window -no-audio -no-boot-anim -gpu swiftshader_indirect`

Start with a window. `emulator -avd roshni_api36`

Boot to `sys.boot_completed=1` took 58 seconds on 2026-09-20. It runs Android 16.

The emulator is for build checks and unit level UI tests only. Camera, TTS voices and haptics on the emulator do not predict device behaviour. Every spike and every sprint smoke test runs on the physical phone.

## Physical device

Recorded 2026-09-20, backlog P0-05.

| Item | Value |
|---|---|
| Phone | Samsung Galaxy A21s, SM-A217F, serial R58N80J5GEX |
| Android | 12, API 31, One UI 4.1, build SP1A.210812.016.A217FXXSCDXE2 |
| Hardware | Exynos 850, 4 GB RAM, 52 GB storage with 15 GB free |
| Cameras | Back, front, plus two more back sensors reported |
| Vibrator | Present |
| TTS engines | Samsung TTS 3.2.00.17, the shipped default, no Urdu. Google TTS 20260817.01, has Urdu once its voice data is installed. |
| Default TTS engine | Switched to Google over adb on 2026-09-20, `settings put secure tts_default_synth com.google.android.tts` |
| Urdu voice data | Installed by hand on 2026-09-20 through Google TTS, Install voice data, Urdu (Pakistan), over wifi. Needed once. Synthesis works offline afterwards. |
| TalkBack | Samsung TalkBack 13.5.02.3. Enable over adb with `settings put secure enabled_accessibility_services com.samsung.android.accessibility.talkback/com.samsung.android.marvin.talkback.TalkBackService` and `settings put secure accessibility_enabled 1`. Disable with `settings delete secure enabled_accessibility_services`. |
| Phone language | en-GB. Cannot be changed over adb without root. Set to Urdu by hand in Settings if TalkBack's own words should be Urdu. |
| USB | Drops off adb now and then. Re-plug and re-run. |

Setup for any new phone. Set Google as the TTS engine, install Urdu (Pakistan) voice data once over wifi, then the phone can be offline for good.

## Outstanding

| Item | State |
|---|---|
| Remote | Private repository github.com/COMPUTATION-NOT-FOUND/HCI, pushed by the project lead on 2026-09-20. gh is still not logged in on this machine, so CI results are read in the browser. |
| Physical device record | Done 2026-09-20, see above. |
| Teammate machines | This file covers one machine. Each teammate runs the proof commands and adds a row if their versions differ. |
| Export under WSL | Done. `wsl -d Ubuntu -u root -- bash -lc 'cd /mnt/d/Code/HCI/training && uv run roshni-train export <run dir> --out <file>.tflite'`. First export of the synthetic run gave a 6.2 MB float32 model within 7e-6 of PyTorch. |
