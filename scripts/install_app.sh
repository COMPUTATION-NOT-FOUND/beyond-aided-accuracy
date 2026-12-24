#!/bin/bash
# Build the debug app with whatever models are in assets and install it on the phone.
# Run from Git Bash. The phone must be plugged in, unlocked and authorised for USB debugging.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export JAVA_HOME="${JAVA_HOME:-/c/Users/USMAN/AppData/Local/Java/jdk-21.0.12.1+1}"
export ANDROID_HOME="${ANDROID_HOME:-$LOCALAPPDATA/Android/Sdk}"
ADB="$ANDROID_HOME/platform-tools/adb"
cd "$REPO"
echo "== models in assets"
ls app/src/main/assets 2> /dev/null || echo "none, the app will show Expiry and Read only"
echo "== build"
./gradlew -q assembleDebug
echo "== install"
"$ADB" logcat -c
"$ADB" install -r app/build/outputs/apk/debug/app-debug.apk
"$ADB" shell pm grant pk.roshni android.permission.CAMERA
"$ADB" shell am start -n pk.roshni/.MainActivity > /dev/null
echo "== which models loaded"
sleep 4
"$ADB" logcat -d -s LiteRtRecogniser:* | tail -5
