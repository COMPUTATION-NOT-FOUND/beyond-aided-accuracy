# Threat model

The threat surface is a phone, not a server. Two sections. Boundaries, then a register of threats at each boundary. A mitigation row with no test is open, not mitigated. Accepted means we considered the threat and chose not to handle it, with the reason in the row.

Split trigger. This file splits into two when the register passes about thirty rows or when someone other than the project lead owns it.

## Section 1, boundaries

### B1, camera

Frames cross from the camera hardware into app memory when the user activates a mode. Direction is inward only. What is validated there is frame quality, blur, glare and empty frame, before any recognition runs. Frames are held in memory for the duration of one recognition and released. Nothing is written to disk on the default path. Frame retention for debugging is an explicit opt in setting, off by default, and does not exist until P6-02.

### B2, accessibility service

Not present. The plain app has no AccessibilityService. If Spike C, P1-13, forces one, this boundary is where the accessibility button or shortcut event crosses into the app to start a capture, and nothing else. The service would read no screen content and act on no other app. The declared capabilities in the service configuration would be checked by a test. Until then this boundary carries no threats because it does not exist.

### B3, on device storage

What crosses. Session log rows with IDs, tiers and timestamps, preferences, and in study builds the trial, task and participant ID fields. What never crosses. Recognised text, class names as free text, image bytes, or anything identifying a participant. Backups and device transfer are disabled for every domain, see app/src/main/res/xml. The Room schema is defined in P6-01 and reviewed against this paragraph.

### B4, bundled model and data files

The recognition models, the Urdu phrase clips and the product lookup table ship inside the APK as assets. Direction is inward at load time. They can be replaced by anyone who repackages the APK. Integrity is checked by hash at load in P6-04. A mismatch disables that feature and speaks a not available phrase. Until P6-04 this is open.

### B5, network

Closed. The app declares no INTERNET permission and no network state permission. A unit test on the merged manifest, T-001, fails if a dependency or a change adds one. This is what makes the privacy claim a fact rather than a promise. No component may add a network call. Any dependency that requires one is rejected.

## Section 2, threat register

| ID | Boundary | Threat | Mitigation | Where | Test | Backlog | Status |
|---|---|---|---|---|---|---|---|
| T1 | B1 | A captured frame is written to disk on the default path and later recovered from the device | CameraX in memory callback, ImageProxy closed after packing, no file API in the capture path. | app/src/main/kotlin/pk/roshni/camera | none automated, by construction, E-09 device check inspects app storage after a session | P2-07 | open until the E-09 check is run |
| T2 | B1 | A frame containing a bystander is retained | Frames are not retained by default. Retention is opt in, local only, with delete all. | app, settings | P6-02 tests | P6-02 | open |
| T3 | B1 | A poor frame produces a confident wrong answer | Quality checks run before recognition and stop the flow with guidance | core quality, CaptureFlow | T-010, T-012 | P2-08 | mitigated, thresholds provisional until Spike B |
| T4 | B2 | Not applicable. No service exists. | none | none | none | P1-13 | accepted, no service in the plain app. Revisit if Spike C changes the design. |
| T5 | B3 | Session log leaks what the user looked at | Log holds IDs, tiers and timestamps only. No free text, no image reference. | app/src/main/kotlin/pk/roshni/log | T-013 | P6-01, P6-03 | mitigated |
| T6 | B3 | Logcat carries recognised text or image data into a shared bug report | Log statements never include recognised text or bytes | app, all modules | T-013 checks the log path, T-012 checks flow logs carry names only | P6-03 | mitigated for the flow and log paths, re-check when recognisers land |
| T7 | B3 | Cloud backup or device transfer copies the session log off the phone | allowBackup false, data extraction rules and full backup content exclude every domain | app/src/main/AndroidManifest.xml, res/xml | none yet, Android Lint checks the attributes exist | P1-01 | open until a test reads the merged manifest for the rules |
| T8 | B3 | A participant ID in a study build is linked to a person | IDs are random. The mapping from ID to person lives on paper outside the repository and the phone. | study procedure | procedural | E-05 | accepted, the mapping must exist somewhere for the study to run, and paper outside the device is the smallest exposure |
| T9 | B4 | A repackaged APK swaps the currency model so it speaks wrong denominations | SHA-256 of the model file checked against its metadata at load, mode absent on mismatch | app/src/main/kotlin/pk/roshni/recognise/LiteRtRecogniser.kt | T-022 tamperedDigestRefusesToLoad on the phone | P6-04 | mitigated |
| T10 | B4 | The product lookup table is edited to speak a wrong or offensive Urdu name | The class list lives in the same metadata file as the digest, so editing it means editing the digest, which the check refuses. Note names are derived from class ids, not looked up. | LiteRtRecogniser.readMetadata | T-022 | P6-04 | mitigated for notes, product names arrive with P4-01 and inherit the same file |
| T11 | B4 | A backbone with an unclear licence ships in the APK | Every model and weight file has a row in THIRD_PARTY_LICENSES.md, and every training set a row in DATASETS.md, each with its own licence | THIRD_PARTY_LICENSES.md, DATASETS.md | licence check in CI covers code, weights are checked by hand | P3-04 | open |
| T12 | B5 | A dependency adds INTERNET to the merged manifest | Merged manifest test | app/src/test, ManifestPermissionsTest | T-001 | P1-08 | mitigated |
| T13 | B5 | A future contributor adds a cloud fallback | The no network rule is stated in the README, and T-001 fails the build | README.md, T-001 | T-001 | P1-08 | mitigated |
| T14 | B5 | The Urdu TTS engine downloads a voice over the network from another app | Confirmed. Google TTS needs one download of Urdu (Pakistan) voice data, done by the person setting up the phone, then works offline. Roshni itself never touches the network. The download is a documented setup step in docs/SETUP.md and the app speaks nothing until the voice exists. | docs/SETUP.md, TtsSpeaker isReady | T-008 not ready without an offline Urdu voice | P1-11 | accepted, the download happens once in Google's app before Roshni runs, and clips remain the fallback if that is unacceptable for a deployment |
| T15 | B5 | ML Kit's telemetry uploader sends usage metrics to Google, per its terms | The uploader ships, it cannot be excluded without a crash, but the app has no INTERNET or ACCESS_NETWORK_STATE permission because the manifest strips both with tools:node remove. The process cannot open a socket. Images and text never leave the device under any reading of the terms. | app/src/main/AndroidManifest.xml, app/build.gradle.kts | T-001 fails if either permission returns to the merged manifest | P5-01 | mitigated for our process. Accepted residual, Play Services could in theory relay metrics from its own process, not verified either way. |
