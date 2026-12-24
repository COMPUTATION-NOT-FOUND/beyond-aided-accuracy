plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.compose.compiler)
    alias(libs.plugins.ktlint)
    alias(libs.plugins.detekt)
    alias(libs.plugins.licensee)
    alias(libs.plugins.ksp)
    alias(libs.plugins.room)
}

// Treat all Kotlin compiler warnings as errors.
kotlin {
    compilerOptions.allWarningsAsErrors.set(true)
}

android {
    namespace = "pk.roshni"
    compileSdk = 37

    defaultConfig {
        applicationId = "pk.roshni"
        minSdk = 26
        targetSdk = 37
        versionCode = 1
        versionName = "0.1.0"
        manifestPlaceholders["appLabel"] = "@string/app_name"
        // A side build for trying a new model: -Proshni.side=y26 installs as pk.roshni.y26,
        // labelled Roshni y26, next to the normal app, so the old app stays for rollback.
        providers.gradleProperty("roshni.side").orNull?.let { side ->
            applicationIdSuffix = ".$side"
            versionNameSuffix = "-$side"
            manifestPlaceholders["appLabel"] = "Roshni $side"
        }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        // The Galaxy A21s is arm64 and roshni_api36 is x86_64. Dropping the two 32 bit ABIs
        // takes about 80 MB of native code out of the APK, mostly ONNX Runtime, 2026-10-26.
        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    lint {
        warningsAsErrors = true
        abortOnError = true
        checkDependencies = true
    }

    testOptions {
        unitTests.isIncludeAndroidResources = true
        unitTests.all { test ->
            // Robolectric 4.17 reaches into jdk.internal.access under SDK 37.
            // robolectric/robolectric issue 11434, checked 2026-09-20.
            test.jvmArgs("--add-opens=java.base/jdk.internal.access=ALL-UNNAMED")
        }
    }
}

room {
    // Schema files are committed so migrations can be reviewed. Threat model B3.
    schemaDirectory("$projectDir/schemas")
}

detekt {
    buildUponDefaultConfig = true
    config.setFrom(rootProject.file("config/detekt/detekt.yml"))
}

dependencies {
    implementation(project(":core"))
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.camera.core)
    implementation(libs.androidx.camera.camera2)
    implementation(libs.androidx.camera.lifecycle)
    implementation(libs.androidx.camera.view)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.androidx.room.runtime)
    // ML Kit brings a telemetry uploader, transport-backend-cct, which is the only thing
    // in it that asks for INTERNET. It cannot be excluded, ML Kit crashes at client
    // creation without it, tested on a Galaxy A21s 2026-09-20. The manifest strips the
    // permission instead, so the uploader has no socket to use. Threat T15.
    implementation(libs.mlkit.text.recognition)
    // LiteRT 2.2 also references the Play Core delivery libraries for downloading models
    // through the Play Store. Roshni bundles its models and never downloads, so those
    // are excluded. Their Play Core terms are not accepted. Verified on the phone by
    // the LiteRtRecogniserTest instrumented suite.
    implementation(libs.litert) {
        exclude(group = "com.google.android.play")
    }
    // PP-OCRv6 text reading, Apache-2.0 models, through ONNX Runtime, MIT, 2026-10-26.
    // Replaces ML Kit when its models are in assets. ML Kit stays as the fallback.
    implementation(libs.onnxruntime.android)
    ksp(libs.androidx.room.compiler)

    testImplementation(libs.junit)
    testImplementation(libs.robolectric)
    testImplementation(libs.androidx.test.core)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.kotlin.reflect)
    testImplementation(libs.androidx.compose.ui.test.junit4)
    debugImplementation(libs.androidx.compose.ui.test.manifest)

    androidTestImplementation(libs.androidx.test.ext.junit)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.kotlinx.coroutines.test)
}

licensee {
    // Allowed runtime APK licenses. See THIRD_PARTY_LICENSES.md for model and dataset terms.
    // Allowed ids that no dependency uses yet are not a problem, so no warning for them.
    unusedAction(app.cash.licensee.UnusedAction.IGNORE)
    allow("Apache-2.0")
    allow("MIT")
    allow("BSD-2-Clause")
    allow("BSD-3-Clause")
    allow("ISC")
    // Google ML Kit Latin OCR fallback (proprietary terms; INTERNET permission stripped in manifest).
    // The telemetry uploader is excluded above and the app has no INTERNET permission.
    allowUrl("https://developers.google.com/ml-kit/terms")
    // Play Services support libraries that ML Kit requires, under the Android SDK terms.
    // Same acceptance. play-services-base, play-services-basement, play-services-tasks, odml image.
    allowUrl("https://developer.android.com/studio/terms.html")
}
