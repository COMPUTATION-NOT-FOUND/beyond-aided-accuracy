package pk.roshni

import android.Manifest
import android.app.DownloadManager
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.media.AudioManager
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.SystemClock
import android.provider.DocumentsContract
import android.provider.Settings
import android.util.Log
import android.view.KeyEvent
import android.view.PixelCopy
import android.view.accessibility.AccessibilityManager
import androidx.activity.ComponentActivity
import androidx.activity.addCallback
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.graphics.createBitmap
import androidx.core.graphics.scale
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import pk.roshni.camera.CameraXFrameSource
import pk.roshni.core.aim.AimingMonitor
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.core.quality.FrameQuality
import pk.roshni.core.text.Lexicon
import pk.roshni.core.text.OcrCorrector
import pk.roshni.flow.AimingController
import pk.roshni.flow.CaptureFlow
import pk.roshni.flow.ModeHandler
import pk.roshni.flow.SwaySensor
import pk.roshni.haptic.Haptics
import pk.roshni.log.Condition
import pk.roshni.log.DeviceProbe
import pk.roshni.log.EventKind
import pk.roshni.log.RoshniDatabase
import pk.roshni.log.SessionLogger
import pk.roshni.log.StudyCsv
import pk.roshni.log.StudyLogger
import pk.roshni.log.StudyMirror
import pk.roshni.modes.ExpiryHandler
import pk.roshni.modes.ExploreHandler
import pk.roshni.modes.NoteHandler
import pk.roshni.modes.ProductHandler
import pk.roshni.modes.ReadHandler
import pk.roshni.recognise.Detector
import pk.roshni.recognise.LiteRtDetector
import pk.roshni.recognise.LiteRtRecogniser
import pk.roshni.recognise.Recogniser
import pk.roshni.speech.CaptioningSpeaker
import pk.roshni.speech.Speaker
import pk.roshni.speech.TtsSpeaker
import pk.roshni.testing.RecordingDetector
import pk.roshni.testing.RecordingRecogniser
import pk.roshni.testing.TestRecorder
import pk.roshni.text.MlKitTextSource
import pk.roshni.text.PaddleTextSource
import pk.roshni.text.TextSource
import pk.roshni.ui.AppController
import pk.roshni.ui.Caption
import pk.roshni.ui.KeyMapping
import pk.roshni.ui.Preferences
import pk.roshni.ui.RoshniApp
import pk.roshni.ui.Screen
import pk.roshni.ui.TestingHooks
import pk.roshni.ui.VolumeKeyActions
import pk.roshni.ui.VolumeKeys
import pk.roshni.ui.tapWindowMs
import java.io.File

/**
 * Asks for the camera, starts the speaker and the models, and hands the screens to
 * AppController, Listens to the volume keys so nothing has to be found on the
 * screen. Handlers are registered here as their recognisers ship.
 */
@Suppress("TooManyFunctions") // The one place every part is wired together.
class MainActivity : ComponentActivity() {
    private lateinit var speaker: TtsSpeaker
    private lateinit var haptics: Haptics
    private lateinit var camera: CameraXFrameSource
    private lateinit var flow: CaptureFlow
    private lateinit var aiming: AimingController
    private lateinit var study: StudyLogger
    private lateinit var controller: AppController
    private var studyLine by mutableStateOf<String?>(null)
    private lateinit var voice: Speaker
    private var modelsReady by mutableStateOf(false)
    private lateinit var database: RoshniDatabase
    private val testingDir by lazy { File(filesDir, TESTING_DIR) }

    /**
     * A side to side sweep of the phone means the user is searching, so the frame
     * check listens afresh. Runs on the sensor thread. Does nothing until the models are in.
     */
    private val sway by lazy {
        SwaySensor(this) {
            if (::aiming.isInitialized && aiming.searching()) recorder.action("search", "sway")
        }
    }

    private val recorder by lazy {
        val probe = DeviceProbe(this)
        TestRecorder(
            testingDir,
            lifecycleScope,
            vibrationOn = { haptics.enabled },
            device = probe,
            phone = { probe.phone(haptics) },
            overlay = ::keepScreen,
            onStored = ::mirrorSoon,
        ).also { it.restore() }
    }

    /** The copy of the testing data in Download, a folder per participant. */
    private val mirror by lazy {
        StudyMirror(
            testingDir,
            StudyMirror.storeFor(this, StudyMirror.folderName(packageName)),
            getSharedPreferences(MIRROR_FILE, MODE_PRIVATE),
        )
    }

    /** Brings the copy up to date in the background. A failure is logged and tried again next time. */
    private fun mirrorSoon() {
        lifecycleScope.launch {
            try {
                mirror.sync()
            } catch (error: CancellationException) {
                throw error
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                Log.w(TAG, "testing data not copied", error)
            }
        }
    }

    /** Opens the shared folder in the phone's file app. False when no app can show it. */
    private fun openDataFolder(): Boolean {
        val path = "primary:${Environment.DIRECTORY_DOWNLOADS}/${StudyMirror.folderName(packageName)}"
        val folder = DocumentsContract.buildDocumentUri(DOCUMENTS, path)
        val ways =
            listOf(
                Intent(Intent.ACTION_VIEW).setDataAndType(folder, DocumentsContract.Document.MIME_TYPE_DIR),
                Intent(DownloadManager.ACTION_VIEW_DOWNLOADS),
            )
        return ways.any { way ->
            try {
                startActivity(way)
                true
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                Log.w(TAG, "no app for ${way.action}", error)
                false
            }
        }
    }

    /**
     * A half size picture of the screen a moment after an answer, once the caption
     * shows. The camera preview is a TextureView, so the copy includes it. Any failure is
     * only logged,
     */
    private fun keepScreen(file: File) {
        val view = window.decorView
        view.postDelayed({
            try {
                if (isDestroyed || view.width == 0 || view.height == 0) return@postDelayed
                val full = createBitmap(view.width, view.height)
                PixelCopy.request(window, full, { result ->
                    if (result == PixelCopy.SUCCESS) saveScreen(full, file) else full.recycle()
                }, Handler(mainLooper))
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                Log.w(TAG, "screen picture failed", error)
            }
        }, OVERLAY_DELAY_MS)
    }

    private fun saveScreen(
        full: Bitmap,
        file: File,
    ) {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val small = full.scale(full.width / 2, full.height / 2)
                file.parentFile?.mkdirs()
                file.outputStream().use { small.compress(Bitmap.CompressFormat.JPEG, OVERLAY_QUALITY, it) }
                if (small !== full) small.recycle()
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                Log.w(TAG, "screen picture not saved", error)
            } finally {
                full.recycle()
            }
        }
    }

    private val askCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            controller.cameraAllowed = granted
            if (granted) lifecycleScope.launch { startCamera() } else controller.cameraFailed()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        haptics = Haptics(this)
        camera = CameraXFrameSource(this, this)
        // The spoken language is set before the voice starts, so its first words are in it.
        Spoken.language = Preferences(getSharedPreferences(Preferences.FILE, MODE_PRIVATE)).language
        speaker = TtsSpeaker(this) { ready -> if (ready) voice.speak(Phrase.READY) }
        voice =
            CaptioningSpeaker(speaker) { phrase, args ->
                // A caption or a log row must never stop the words from being spoken.
                try {
                    val caption = Caption.of(phrase, args)
                    if (::controller.isInitialized) controller.caption = caption
                    recorder.action("say", "${phrase.name}: ${caption.urdu}")
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: Exception,
                ) {
                    Log.w(TAG, "caption failed for ${phrase.name}", error)
                }
            }
        val quality = FrameQuality()
        database = RoshniDatabase.open(this)
        val logger = SessionLogger(database.triggers(), lifecycleScope)
        study =
            wireStudy(
                StudyLogger.fromIntent(intent, database.events(), lifecycleScope, logger.sessionId, DeviceProbe(this)),
            )
        setContent {
            MaterialTheme {
                if (modelsReady) {
                    RoshniApp(
                        controller = controller,
                        preview = { CameraPreview(camera) },
                        studyLine = studyLine,
                        testingLine = if (controller.settings.testing) recorder.statusLine() else null,
                        onStudyMark = {
                            study.markTrial()
                            studyLine = study.statusLine()
                        },
                    )
                } else {
                    Box(Modifier.fillMaxSize().background(Color.Black))
                }
            }
        }
        // Reading, checking and compiling four models took seconds on the main thread and
        // froze the app when a study block started, They load in the background and
        // the screens appear once they are ready.
        lifecycleScope.launch {
            val loaded = withContext(Dispatchers.Default) { handlers }
            build(loaded, quality, logger)
            modelsReady = true
            requestCamera()
            warmUp.start()
        }
    }

    private fun build(
        loaded: List<ModeHandler>,
        quality: FrameQuality,
        logger: SessionLogger,
    ) {
        flow = CaptureFlow(camera, quality, voice, haptics, loaded, CaptureFlow.Listener.all(logger, recorder))
        aiming = AimingController(camera, quality, voice, haptics, AimingMonitor())
        controller =
            AppController(
                scope = lifecycleScope,
                voice = voice,
                haptics = haptics,
                flow = flow,
                aiming = aiming,
                study = study,
                explore = loaded.filterIsInstance<ExploreHandler>().firstOrNull(),
                page = loaded.filterIsInstance<ReadHandler>().firstOrNull(),
                preferences = Preferences(getSharedPreferences(Preferences.FILE, MODE_PRIVATE)),
                talkBack = { getSystemService(AccessibilityManager::class.java)?.isTouchExplorationEnabled == true },
                tapWindowMs = { tapWindowMs(this) },
                ready = { warmUp.join() },
                applySpeed = { speaker.setRate(it) },
                openPhoneSettings = {
                    startActivity(
                        Intent(
                            Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                            Uri.fromParts("package", packageName, null),
                        ),
                    )
                },
                retryCamera = { requestCamera() },
                clock = SystemClock::elapsedRealtime,
                onTesting = { on ->
                    val was = recorder.enabled
                    recorder.enabled = on
                    if (on || was) mirrorSoon()
                },
                exportTesting = ::exportTesting,
                openData = ::openDataFolder,
                hooks =
                    TestingHooks(
                        onAction = recorder::action,
                        onParticipant = {
                            recorder.participant = it
                            if (recorder.enabled) mirrorSoon()
                        },
                        onAimCheck = { aiming.subjectCheck = it },
                        onGlare = {
                            aiming.glareWarning = it
                            flow.glareWarning = it
                        },
                        onCancel = recorder::cancelled,
                    ),
            )
        onBackPressedDispatcher.addCallback(this) { if (!controller.back()) finish() }
    }

    private val keys by lazy {
        VolumeKeys(
            Handler(mainLooper),
            getSystemService(AudioManager::class.java),
            VolumeKeyActions(
                short = { if (modelsReady) controller.key(it) },
                both = { if (modelsReady) controller.goHome() },
                holdEnded = { if (!voice.isSpeaking) voice.speak(Phrase.VOLUME_SET) },
            ),
        )
    }

    /** Audio only switch, vibration and speech events, and the crash record. */
    private fun wireStudy(logger: StudyLogger): StudyLogger {
        haptics.enabled = logger.condition == Condition.AUDIO_HAPTIC
        // Final plan 5.1, condition A speaks the status that condition B vibrates. Condition A
        // is the study's audio only launch, or testing mode with vibration off,
        val audioOnlyStudy = logger.inStudy && logger.condition == Condition.AUDIO_ONLY
        haptics.onHeldBack = { name ->
            if (name in SPOKEN_STATUS && (audioOnlyStudy || recorder.enabled)) voice.speak(Phrase.STATUS_LOOKING)
        }
        haptics.onPlay = { name ->
            logger.record(EventKind.VIBRATION, detail = name)
            recorder.action("vibration", name)
        }
        speaker.onProgress = { phrase, started ->
            logger.record(if (started) EventKind.SPEECH_START else EventKind.SPEECH_END, detail = phrase.name)
            recorder.action(if (started) "speech_start" else "speech_end", phrase.name)
        }
        // Set once for the process. Setting it on every create chained the handlers,
        // and each one held on to an old activity.
        crashLogger = logger
        val crashDir = File(testingDir, "crashes")
        if (!crashHandlerSet) {
            crashHandlerSet = true
            val crash = Thread.getDefaultUncaughtExceptionHandler()
            Thread.setDefaultUncaughtExceptionHandler { thread, error ->
                runCatching { TestRecorder.trace(crashDir, "crash", error) }
                runCatching { crashLogger?.recordCrash(error) }
                crash?.uncaughtException(thread, error)
            }
        }
        studyLine = logger.statusLine()
        return logger
    }

    /**
     * A short press of volume down steps, of volume up acts. Both go
     * Home, Holding one changes the volume, Everything else passes through.
     */
    override fun onKeyDown(
        keyCode: Int,
        event: KeyEvent,
    ): Boolean {
        val action = KeyMapping.actionFor(keyCode) ?: return super.onKeyDown(keyCode, event)
        if (event.repeatCount == 0) keys.down(action)
        return true
    }

    override fun onKeyUp(
        keyCode: Int,
        event: KeyEvent,
    ): Boolean {
        val action = KeyMapping.actionFor(keyCode) ?: return super.onKeyUp(keyCode, event)
        keys.up(action)
        return true
    }

    /** Aiming starts paused. AppController resumes it only on camera screens. */
    private suspend fun startCamera() {
        if (!camera.start()) {
            controller.cameraFailed()
            return
        }
        if (flow.availableModes.isNotEmpty()) {
            aiming.start()
            if (controller.screen !is Screen.Camera) aiming.pause()
        }
    }

    /**
     * One blank inference through each model and ML Kit at launch, off the main
     * thread, so the first real press does not pay the one time setup. A press that comes
     * before it finishes waits for it, so a model is never used from two threads at once.
     */
    private val warmUp by lazy {
        lifecycleScope.launch(Dispatchers.Default) {
            // A failed warm up only costs the first press some time. It must not close the app.
            try {
                val blank = RgbaFrame(WARM_SIZE, WARM_SIZE, ByteArray(WARM_SIZE * WARM_SIZE * RGBA))
                val started = System.nanoTime()
                listOfNotNull(notes, products, everyday).forEach { it.recognise(blank) }
                objects?.detect(blank)
                // PP-OCRv6 warms at the real size and runs its recogniser once.
                when (val source = textSource) {
                    is PaddleTextSource -> source.warmUp()
                    else -> source.read(blank)
                }
                Log.i(TAG, "warm up ${(System.nanoTime() - started) / NANOS_PER_MS} ms")
            } catch (error: CancellationException) {
                throw error
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                Log.e(TAG, "warm up failed", error)
            }
        }
    }

    private fun requestCamera() {
        val granted =
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            controller.cameraAllowed = true
            lifecycleScope.launch { startCamera() }
        } else {
            askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onPause() {
        keys.reset()
        sway.stop()
        if (modelsReady) aiming.stop()
        if (recorder.enabled) mirrorSoon()
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        sway.start()
        if (!modelsReady) return
        if (controller.cameraAllowed &&
            controller.screen is Screen.Camera &&
            flow.availableModes.isNotEmpty()
        ) {
            aiming.start()
        }
    }

    /**
     * PP-OCRv6 when its models are in assets and pass their digests, ML Kit otherwise,
     * plan of 2026-10-26. Lazy, because assets are not ready while the activity is built.
     */
    private val textSource: TextSource by lazy {
        PaddleTextSource.load(assets)?.also { Log.i(TAG, "text by PP-OCRv6") }
            ?: MlKitTextSource().also { Log.i(TAG, "text by ML Kit") }
    }

    /** Mends misread words before Read mode speaks them. Empty when words.txt is missing. */
    private val corrector: OcrCorrector by lazy {
        val lexicon =
            runCatching { assets.open("words.txt").bufferedReader().useLines(Lexicon::parse) }
                .onFailure { Log.w(TAG, "no word list, OCR words not mended", it) }
                .getOrDefault(Lexicon.EMPTY)
        OcrCorrector(lexicon)
    }

    // Every model is wrapped so testing mode can see its answers. Off, the wrappers only pass through.
    private val notes: Recogniser? by lazy {
        LiteRtRecogniser.load(assets, NOTES_MODEL)?.let { RecordingRecogniser(it, NOTES_MODEL, recorder) }
    }
    private val products: Recogniser? by lazy {
        LiteRtRecogniser.load(assets, PRODUCTS_MODEL)?.let { RecordingRecogniser(it, PRODUCTS_MODEL, recorder) }
    }
    private val everyday: Recogniser? by lazy {
        LiteRtRecogniser.load(assets, EVERYDAY_MODEL)?.let { RecordingRecogniser(it, EVERYDAY_MODEL, recorder) }
    }
    private val objects: Detector? by lazy {
        LiteRtDetector.load(assets, OBJECTS_MODEL)?.let { RecordingDetector(it, recorder) }
    }

    // Absent from assets until it passes its gates, and Note mode then reads one note as before.
    private val noteBoxes: Detector? by lazy {
        LiteRtDetector.load(assets, NOTE_BOXES_MODEL)?.let { RecordingDetector(it, recorder, NOTE_BOXES_MODEL) }
    }

    /**
     * Writes both log tables beside the testing data, then brings the shared folder
     * fully up to date. Nothing is cleared, the phone keeps its own copy. Returns the photo count.
     */
    private suspend fun exportTesting(): Int {
        withContext(Dispatchers.IO) {
            val log = File(testingDir, "log").apply { mkdirs() }
            File(log, "events.csv").writeText(StudyCsv.events(database.events().all()))
            File(log, "triggers.csv").writeText(StudyCsv.triggers(database.triggers().all()))
        }
        return mirror.sync(verify = true)
    }

    /** Product mode needs the branded model, the everyday model, or both, Used inside Explore, */
    private val productHandler: ProductHandler? by lazy {
        if (products != null || everyday != null) ProductHandler(products, everyday) else null
    }

    /** Around me, Also names the product in product and date, */
    private val exploreHandler: ExploreHandler? by lazy { objects?.let { ExploreHandler(it, productHandler) } }

    /**
     * Recognisers that have shipped. A mode exists only when its model and calibrated
     * metadata are in assets and pass the digest check. Product mode needs the branded
     * model, the everyday model, or both, With the detector, Explore
     * takes its place and asks the product models about crops. Find arrives with its flow.
     */
    private val handlers: List<ModeHandler> by lazy {
        listOfNotNull(
            notes?.let { NoteHandler(it, noteBoxes) },
            exploreHandler ?: productHandler,
            ExpiryHandler(
                textSource,
                namer =
                    exploreHandler?.let { explore ->
                        { frame -> explore.productName(frame) }
                    },
            ),
            ReadHandler(textSource, correct = { corrector.correct(it) }),
        )
    }

    override fun onDestroy() {
        camera.close()
        speaker.shutdown()
        // Only close what loaded, a lazy touched here would load a model just to close it.
        if (modelsReady) closeModelsWhenIdle()
        super.onDestroy()
    }

    /**
     * Closing a model while it still runs a photo on another thread crashes in
     * native code, where no catch can help. The close waits, off the main thread, for the
     * warm up and any capture to end, for a few seconds at most.
     */
    private fun closeModelsWhenIdle() {
        val busy = listOfNotNull(warmUp, controller.running)
        val closing =
            listOf<() -> Unit>(
                { notes?.close() },
                { products?.close() },
                { everyday?.close() },
                { objects?.close() },
                { noteBoxes?.close() },
                {
                    when (val source = textSource) {
                        is PaddleTextSource -> source.close()
                        is MlKitTextSource -> source.close()
                    }
                },
            )
        Thread {
            runBlocking { withTimeoutOrNull(CLOSE_WAIT_MS) { busy.forEach { it.join() } } }
            closing.forEach { close -> runCatching(close).onFailure { Log.w(TAG, "close failed", it) } }
        }.start()
    }

    private companion object {
        const val TAG = "MainActivity"
        const val TESTING_DIR = "testing"
        const val MIRROR_FILE = "study_mirror"
        const val DOCUMENTS = "com.android.externalstorage.documents"
        val SPOKEN_STATUS = setOf("CAPTURE")
        const val WARM_SIZE = 224
        const val RGBA = 4
        const val NANOS_PER_MS = 1_000_000L
        const val OVERLAY_DELAY_MS = 400L
        const val OVERLAY_QUALITY = 80
        const val CLOSE_WAIT_MS = 5_000L

        @Volatile
        var crashHandlerSet = false

        @Volatile
        var crashLogger: StudyLogger? = null
        const val NOTES_MODEL = "notes"
        const val PRODUCTS_MODEL = "products"
        const val EVERYDAY_MODEL = "everyday"
        const val OBJECTS_MODEL = "objects"
        const val NOTE_BOXES_MODEL = "note_boxes"
    }
}

/**
 * A new preview view for each camera screen, attached as it is made and let go as it
 * leaves. COMPATIBLE is a TextureView, which keeps drawing when the Expert panel
 * resizes it and follows the rounded clip. Sharing one SurfaceView went black.
 */
@Composable
private fun CameraPreview(camera: CameraXFrameSource) {
    AndroidView(
        factory = { context ->
            PreviewView(context).apply {
                scaleType = PreviewView.ScaleType.FIT_CENTER
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                camera.attachPreview(surfaceProvider)
            }
        },
        onRelease = { view -> camera.detachPreview(view.surfaceProvider) },
        modifier = Modifier.fillMaxSize(),
    )
}
