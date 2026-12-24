package pk.roshni.ui

import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import pk.roshni.core.detect.Detection
import pk.roshni.core.detect.DistanceBand
import pk.roshni.core.phrase.Phrase
import pk.roshni.flow.AimingController
import pk.roshni.flow.CaptureFlow
import pk.roshni.haptic.Haptics
import pk.roshni.log.EventKind
import pk.roshni.log.StudyLogger
import pk.roshni.modes.ExploreHandler
import pk.roshni.modes.ExploreTarget
import pk.roshni.modes.PageReader
import pk.roshni.speech.Speaker

/** Where the user is. the board designs of 2026-10-24. */
sealed interface Screen {
    data object Home : Screen

    /** First launch only. Who uses the app, */
    data object Welcome : Screen

    data class Camera(
        val mode: Mode,
    ) : Screen

    data object Settings : Screen

    data object HowItWorks : Screen

    data object CameraError : Screen
}

/** Things on a screen that can be pressed, stepped to with volume down and named aloud. */
sealed interface Control {
    val label: Phrase

    data class OpenMode(
        val mode: Mode,
    ) : Control {
        override val label get() = mode.label
    }

    data class PickProfile(
        val profile: Profile,
    ) : Control {
        override val label get() = profile.label
    }

    data class Target(
        val target: ExploreTarget,
    ) : Control {
        override val label
            get() =
                when (target) {
                    ExploreTarget.LEFT -> Phrase.TARGET_LEFT
                    ExploreTarget.AHEAD -> Phrase.TARGET_AHEAD
                    ExploreTarget.RIGHT -> Phrase.TARGET_RIGHT
                    ExploreTarget.ALL -> Phrase.TARGET_ALL
                }
    }

    data class Capture(
        val mode: Mode,
    ) : Control {
        override val label get() = mode.label
    }

    data object OpenRead : Control {
        override val label = Phrase.READ_MENU
    }

    data object OpenSettings : Control {
        override val label = Phrase.SETTINGS
    }

    data object OpenHowItWorks : Control {
        override val label = Phrase.HOW_IT_WORKS
    }

    data object CycleProfile : Control {
        override val label = Phrase.PROFILE
    }

    /** Switches the spoken language between Urdu and English. */
    data object CycleLanguage : Control {
        override val label = Phrase.LANGUAGE
    }

    data object ToggleContrast : Control {
        override val label = Phrase.CONTRAST_ON
    }

    data object ReadAloud : Control {
        override val label = Phrase.READ_AGAIN
    }

    data object CycleSpeed : Control {
        override val label = Phrase.VOICE_SPEED
    }

    data object ToggleVibration : Control {
        override val label = Phrase.VIBRATION_ON
    }

    /** Plays the next vibration route and keeps it, for phones that felt nothing. */
    data object TestVibration : Control {
        override val label = Phrase.VIBRATION_TEST
    }

    /** Expert profile only. */
    data object ToggleTesting : Control {
        override val label = Phrase.TESTING_ON
    }

    /** Brings the shared folder up to date, then opens it. The name is from */
    data object ExportTesting : Control {
        override val label = Phrase.TESTING_EXPORT
    }

    /** Expert profile only. Steps back one participant, so P01 is one press from P02. */
    data object PreviousParticipant : Control {
        override val label = Phrase.TESTING_PARTICIPANT_BACK
    }

    /** Expert profile only. Picks whose folder the testing data goes to. */
    data object CycleParticipant : Control {
        override val label = Phrase.TESTING_PARTICIPANT_LABEL
    }

    /** One soft tick when something comes into the frame. On by default. */
    data object ToggleAimCheck : Control {
        override val label = Phrase.AIM_CHECK_ON
    }

    /** Shine warnings, only when a real hotspot may cost the answer. On by default. */
    data object ToggleGlare : Control {
        override val label = Phrase.GLARE_ON
    }

    /** Inside a page of several parts. Nothing here looks at the camera but [NewPhoto]. */
    data object NextPart : Control {
        override val label = Phrase.NEXT_PART
    }

    data object RepeatPart : Control {
        override val label = Phrase.READ_AGAIN
    }

    data object NewPhoto : Control {
        override val label = Phrase.NEW_PHOTO
    }

    data object TryAgain : Control {
        override val label = Phrase.TRY_AGAIN
    }

    data object PhoneSettings : Control {
        override val label = Phrase.OPEN_PHONE_SETTINGS
    }
}

/**
 * Everything the screens can do, in one place, so every path behaves the same
 * whether it starts from a tap, TalkBack or a volume key.
 *
 * For the blind profile a tap says the button's name first and acts on the second
 * tap, unless TalkBack is on. Other profiles act on one tap,
 * Volume down steps to the next control on the screen and says it. Volume up acts on
 * the stepped control, or on the screen's main action when nothing is stepped.
 * Opening a screen says its name. Captures run one at a time, the Explore target is
 * set just before, and the boxes come back for the overlays.
 *
 * Inside a page of several parts, volume down is the next part and volume up says the
 * part again, both from memory. Both keys leave the page and stay on the Read screen.
 */
@Suppress("TooManyFunctions") // One entry point per kind of input.
class AppController(
    private val scope: CoroutineScope,
    private val voice: Speaker,
    private val haptics: Haptics,
    private val flow: CaptureFlow,
    private val aiming: AimingController,
    private val study: StudyLogger,
    private val explore: ExploreHandler?,
    val preferences: Preferences,
    private val talkBack: () -> Boolean,
    private val ready: suspend () -> Unit,
    private val applySpeed: (Float) -> Unit,
    private val openPhoneSettings: () -> Unit,
    private val retryCamera: () -> Unit,
    private val clock: () -> Long,
    private val onTesting: (Boolean) -> Unit = {},
    private val exportTesting: suspend () -> Int = { 0 },
    private val openData: () -> Boolean = { false },
    page: PageReader? = null,
    tapWindowMs: () -> Long = { TapPolicy.DEFAULT_WINDOW_MS },
    hooks: TestingHooks = TestingHooks(),
) {
    /** Every step the user takes, by name, for the testing action log. */
    private val onAction = hooks.onAction
    private val onCancel = hooks.onCancel

    /** False until the camera permission is granted. Camera screens show the error instead. */
    var cameraAllowed by mutableStateOf(true)

    var screen by mutableStateOf<Screen>(if (preferences.profileChosen) Screen.Home else Screen.Welcome)
        private set
    var focus by mutableStateOf<Control?>(null)
        private set
    var caption by mutableStateOf<Caption?>(null)
    var busy by mutableStateOf(false)
        private set
    private var capturing: Job? = null

    /** The capture still running, if any, so models are closed only after it ends. */
    val running: Job? get() = capturing
    var boxes by mutableStateOf<List<Detection>>(emptyList())
        private set
    var chosen by mutableStateOf<Detection?>(null)
        private set

    private val pages =
        PageControls(page) { answer ->
            haptics.cue(answer.tier.cue)
            voice.speak(answer.phrase, answer.args)
            focus = null
        }

    /** True while the listener is inside a page of more than one part. */
    val reading: Boolean get() = pages.reading

    /** Profile, voice speed, vibration and contrast, */
    val settings = LiveSettings(preferences, haptics, study.inStudy, applySpeed, onTesting, hooks)
    val profile: Profile get() = settings.profile
    val speed: VoiceSpeed get() = settings.speed
    val vibration: Boolean get() = settings.vibration
    val highContrast: Boolean get() = settings.highContrast

    /** The last few captures, newest first, for the expert view. Names and times only. */
    val log = mutableStateListOf<String>()

    val modes: List<Mode> get() = flow.availableModes
    val hasExplore: Boolean get() = explore != null

    private val taps = TapPolicy(tapWindowMs)
    private val cancelPress = CancelPress()
    private var cancelling = false
    private var cancelledAt: Long? = null

    init {
        explore?.onDetections = { all, picked ->
            boxes = all
            chosen = picked
        }
    }

    /** The controls on the current screen, in the order volume down visits them. */
    val controls: List<Control> get() = controlsFor(screen, modes, profile == Profile.EXPERT, reading)

    /** A tap on a control. Blind profile says it first and acts on the second tap, */
    fun press(control: Control) {
        if (busy) return whileBusy()
        if (justCancelled()) return
        onAction("tap", control.toString())
        val actNow = talkBack() || profile != Profile.BLIND
        when (taps.onTap(control, actNow, clock())) {
            TapAction.ANNOUNCE -> announce(control, EventKind.MODE_TAP)
            TapAction.CAPTURE -> act(control)
        }
    }

    /** A long press says how to use the mode this control belongs to, */
    fun help(control: Control) {
        if (busy) return
        val mode =
            when (control) {
                is Control.OpenMode -> control.mode
                is Control.Capture -> control.mode
                is Control.Target -> Mode.EXPLORE
                Control.NextPart, Control.RepeatPart, Control.NewPhoto -> Mode.READ
                else -> null
            } ?: return
        study.record(EventKind.HELP, mode)
        voice.speak(mode.help)
    }

    /** Volume down steps to the next control. Volume up acts on it, or on the screen's main action. */
    fun key(action: KeyAction) {
        if (busy) {
            if (action == KeyAction.CAPTURE) whileBusy()
            return
        }
        if (justCancelled()) return
        onAction("key", action.name)
        val list = controls
        when (action) {
            KeyAction.STEP -> {
                if (reading) return act(Control.NextPart)
                if (list.isEmpty()) return
                val index = (list.indexOf(focus) + 1) % list.size
                haptics.modeSignature(index + 1)
                announce(list[index], EventKind.MODE_STEP)
            }
            KeyAction.CAPTURE -> (focus ?: mainActionFor(screen, list))?.let(::act)
        }
    }

    /**
     * A tap or volume up while a capture runs. Nothing else is done with it, but
     * two of them close together stop the capture. With nothing running there is nothing
     * to cancel, so this is never reached.
     */
    fun whileBusy() {
        if (!busy || cancelling) return
        if (!cancelPress.press(clock())) return
        cancelling = true
        cancelledAt = clock()
        onAction("cancel", screen.toString())
        capturing?.cancel()
        voice.stop()
        voice.speak(Phrase.CANCELLED)
        onCancel()
    }

    /** A third press that lands just after a cancel must not start the capture again. */
    private fun justCancelled(): Boolean {
        val at = cancelledAt ?: return false
        return clock() - at < CancelPress.WINDOW_MS
    }

    /** Both volume keys, Never leaves the app, so a slip cannot drop a blind user out of it. */
    fun goHome() {
        onAction("both_keys", screen.toString())
        if (reading) {
            pages.close()
            focus = null
            voice.speak(Phrase.READ_ENTERED)
            return
        }
        when (homeKeyFor(screen)) {
            HomeKey.SAY_HOME -> voice.speak(Phrase.SCREEN_HOME)
            HomeKey.BACK -> back()
            HomeKey.NOTHING -> Unit
        }
    }

    /**
     * Back gesture or button. False when already home, so the system can leave the app.
     * A capture still running is dropped, or its answer would be spoken on Home.
     */
    fun back(): Boolean {
        onAction("back", screen.toString())
        capturing?.cancel()
        val parent =
            when (val current = screen) {
                Screen.Home, Screen.Welcome -> return false
                is Screen.Camera -> Screen.Home
                else -> Screen.Home
            }
        open(parent)
        return true
    }

    /** Partially sighted mode, A tap on the picture at fractions [x], [y] says what is there. */
    fun pickAt(
        x: Float,
        y: Float,
    ) {
        if (busy) return whileBusy()
        if (explore == null || justCancelled()) return
        onAction("pick", "%.2f %.2f".format(java.util.Locale.ROOT, x, y))
        val hit =
            boxes
                .filter { it.left <= x && x <= it.right && it.top <= y && y <= it.bottom }
                .mapNotNull { box -> explore.describe(box)?.let { box to it } }
                .maxByOrNull { it.first.score }
        if (hit == null) {
            capture(
                Mode.EXPLORE,
                if (x <
                    THIRD
                ) {
                    ExploreTarget.LEFT
                } else if (x > 1 - THIRD) {
                    ExploreTarget.RIGHT
                } else {
                    ExploreTarget.AHEAD
                },
            )
            return
        }
        chosen = hit.first
        haptics.cue(hit.second.tier.cue)
        voice.speak(hit.second.phrase, hit.second.args)
    }

    /** The English label for a box, for the expert overlay. */
    val labelOf: (Detection) -> String = { box ->
        explore?.let { "${it.label(box)} ${EXPERT_DISTANCE.getValue(it.distance(box))}" }.orEmpty()
    }

    /** Boxes with an Urdu name above the speaking cut, drawn for every profile, */
    val named: List<Detection> get() = boxes.filter { explore?.speakable(it) == true }

    /** Boxes worth drawing in the expert view. */
    val drawable: List<Detection> get() = boxes.filter { it.score >= (explore?.drawScore ?: 1f) }

    fun cameraFailed() {
        if (screen is Screen.Camera) open(Screen.CameraError)
    }

    private fun announce(
        control: Control,
        how: EventKind,
    ) {
        focus = control
        study.record(how, (control as? Control.OpenMode)?.mode ?: (control as? Control.Capture)?.mode)
        val value = settings.spoken(control)
        if (value != null) voice.speak(value.first, value.second) else voice.speak(control.label)
        taps.arm(control, clock())
    }

    private fun act(control: Control) {
        onAction("act", control.toString())
        if (settings.change(control)) {
            announce(control, EventKind.MODE_TAP)
            return
        }
        val target = screenOf(control)
        if (target != null) {
            open(target)
            return
        }
        when (control) {
            is Control.PickProfile -> {
                settings.choose(control.profile)
                open(Screen.Home)
            }
            Control.ReadAloud -> voice.speak(Phrase.HOW_IT_WORKS_TEXT)
            is Control.Target -> capture(Mode.EXPLORE, control.target)
            is Control.Capture -> capture(control.mode, ExploreTarget.ALL)
            Control.NewPhoto -> capture(Mode.READ, ExploreTarget.ALL)
            Control.NextPart, Control.RepeatPart -> pages.act(control)
            is Control.OpenMode, Control.OpenRead, Control.OpenSettings, Control.OpenHowItWorks,
            Control.CycleProfile, Control.CycleSpeed, Control.ToggleVibration, Control.TestVibration,
            Control.ToggleContrast, Control.ToggleTesting, Control.CycleParticipant, Control.ToggleAimCheck,
            Control.CycleLanguage, Control.PreviousParticipant, Control.ToggleGlare,
            -> Unit
            Control.ExportTesting -> scope.launch { export() }
            Control.TryAgain -> {
                retryCamera()
                open(Screen.Home)
            }
            Control.PhoneSettings -> openPhoneSettings()
        }
    }

    /**
     * Brings the shared folder up to date and opens it. When no file app
     * opens, the user is told where to look. A failure says so, and nothing is lost.
     */
    private suspend fun export() {
        try {
            val count = exportTesting()
            if (openData()) {
                voice.speak(Phrase.TESTING_SAVED, mapOf("count" to count.toString()))
            } else {
                voice.speak(Phrase.TESTING_FOLDER_HINT)
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.e(TAG, "export failed", error)
            onAction("error", "export ${error.javaClass.simpleName}")
            voice.speak(Phrase.TESTING_SAVE_FAILED)
        }
    }

    private fun open(requested: Screen) {
        val next = if (requested is Screen.Camera && !cameraAllowed) Screen.CameraError else requested
        onAction("screen", next.toString())
        pages.close()
        screen = next
        focus = null
        boxes = emptyList()
        chosen = null
        caption = null
        if (next is Screen.Camera) aiming.resume() else aiming.pause()
        voice.speak(
            when (next) {
                Screen.Home -> Phrase.SCREEN_HOME
                Screen.Welcome -> Phrase.PICK_STYLE
                is Screen.Camera -> if (next.mode == Mode.READ) Phrase.READ_ENTERED else next.mode.label
                Screen.Settings -> Phrase.SETTINGS
                Screen.HowItWorks -> Phrase.HOW_IT_WORKS_TEXT
                Screen.CameraError -> Phrase.CAMERA_UNAVAILABLE
            },
        )
    }

    private fun capture(
        mode: Mode,
        target: ExploreTarget,
    ) {
        if (busy) return
        busy = true
        cancelling = false
        cancelPress.reset()
        explore?.target = target
        boxes = emptyList()
        chosen = null
        aiming.pause()
        val started = clock()
        // Undispatched so the try is entered at once. Cancelled before it started, the
        // finally would never run and busy would stay true for good.
        capturing =
            scope.launch(start = CoroutineStart.UNDISPATCHED) {
                try {
                    ready()
                    flow.run(mode)
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: Exception,
                ) {
                    // Nothing in a capture may close the app. The user hears try again.
                    Log.e(TAG, "capture ${mode.name} failed", error)
                    onAction("error", "capture ${error.javaClass.simpleName}")
                    voice.speak(Phrase.NOT_SURE_TRY_AGAIN)
                } finally {
                    busy = false
                    pages.update()
                    val said = caption?.phrase?.name ?: "-"
                    log.add(0, "${mode.name} ${target.name} ${clock() - started} ms $said ${boxes.size} boxes")
                    if (log.size > LOG_LINES) log.removeAt(log.lastIndex)
                    // After a cancel the control is not armed, the next tap says it first.
                    if (!cancelling) {
                        taps.arm(focus ?: mainActionFor(screen, controls) ?: Control.Capture(mode), clock())
                    }
                    if (screen is Screen.Camera) aiming.resume(afterCapture = true)
                }
            }
    }

    private companion object {
        const val TAG = "AppController"
        const val THIRD = 1f / 3
        const val LOG_LINES = 8
    }
}

/**
 * What testing mode hears from the screens. [onAction] gets every step by
 * name, [onParticipant] the chosen participant number, [onAimCheck] the frame check switch,
 * [onCancel] a capture the user stopped, [onGlare] the shine warning switch,
 */
class TestingHooks(
    val onAction: (String, String) -> Unit = { _, _ -> },
    val onParticipant: (Int) -> Unit = {},
    val onAimCheck: (Boolean) -> Unit = {},
    val onCancel: () -> Unit = {},
    val onGlare: (Boolean) -> Unit = {},
)

/** Distance bands in the expert overlay, */
private val EXPERT_DISTANCE =
    mapOf(
        DistanceBand.NEAR to "near",
        DistanceBand.ONE_TWO_STEPS to "1-2 steps",
        DistanceBand.THREE_FOUR_STEPS to "3-4 steps",
        DistanceBand.FAR to "far",
    )

/** What both volume keys do on a screen, */
enum class HomeKey { SAY_HOME, BACK, NOTHING }

/** Pure. Home says where the user is, Welcome has no Home to go to yet, the rest go back. */
fun homeKeyFor(screen: Screen): HomeKey =
    when (screen) {
        Screen.Home -> HomeKey.SAY_HOME
        Screen.Welcome -> HomeKey.NOTHING
        else -> HomeKey.BACK
    }

/** The Read screen's options, in order, the last being its main button, */
val READ_MODES = listOf(Mode.NOTE, Mode.EXPIRY, Mode.READ)

/** Settings only the Expert profile sees, in the order a session uses them. */
private val EXPERT_SETTINGS =
    listOf(Control.ToggleTesting, Control.CycleParticipant, Control.PreviousParticipant, Control.ExportTesting)

/** The controls on [screen], in the order volume down visits them. Pure. */
fun controlsFor(
    screen: Screen,
    modes: List<Mode>,
    expert: Boolean = false,
    reading: Boolean = false,
): List<Control> =
    when (screen) {
        Screen.Home ->
            listOfNotNull(
                Control.OpenMode(Mode.EXPLORE).takeIf { Mode.EXPLORE in modes },
                Control.OpenRead.takeIf { modes.any { it in READ_MODES } },
                Control.OpenSettings,
                Control.OpenHowItWorks,
            )
        Screen.Welcome -> Profile.entries.map { Control.PickProfile(it) }
        is Screen.Camera ->
            when (screen.mode) {
                Mode.EXPLORE -> ExploreTarget.entries.map { Control.Target(it) }
                Mode.READ ->
                    if (reading) {
                        listOf(Control.NextPart, Control.RepeatPart, Control.NewPhoto)
                    } else {
                        READ_MODES.filter { it in modes }.map { Control.Capture(it) }
                    }
                else -> listOf(Control.Capture(screen.mode))
            }
        Screen.Settings ->
            listOf(
                // What is heard and felt first, the rarely changed profile last.
                Control.CycleLanguage,
                Control.CycleSpeed,
                Control.ToggleVibration,
                Control.TestVibration,
                Control.ToggleAimCheck,
                Control.ToggleGlare,
                Control.ToggleContrast,
                Control.CycleProfile,
            ) + if (expert) EXPERT_SETTINGS else emptyList()
        Screen.HowItWorks -> listOf(Control.ReadAloud)
        Screen.CameraError -> listOf(Control.TryAgain, Control.PhoneSettings)
    }

/** The screen a control opens, if it opens one. */
private fun screenOf(control: Control): Screen? =
    when (control) {
        is Control.OpenMode -> Screen.Camera(control.mode)
        Control.OpenRead -> Screen.Camera(Mode.READ)
        Control.OpenSettings -> Screen.Settings
        Control.OpenHowItWorks -> Screen.HowItWorks
        else -> null
    }

/** What volume up does when nothing is stepped. Explore describes all, a page repeats, other cameras capture. */
fun mainActionFor(
    screen: Screen,
    controls: List<Control>,
): Control? =
    when (screen) {
        is Screen.Camera ->
            when {
                Control.RepeatPart in controls -> Control.RepeatPart
                screen.mode == Mode.EXPLORE -> Control.Target(ExploreTarget.ALL)
                else -> Control.Capture(screen.mode)
            }
        else -> controls.firstOrNull()
    }
