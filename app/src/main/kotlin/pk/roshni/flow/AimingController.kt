package pk.roshni.flow

import android.util.Log
import pk.roshni.camera.FrameSource
import pk.roshni.core.aim.AimEvent
import pk.roshni.core.aim.AimingMonitor
import pk.roshni.core.aim.SubjectCheck
import pk.roshni.core.aim.SubjectMonitor
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.FrameQuality
import pk.roshni.core.quality.LumaFrame
import pk.roshni.core.quality.QualityProblem
import pk.roshni.haptic.Haptics
import pk.roshni.speech.Speaker
import java.util.EnumMap

/**
 * Speaks once when the frame stops being usable, and says nothing
 * otherwise. With [ticks] on it also ticks while the frame is usable.
 *
 * Ticks are off by default, Usable only means not dark, not glare, not blurred
 * and not empty, which is true for almost any scene, so the tick played twice a second
 * whether or not the item was in view and users felt it as random buzzing.
 *
 * Frames are ignored while the speaker is talking, Guidance used to arrive
 * about 400 ms after a mode name or an answer started and cut it off.
 *
 * Speech is followed by a quiet time, a capture by a longer rest, and no guidance
 * line is said twice close together. See [resume] and [guide].
 *
 * Runs on the frame stream while a mode is selected and the app is in front. Paused
 * during a capture so its ticks and speech never mix with an answer. Quality is
 * assessed on the luma of each streamed frame, about five a second.
 */
class AimingController(
    private val source: FrameSource,
    private val quality: FrameQuality,
    private val speaker: Speaker,
    private val haptics: Haptics,
    private val monitor: AimingMonitor = AimingMonitor(),
    private val ticks: Boolean = false,
    private val clock: () -> Long = System::currentTimeMillis,
) {
    @Volatile
    private var paused = true

    private val subject = SubjectMonitor()

    /**
     * The frame check. When on, one soft tick is felt the moment something with
     * detail settles in the middle of the frame, before any model runs. The setting is on by default,
     */
    @Volatile
    var subjectCheck = false

    /** The shine warning. Off means glare is never guidance. On by default. */
    @Volatile
    var glareWarning = true

    /** Start ticking. Safe to call again, it resets the monitor so the first frames settle afresh. */
    fun start() {
        monitor.reset()
        subject.reset()
        paused = false
        source.frameListener = ::onFrame
    }

    /** Stop everything and drop the listener. Used when the app leaves the front. */
    fun stop() {
        paused = true
        source.frameListener = null
        monitor.reset()
        subject.reset()
    }

    /** Hold ticks and speech while a capture runs, then resume with fresh state. */
    fun pause() {
        paused = true
    }

    /**
     * Every resume starts with a short quiet time, so nothing lands on the words
     * that follow it. With [afterCapture] the item in view gives no frame check tick, and
     * guidance rests longer, because the press has just said what was wrong, if anything.
     */
    fun resume(afterCapture: Boolean = false) {
        val now = clock()
        monitor.reset()
        subject.reset()
        if (afterCapture) {
            subject.settle()
            restUntil = now + CAPTURE_REST_MS
        }
        quietUntil = now + QUIET_MS
        paused = false
    }

    /**
     * The phone is being swept from side to side, so the user is looking for
     * something. The next thing that settles in view gives a tick, even the item just
     * scanned, and the quiet time is cut short. For a few seconds no guidance is said,
     * a sweep is blurred by nature. Does nothing while paused or with the frame check off.
     * Safe to call from the sensor thread.
     */
    fun searching(): Boolean {
        if (paused || !subjectCheck) return false
        val now = clock()
        searchUntil = now + SEARCH_MS
        if (quietUntil > now) quietUntil = now
        searchAsked = true
        return true
    }

    @Volatile
    private var searchUntil = 0L

    @Volatile
    private var searchAsked = false

    @Volatile
    private var quietUntil = 0L

    @Volatile
    private var restUntil = 0L

    /** When each guidance line was last said by this class. Camera thread only. */
    private val said = EnumMap<QualityProblem, Long>(QualityProblem::class.java)
    private var lastGuidanceAt: Long? = null

    private fun onFrame(frame: RgbaFrame) {
        if (paused) return
        val now = clock()
        // Speech is followed by a quiet time. An answer used to be chased by guidance.
        if (speaker.isSpeaking) {
            quietUntil = now + QUIET_MS
            return
        }
        if (now < quietUntil) return
        // This runs on the camera thread five times a second. A bad frame is dropped.
        try {
            observe(frame.luma(), now)
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.w("AimingController", "frame dropped", error)
        }
    }

    private fun observe(
        luma: LumaFrame,
        now: Long,
    ) {
        val seen = quality.assess(luma).problem
        val problem = held(seen, now)
        if (subjectCheck) {
            if (searchAsked) {
                searchAsked = false
                subject.search()
            }
            // A shine on a pack does not hide the pack.
            val present = (seen == null || seen == QualityProblem.GLARE) && SubjectCheck.present(luma)
            if (subject.observe(present, now)) haptics.aimTick()
        }
        when (val event = monitor.observe(problem, now)) {
            AimEvent.Tick -> if (ticks) haptics.aimTick()
            is AimEvent.Guidance -> if (now >= searchUntil) guide(event.problem, now)
            null -> Unit
        }
    }

    /**
     * Glare counts only once the same hotspot has lasted [GLARE_HOLD_MS], and never
     * with the shine warning off. A passing reflection while the phone moves is not a problem.
     */
    private fun held(
        problem: QualityProblem?,
        now: Long,
    ): QualityProblem? {
        if (problem != QualityProblem.GLARE || !glareWarning) {
            glareSince = null
            return problem.takeIf { it != QualityProblem.GLARE }
        }
        val since = glareSince ?: now.also { glareSince = it }
        return problem.takeIf { now - since >= GLARE_HOLD_MS }
    }

    /** When the current run of glare frames began. Camera thread only. */
    private var glareSince: Long? = null

    /**
     * One guidance line, then a rest. The same line waits [SAME_GAP_MS] and any
     * other line [ANY_GAP_MS]. A press still says what is wrong at once, through the capture.
     */
    private fun guide(
        problem: QualityProblem,
        now: Long,
    ) {
        val same = said[problem]
        val last = lastGuidanceAt
        val rested =
            now >= restUntil &&
                (last == null || now - last >= ANY_GAP_MS) &&
                (same == null || now - same >= SAME_GAP_MS)
        if (!rested) return
        said[problem] = now
        lastGuidanceAt = now
        speaker.speak(guidanceFor(problem))
    }

    companion object {
        /** No guidance and no tick this long after speech ends or a screen opens. */
        const val QUIET_MS = 3_000L

        /** No guidance this long after a sweep of the phone, */
        const val SEARCH_MS = 4_000L

        /** No guidance this long after a capture. The press itself says what is wrong. */
        const val CAPTURE_REST_MS = 10_000L

        /** The same guidance line is not said again within this time. */
        const val SAME_GAP_MS = 20_000L

        /** Two different guidance lines are at least this far apart. */
        const val ANY_GAP_MS = 6_000L

        /** Glare must last this long before it can be guidance, */
        const val GLARE_HOLD_MS = 1_500L

        fun guidanceFor(problem: QualityProblem): Phrase =
            when (problem) {
                QualityProblem.TOO_DARK -> Phrase.GUIDE_TOO_DARK
                QualityProblem.GLARE -> Phrase.GUIDE_GLARE
                QualityProblem.BLUR -> Phrase.GUIDE_BLUR
                QualityProblem.EMPTY -> Phrase.GUIDE_EMPTY
            }
    }
}
