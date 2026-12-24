package pk.roshni.flow

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import pk.roshni.camera.FrameSource
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.FrameQuality
import pk.roshni.core.quality.QualityProblem
import pk.roshni.core.tier.HapticCue
import pk.roshni.core.tier.Tier
import pk.roshni.haptic.Haptics
import pk.roshni.speech.Speaker
import pk.roshni.ui.Mode

/**
 * the path from a tap to an answer.
 *
 * Tap, capture tick and a slow heartbeat until the answer, one frame,
 * quality check, then either guidance or the handler's answer, spoken with the matching
 * cue. Guidance always comes before recognition, so a bad frame never reaches a recogniser. Logs carry mode names,
 * problem names, tier names and timings, never what was seen or said.
 */
class CaptureFlow(
    private val source: FrameSource,
    private val quality: FrameQuality,
    private val speaker: Speaker,
    private val haptics: Haptics,
    handlers: List<ModeHandler>,
    private val listener: Listener = Listener.NONE,
) {
    private val handlerByMode = handlers.associateBy { it.mode }

    /** True while this flow has the torch on. It goes off once the answer is decided. */
    private var lit = false

    /** Modes that have a handler, in screen order. */
    val availableModes: List<Mode> = Mode.entries.filter { it in handlerByMode }

    /** Hooks for the session log. Events carry names and numbers only. */
    interface Listener {
        fun onTrigger(mode: Mode)

        fun onCapture(
            mode: Mode,
            delivered: Boolean,
        ) = Unit

        fun onQuality(
            mode: Mode,
            problem: QualityProblem?,
        )

        fun onAnswer(
            mode: Mode,
            answer: Answer,
        )

        /** The frame a capture used. Only testing mode keeps it. */
        fun onFrame(
            mode: Mode,
            frame: RgbaFrame,
        ) = Unit

        /** What was finally spoken, after any search, with its vibration cue. */
        fun onOutcome(
            mode: Mode,
            phrase: Phrase,
            cue: HapticCue,
        ) = Unit

        /** The words about to be spoken for this capture, with their slots. */
        fun onSaid(
            mode: Mode,
            phrase: Phrase,
            args: Map<String, String>,
        ) = Unit

        /** A capture failed inside a model or a handler. The user hears try again. */
        fun onError(
            mode: Mode,
            error: Exception,
        ) = Unit

        companion object {
            /** Every event goes to each listener in turn. */
            fun all(vararg listeners: Listener): Listener =
                object : Listener {
                    override fun onTrigger(mode: Mode) = listeners.forEach { it.onTrigger(mode) }

                    override fun onCapture(
                        mode: Mode,
                        delivered: Boolean,
                    ) = listeners.forEach { it.onCapture(mode, delivered) }

                    override fun onQuality(
                        mode: Mode,
                        problem: QualityProblem?,
                    ) = listeners.forEach { it.onQuality(mode, problem) }

                    override fun onAnswer(
                        mode: Mode,
                        answer: Answer,
                    ) = listeners.forEach { it.onAnswer(mode, answer) }

                    override fun onFrame(
                        mode: Mode,
                        frame: RgbaFrame,
                    ) = listeners.forEach { it.onFrame(mode, frame) }

                    override fun onOutcome(
                        mode: Mode,
                        phrase: Phrase,
                        cue: HapticCue,
                    ) = listeners.forEach { it.onOutcome(mode, phrase, cue) }

                    override fun onSaid(
                        mode: Mode,
                        phrase: Phrase,
                        args: Map<String, String>,
                    ) = listeners.forEach { it.onSaid(mode, phrase, args) }

                    override fun onError(
                        mode: Mode,
                        error: Exception,
                    ) = listeners.forEach { it.onError(mode, error) }
                }

            val NONE =
                object : Listener {
                    override fun onTrigger(mode: Mode) = Unit

                    override fun onCapture(
                        mode: Mode,
                        delivered: Boolean,
                    ) = Unit

                    override fun onQuality(
                        mode: Mode,
                        problem: QualityProblem?,
                    ) = Unit

                    override fun onAnswer(
                        mode: Mode,
                        answer: Answer,
                    ) = Unit
                }
        }
    }

    suspend fun run(mode: Mode) {
        listener.onTrigger(mode)
        val handler = handlerByMode[mode]
        if (handler == null) {
            haptics.capture()
            speak(Outcome(Phrase.FEATURE_UNAVAILABLE, emptyMap(), HapticCue.LOW))
            return
        }
        val started = System.nanoTime()
        haptics.capture()
        val outcome =
            coroutineScope {
                val heartbeat = launch { heartbeat() }
                try {
                    decide(mode, handler).also { settle(started) }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: Exception,
                ) {
                    // A model or a handler failing must never close the app in a session.
                    Log.e(TAG, "capture ${mode.name} failed", error)
                    listener.onError(mode, error)
                    Outcome(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), HapticCue.LOW)
                } finally {
                    heartbeat.cancel()
                    if (lit) lit = !source.torch(false)
                }
            }
        Log.i(TAG, "timing ${mode.name} press to answer ${(System.nanoTime() - started) / NANOS_PER_MS} ms")
        listener.onSaid(mode, outcome.phrase, outcome.args)
        listener.onOutcome(mode, outcome.phrase, outcome.cue)
        speak(outcome)
    }

    /**
     * One beat every [Haptics.BEAT_PERIOD_MS] after the capture tick, until the
     * answer. Each beat is a separate short vibration, so stopping needs no vibrator
     * cancel, which some MediaTek drivers answer by dropping the next cue.
     */
    private suspend fun heartbeat() =
        coroutineScope {
            delay(Haptics.BEAT_PERIOD_MS)
            while (isActive) {
                haptics.beat()
                delay(Haptics.BEAT_PERIOD_MS)
            }
        }

    /**
     * A quick answer waits until the capture tick has finished and a short gap has passed,
     * so the tick and the answer's cue are felt as two vibrations, not one. Measured on a
     * Galaxy A21s on 2026-10-04, a too dark answer came in 91 ms and cut the tick short.
     */
    private suspend fun settle(started: Long) {
        val elapsed = (System.nanoTime() - started) / NANOS_PER_MS
        if (elapsed < SETTLE_MS) delay(SETTLE_MS - elapsed)
    }

    /** Frame, quality, then the handler. The heartbeat plays throughout, */
    private suspend fun decide(
        mode: Mode,
        handler: ModeHandler,
    ): Outcome {
        var frame = source.capture()
        listener.onCapture(mode, frame != null)
        if (frame == null) return Outcome(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), HapticCue.LOW)
        var problem = quality.assess(frame.luma()).problem
        if (problem == QualityProblem.TOO_DARK && mode in TORCH_MODES && source.torch(true)) {
            // Too dark to read: light the torch, let exposure settle, and look again.
            lit = true
            delay(TORCH_SETTLE_MS)
            frame = source.capture() ?: frame
            problem = quality.assess(frame.luma()).problem
        }
        // The photo is handed over before the quality gate, so testing mode also
        // keeps the dark, blurred and empty ones that end in a retake.
        listener.onFrame(mode, frame)
        listener.onQuality(mode, problem)
        if (problem != null && blocks(problem)) {
            return Outcome(AimingController.guidanceFor(problem), emptyMap(), HapticCue.LOW)
        }
        handler.startPress()
        val first = recognise(handler, frame)
        listener.onAnswer(mode, first)
        val found = first.searchPrompt?.let { search(mode, handler, first, it) } ?: first
        val answer = if (found.wantsMore) gather(mode, handler, found) else found
        // A shine is mentioned only when it may have cost the answer.
        return if (problem == QualityProblem.GLARE && missed(answer)) {
            Outcome(Phrase.GUIDE_GLARE, emptyMap(), HapticCue.LOW)
        } else {
            Outcome(answer.phrase, answer.args, answer.tier.cue)
        }
    }

    /**
     * Shine warnings on or off, set from Settings. Off means glare is no problem at all.
     * On, glare still never blocks a capture. It is spoken only when the answer failed.
     */
    @Volatile
    var glareWarning: Boolean = true

    /** True when [problem] stops the capture before recognition. Glare never does, */
    private fun blocks(problem: QualityProblem?): Boolean = problem != null && problem != QualityProblem.GLARE

    private fun missed(answer: Answer): Boolean =
        glareWarning && (answer.tier == Tier.LOW || answer.tier == Tier.UNKNOWN || answer.phrase in MISSES)

    /**
     * Speaks the prompt, then reads a frame every [SEARCH_INTERVAL_MS] for at most
     * [SEARCH_FRAMES] frames while the heartbeat plays. Unusable frames are skipped
     * silently. The first answer that is not itself a miss wins. Otherwise the miss.
     */
    private suspend fun search(
        mode: Mode,
        handler: ModeHandler,
        miss: Answer,
        prompt: Phrase,
    ): Answer {
        speaker.speak(prompt, miss.searchArgs)
        repeat(SEARCH_FRAMES) {
            delay(SEARCH_INTERVAL_MS)
            val frame = source.capture() ?: return@repeat
            if (blocks(quality.assess(frame.luma()).problem)) return@repeat
            val answer = recognise(handler, frame)
            if (answer.searchPrompt == null) {
                listener.onFrame(mode, frame)
                listener.onAnswer(mode, answer)
                return answer
            }
        }
        return miss
    }

    /**
     * Reads a few more frames of what the handler already found, so several reads decide
     * the answer. Nothing is spoken, the heartbeat plays, Unusable frames are skipped
     * and the last answer stands.
     */
    private suspend fun gather(
        mode: Mode,
        handler: ModeHandler,
        start: Answer,
    ): Answer {
        var answer = start
        var seen: RgbaFrame? = null
        var tick = 0
        while (answer.wantsMore && tick < GATHER_TICKS) {
            tick += 1
            delay(GATHER_INTERVAL_MS)
            val frame = source.capture() ?: continue
            if (blocks(quality.assess(frame.luma()).problem)) continue
            answer = recognise(handler, frame)
            seen = frame
        }
        seen?.let {
            listener.onFrame(mode, it)
            listener.onAnswer(mode, answer)
        }
        return answer
    }

    /** Models run off the main thread, so the screen keeps drawing the scanning state. */
    private suspend fun recognise(
        handler: ModeHandler,
        frame: RgbaFrame,
    ): Answer = withContext(Dispatchers.Default) { handler.answer(frame) }

    private data class Outcome(
        val phrase: Phrase,
        val args: Map<String, String>,
        val cue: HapticCue,
    )

    private fun speak(outcome: Outcome) {
        Log.i(TAG, "speak ${outcome.phrase.name} cue ${outcome.cue}")
        haptics.cue(outcome.cue)
        speaker.speak(outcome.phrase, outcome.args)
    }

    private companion object {
        const val TAG = "CaptureFlow"
        val MISSES = setOf(Phrase.NOT_SURE_TRY_AGAIN, Phrase.NO_TEXT, Phrase.EXPLORE_NOTHING)
        const val NANOS_PER_MS = 1_000_000L
        const val SETTLE_MS = 300L
        const val SEARCH_INTERVAL_MS = 500L
        const val SEARCH_FRAMES = 16
        const val GATHER_INTERVAL_MS = 150L
        const val GATHER_TICKS = 8

        /** How long auto exposure takes to adjust to the torch on a budget phone. */
        const val TORCH_SETTLE_MS = 600L

        /** Modes that read print, where the torch helps and a dark room is common. */
        val TORCH_MODES = setOf(Mode.READ, Mode.EXPIRY)
    }
}
