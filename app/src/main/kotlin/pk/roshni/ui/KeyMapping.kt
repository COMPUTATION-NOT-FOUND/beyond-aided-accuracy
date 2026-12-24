package pk.roshni.ui

import android.media.AudioManager
import android.os.Handler
import android.view.KeyEvent

/** What a hardware key press means to Roshni. */
enum class KeyAction { STEP, CAPTURE }

/**
 * A short press of volume down steps to the next mode, a short press of
 * volume up captures. Holding either one changes the volume, Both together go back
 * to Roshni's Home,
 *
 * Only these two keys are claimed, and only while the app is in front. Everything else
 * falls through to the system, so the power key keeps working. TalkBack's own shortcut,
 * both keys held for about three seconds, is taken by the phone and still works, but
 * the press that starts it also goes Home.
 */
object KeyMapping {
    fun actionFor(keyCode: Int): KeyAction? =
        when (keyCode) {
            KeyEvent.KEYCODE_VOLUME_DOWN -> KeyAction.STEP
            KeyEvent.KEYCODE_VOLUME_UP -> KeyAction.CAPTURE
            else -> null
        }
}

/** What a volume key event comes to. */
sealed interface KeyStep {
    /** A key went down alone, time it. */
    data object Timing : KeyStep

    /** The other key went down while this one was held. */
    data object Both : KeyStep

    /** A short press ended. */
    data class Short(
        val action: KeyAction,
    ) : KeyStep

    /** A hold that changed the volume ended. */
    data object HoldEnded : KeyStep

    /** Nothing to do, such as the release of a key that was part of both. */
    data object Ignored : KeyStep
}

/**
 * Tells a short press, a hold and both keys apart. Pure, keys arrive on the main thread.
 *
 * A press only means something once it ends or is held long enough, so nothing runs when a
 * key goes down. The second key of a pair therefore always arrives before the first has
 * acted, however slowly the two are pressed, as long as they overlap.
 */
class VolumePress {
    private var held: KeyAction? = null
    private var holding = false
    private val partOfBoth = mutableSetOf<KeyAction>()

    /** A key went down. Key repeats must not be passed in. */
    fun down(action: KeyAction): KeyStep {
        val other = held
        if (other == null || other == action) {
            held = action
            return KeyStep.Timing
        }
        reset()
        partOfBoth += setOf(action, other)
        return KeyStep.Both
    }

    /** The key is still down after [VolumeKeys.HOLD_MS]. Gives the key that is now a hold. */
    fun longEnough(): KeyAction? = held.also { holding = it != null }

    /** A key came up. */
    fun up(action: KeyAction): KeyStep {
        if (partOfBoth.remove(action) || action != held) return KeyStep.Ignored
        val wasHolding = holding
        held = null
        holding = false
        return if (wasHolding) KeyStep.HoldEnded else KeyStep.Short(action)
    }

    /** Forgets everything, the app left the front. */
    fun reset() {
        held = null
        holding = false
        partOfBoth.clear()
    }
}

/** What [VolumeKeys] calls. */
class VolumeKeyActions(
    val short: (KeyAction) -> Unit,
    val both: () -> Unit,
    val holdEnded: () -> Unit,
)

/** Runs [VolumePress] on real time and changes the volume of the stream the voice uses. */
class VolumeKeys(
    private val handler: Handler,
    private val audio: AudioManager,
    private val actions: VolumeKeyActions,
) {
    private val press = VolumePress()
    private var steps = 0
    private val repeat: Runnable =
        Runnable {
            press.longEnough()?.let {
                step(it)
                handler.postDelayed(repeat, repeatDelay(steps))
                steps += 1
            }
        }

    fun down(action: KeyAction) {
        handler.removeCallbacks(repeat)
        steps = 0
        when (press.down(action)) {
            KeyStep.Both -> actions.both()
            else -> handler.postDelayed(repeat, HOLD_MS)
        }
    }

    fun up(action: KeyAction) {
        when (val step = press.up(action)) {
            is KeyStep.Short -> {
                handler.removeCallbacks(repeat)
                actions.short(step.action)
            }
            KeyStep.HoldEnded -> {
                handler.removeCallbacks(repeat)
                actions.holdEnded()
            }
            else -> Unit
        }
    }

    fun reset() {
        handler.removeCallbacks(repeat)
        press.reset()
    }

    private fun step(action: KeyAction) {
        val raise = action == KeyAction.CAPTURE
        if (raise || mayLower(audio.getStreamVolume(STREAM))) {
            val direction = if (raise) AudioManager.ADJUST_RAISE else AudioManager.ADJUST_LOWER
            audio.adjustStreamVolume(STREAM, direction, AudioManager.FLAG_SHOW_UI)
        }
    }

    companion object {
        /** A press this long is a hold. Android's own long press is about the same. */
        const val HOLD_MS = 500L

        /** The wait after the first volume step of a hold. */
        const val FIRST_REPEAT_MS = 300L

        /** Each later wait is this much shorter. */
        const val REPEAT_FASTER_MS = 50L

        /** The shortest wait, reached on the fifth step. */
        const val FASTEST_REPEAT_MS = 80L

        /**
         * The wait after volume step [done], counted from zero. A fixed 200 ms felt
         * slow and stiff to a tester on 2026-11-11. The steps now start slow, so one step
         * is easy to land, and speed up while the key stays down, as the phone's own
         * volume keys do.
         */
        fun repeatDelay(done: Int): Long =
            maxOf(FASTEST_REPEAT_MS, FIRST_REPEAT_MS - done.coerceAtLeast(0) * REPEAT_FASTER_MS)

        /** The text to speech voice plays here, as nothing in the app sets another stream. */
        private const val STREAM = AudioManager.STREAM_MUSIC

        /** The voice is how a blind user knows the app works, so a hold never makes it silent. */
        fun mayLower(level: Int): Boolean = level > 1
    }
}
