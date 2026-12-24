package pk.roshni.core.aim

import pk.roshni.core.quality.QualityProblem

/** What the phone should do after one more frame has been assessed. */
sealed class AimEvent {
    /** A soft tick. The frame is usable, keep holding. */
    data object Tick : AimEvent()

    /** The frame just stopped being usable. Say why, once. */
    data class Guidance(
        val problem: QualityProblem,
    ) : AimEvent()
}

/**
 * Turns a stream of frame verdicts into ticks and guidance.
 *
 * A tick every [tickIntervalMs] while the frame is usable. Silence while it is not.
 * Guidance is spoken once, on the change from usable to unusable, so the user is
 * never told the same thing twice in a row. A change of state needs [settleFrames]
 * frames in a row, so a single blurred frame does not interrupt. Pure. The clock is
 * passed in, so tests are exact.
 */
class AimingMonitor(
    private val tickIntervalMs: Long = DEFAULT_TICK_MS,
    private val settleFrames: Int = DEFAULT_SETTLE,
) {
    private var usable = false
    private var streak = 0
    private var streakUsable = false
    private var lastTickMs = Long.MIN_VALUE
    private var started = false

    fun observe(
        problem: QualityProblem?,
        nowMs: Long,
    ): AimEvent? {
        val frameUsable = problem == null
        if (frameUsable == streakUsable) {
            streak += 1
        } else {
            streakUsable = frameUsable
            streak = 1
        }
        val settled = streak >= settleFrames
        val changed = settled && (!started || frameUsable != usable)
        return when {
            changed -> {
                started = true
                usable = frameUsable
                if (usable) tick(nowMs) else AimEvent.Guidance(requireNotNull(problem))
            }
            started && usable && nowMs - lastTickMs >= tickIntervalMs -> tick(nowMs)
            else -> null
        }
    }

    /** Forget everything, for when a mode changes or a capture has just run. */
    fun reset() {
        usable = false
        streak = 0
        streakUsable = false
        lastTickMs = Long.MIN_VALUE
        started = false
    }

    private fun tick(nowMs: Long): AimEvent {
        lastTickMs = nowMs
        return AimEvent.Tick
    }

    private companion object {
        const val DEFAULT_TICK_MS = 500L
        const val DEFAULT_SETTLE = 2
    }
}
