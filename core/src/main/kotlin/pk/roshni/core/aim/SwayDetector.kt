package pk.roshni.core.aim

/**
 * Tells when the phone is being swept from side to side, which is what a person
 * does when they are looking for something. Fed with a signed reading of sideways
 * movement, the turn rate from the gyroscope or the sideways push from the accelerometer.
 *
 * One stroke is the reading going past [threshold] in one direction. A sweep is
 * [strokes] strokes that change direction each time, all inside [windowMs]. A single
 * turn of the body or a bump of the hand is one stroke and gives nothing. Pure, the
 * clock is passed in.
 */
class SwayDetector(
    private val threshold: Double,
    private val strokes: Int = STROKES,
    private val windowMs: Long = WINDOW_MS,
) {
    private var direction = 0
    private val turns = ArrayDeque<Long>()

    /** True on the reading that completes a sweep. The next sweep needs fresh strokes. */
    fun observe(
        value: Double,
        now: Long,
    ): Boolean {
        val sign =
            when {
                value > threshold -> 1
                value < -threshold -> -1
                else -> 0
            }
        if (sign == 0 || sign == direction) return false
        direction = sign
        turns.addLast(now)
        while (turns.first() < now - windowMs) turns.removeFirst()
        if (turns.size < strokes) return false
        turns.clear()
        return true
    }

    fun reset() {
        direction = 0
        turns.clear()
    }

    companion object {
        /** Left, right and left again. */
        const val STROKES = 3
        const val WINDOW_MS = 2_500L

        /** Radians a second about the long side of the phone. A slow pan stays under this. */
        const val GYRO_RATE = 0.8

        /** Metres a second squared along the short side, for phones with no gyroscope. */
        const val PUSH = 2.5
    }
}
