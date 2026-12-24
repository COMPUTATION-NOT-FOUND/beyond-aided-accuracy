package pk.roshni.ui

/**
 * Two quick presses while a capture runs stop it. The presses are volume up or a
 * tap on the screen, and they may be mixed.
 *
 * One press is not enough, because the tap that starts a capture is often followed by a
 * stray one. Three were too many to land inside a capture that lasts a second or two.
 * There is no clash with the two taps that say and then act, because those only
 * count while nothing is running, and these only count while something is. Pure, the
 * clock is passed in.
 */
class CancelPress(
    private val windowMs: Long = WINDOW_MS,
) {
    private var lastAt: Long? = null

    /** True when this press is the second one inside the window. */
    fun press(nowMs: Long): Boolean {
        val last = lastAt
        if (last != null && nowMs - last <= windowMs) {
            lastAt = null
            return true
        }
        lastAt = nowMs
        return false
    }

    /** A new capture started. Presses from before it do not count. */
    fun reset() {
        lastAt = null
    }

    companion object {
        const val WINDOW_MS = 700L
    }
}
