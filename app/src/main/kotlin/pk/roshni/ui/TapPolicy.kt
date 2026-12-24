package pk.roshni.ui

/** What a tap on a mode band should do. */
enum class TapAction { ANNOUNCE, CAPTURE }

/**
 * A tap on a button first says what it is. Only a second tap on the same
 * button acts. Any value with equality can be a button,
 *
 * Before this a tap captured straight away, so without TalkBack a blind user never
 * heard which band they had touched. A mode is armed when it is announced, by tap or
 * by volume key, and again when a capture on it ends, so a retry is one tap. The arm
 * lasts [windowMs]. With TalkBack on, its own first touch already reads the name and
 * its double tap is the activation, so every tap captures. Pure, the clock is passed in.
 *
 * The window is asked for on every tap, so a longer "time to take action" set in
 * the phone's accessibility settings applies at once.
 */
class TapPolicy(
    private val window: () -> Long = { DEFAULT_WINDOW_MS },
) {
    constructor(windowMs: Long) : this({ windowMs })

    private var armed: Any? = null
    private var armedAtMs = 0L

    fun onTap(
        control: Any,
        talkBack: Boolean,
        nowMs: Long,
    ): TapAction =
        when {
            talkBack -> TapAction.CAPTURE
            control == armed && nowMs - armedAtMs <= window() -> TapAction.CAPTURE
            else -> TapAction.ANNOUNCE
        }

    fun arm(
        control: Any,
        nowMs: Long,
    ) {
        armed = control
        armedAtMs = nowMs
    }

    companion object {
        const val DEFAULT_WINDOW_MS = 10_000L
    }
}
