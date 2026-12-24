package pk.roshni.ui

import org.junit.Assert.assertEquals
import org.junit.Test

/** D-053. A tap announces first and captures second. */
class TapPolicyTest {
    @Test
    fun firstTapAnnouncesSecondTapCaptures() {
        val taps = TapPolicy()
        assertEquals(TapAction.ANNOUNCE, taps.onTap(Mode.NOTE, talkBack = false, nowMs = 0))
        taps.arm(Mode.NOTE, 0)
        assertEquals(TapAction.CAPTURE, taps.onTap(Mode.NOTE, talkBack = false, nowMs = 1_000))
    }

    @Test
    fun tapOnAnotherBandAnnouncesThatBand() {
        val taps = TapPolicy()
        taps.arm(Mode.NOTE, 0)
        assertEquals(TapAction.ANNOUNCE, taps.onTap(Mode.EXPIRY, talkBack = false, nowMs = 500))
    }

    @Test
    fun armRunsOutAfterTheWindow() {
        val taps = TapPolicy(windowMs = 10_000)
        taps.arm(Mode.NOTE, 0)
        assertEquals(TapAction.CAPTURE, taps.onTap(Mode.NOTE, talkBack = false, nowMs = 10_000))
        assertEquals(TapAction.ANNOUNCE, taps.onTap(Mode.NOTE, talkBack = false, nowMs = 10_001))
    }

    @Test
    fun withTalkBackEveryTapCaptures() {
        val taps = TapPolicy()
        assertEquals(TapAction.CAPTURE, taps.onTap(Mode.READ, talkBack = true, nowMs = 0))
    }
}
