package pk.roshni.ui

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** D-088. Two quick presses cancel, one press or two slow ones do not. */
class CancelPressTest {
    private val cancel = CancelPress(windowMs = 700)

    @Test
    fun onePressDoesNothing() {
        assertFalse(cancel.press(1000))
    }

    @Test
    fun twoQuickPressesCancel() {
        assertFalse(cancel.press(1000))
        assertTrue(cancel.press(1500))
    }

    @Test
    fun twoSlowPressesDoNotCancel() {
        assertFalse(cancel.press(1000))
        assertFalse(cancel.press(2000))
        assertTrue(cancel.press(2400))
    }

    @Test
    fun aPressFromBeforeTheCaptureDoesNotCount() {
        assertFalse(cancel.press(1000))
        cancel.reset()
        assertFalse(cancel.press(1200))
    }

    @Test
    fun aCancelUsesUpBothPresses() {
        cancel.press(1000)
        assertTrue(cancel.press(1200))
        assertFalse(cancel.press(1400))
    }
}
