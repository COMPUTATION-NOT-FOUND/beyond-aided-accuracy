package pk.roshni.ui

import android.view.KeyEvent
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Backlog P8-01. Registry T-024. Key mapping and mode stepping. */
class KeyMappingTest {
    @Test
    fun onlyTheTwoVolumeKeysAreClaimed() {
        assertEquals(KeyAction.STEP, KeyMapping.actionFor(KeyEvent.KEYCODE_VOLUME_DOWN))
        assertEquals(KeyAction.CAPTURE, KeyMapping.actionFor(KeyEvent.KEYCODE_VOLUME_UP))
        assertNull(KeyMapping.actionFor(KeyEvent.KEYCODE_POWER))
        assertNull(KeyMapping.actionFor(KeyEvent.KEYCODE_BACK))
        assertNull(KeyMapping.actionFor(KeyEvent.KEYCODE_VOLUME_MUTE))
    }

    @Test
    fun aShortPressRunsWhenItEnds() {
        val press = VolumePress()
        assertEquals(KeyStep.Timing, press.down(KeyAction.STEP))
        assertEquals(KeyStep.Short(KeyAction.STEP), press.up(KeyAction.STEP))
    }

    @Test
    fun aHeldKeyIsAHoldAndNotAShortPress() {
        val press = VolumePress()
        press.down(KeyAction.CAPTURE)
        assertEquals(KeyAction.CAPTURE, press.longEnough())
        assertEquals(KeyAction.CAPTURE, press.longEnough())
        assertEquals(KeyStep.HoldEnded, press.up(KeyAction.CAPTURE))
        assertNull(press.longEnough())
    }

    @Test
    fun thePressAfterAHoldIsShortAgain() {
        val press = VolumePress()
        press.down(KeyAction.STEP)
        press.longEnough()
        press.up(KeyAction.STEP)
        press.down(KeyAction.STEP)
        assertEquals(KeyStep.Short(KeyAction.STEP), press.up(KeyAction.STEP))
    }

    @Test
    fun bothKeysInEitherOrderRunNeitherShortPress() {
        for ((first, second) in listOf(KeyAction.STEP to KeyAction.CAPTURE, KeyAction.CAPTURE to KeyAction.STEP)) {
            val press = VolumePress()
            press.down(first)
            assertEquals(KeyStep.Both, press.down(second))
            assertNull(press.longEnough())
            assertEquals(KeyStep.Ignored, press.up(first))
            assertEquals(KeyStep.Ignored, press.up(second))
        }
    }

    @Test
    fun theOtherKeyDuringAHoldStillMeansBoth() {
        val press = VolumePress()
        press.down(KeyAction.STEP)
        press.longEnough()
        assertEquals(KeyStep.Both, press.down(KeyAction.CAPTURE))
        assertNull(press.longEnough())
    }

    @Test
    fun twoPressesInTurnAreTwoShortPresses() {
        val press = VolumePress()
        press.down(KeyAction.STEP)
        assertEquals(KeyStep.Short(KeyAction.STEP), press.up(KeyAction.STEP))
        press.down(KeyAction.CAPTURE)
        assertEquals(KeyStep.Short(KeyAction.CAPTURE), press.up(KeyAction.CAPTURE))
    }

    @Test
    fun aReleaseWithNoPressIsIgnored() {
        assertEquals(KeyStep.Ignored, VolumePress().up(KeyAction.STEP))
    }

    @Test
    fun afterAResetTheOldKeyIsForgotten() {
        val press = VolumePress()
        press.down(KeyAction.STEP)
        press.reset()
        assertEquals(KeyStep.Ignored, press.up(KeyAction.STEP))
        assertEquals(KeyStep.Timing, press.down(KeyAction.CAPTURE))
    }

    @Test
    fun aHoldNeverSilencesTheVoice() {
        assertTrue(VolumeKeys.mayLower(2))
        assertFalse(VolumeKeys.mayLower(1))
        assertFalse(VolumeKeys.mayLower(0))
    }

    @Test
    fun aHeldKeyStepsFasterAndFasterDownToAFloor() {
        val waits = (0..7).map(VolumeKeys::repeatDelay)
        assertEquals(listOf(300L, 250L, 200L, 150L, 100L, 80L, 80L, 80L), waits)
        assertEquals(VolumeKeys.FIRST_REPEAT_MS, VolumeKeys.repeatDelay(-1))
    }

    @Test
    fun bothKeysStayOnHomeAndDoNothingOnWelcome() {
        assertEquals(HomeKey.SAY_HOME, homeKeyFor(Screen.Home))
        assertEquals(HomeKey.NOTHING, homeKeyFor(Screen.Welcome))
        for (screen in listOf(Screen.Camera(Mode.READ), Screen.Settings, Screen.HowItWorks, Screen.CameraError)) {
            assertEquals(HomeKey.BACK, homeKeyFor(screen))
        }
    }
}
