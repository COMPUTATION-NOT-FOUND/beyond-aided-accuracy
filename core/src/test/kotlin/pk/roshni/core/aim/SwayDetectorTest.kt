package pk.roshni.core.aim

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** D-089. A sweep from side to side is found, a single turn or a slow pan is not. */
class SwayDetectorTest {
    private val detector = SwayDetector(threshold = 1.0)

    @Test
    fun threeStrokesThatChangeDirectionAreASweep() {
        assertFalse(detector.observe(1.5, 0))
        assertFalse(detector.observe(-1.5, 400))
        assertTrue(detector.observe(1.5, 800))
    }

    @Test
    fun oneLongTurnIsNotASweep() {
        for (t in 0L..2000L step 100) assertFalse(detector.observe(2.0, t))
    }

    @Test
    fun slowMovementIsNotASweep() {
        var sign = 1
        for (t in 0L..3000L step 200) {
            assertFalse(detector.observe(0.5 * sign, t))
            sign = -sign
        }
    }

    @Test
    fun strokesTooFarApartAreNotASweep() {
        assertFalse(detector.observe(1.5, 0))
        assertFalse(detector.observe(-1.5, 2000))
        assertFalse(detector.observe(1.5, 4000))
    }

    @Test
    fun aSecondSweepNeedsFreshStrokes() {
        detector.observe(1.5, 0)
        detector.observe(-1.5, 300)
        assertTrue(detector.observe(1.5, 600))
        assertFalse(detector.observe(-1.5, 900))
        assertFalse(detector.observe(1.5, 1200))
        assertTrue(detector.observe(-1.5, 1500))
    }

    @Test
    fun aSearchLetsTheSameSubjectTickAgain() {
        val monitor = SubjectMonitor(settleFrames = 2, minGapMs = 1500)
        monitor.observe(true, 0)
        assertTrue(monitor.observe(true, 200))
        assertFalse(monitor.observe(true, 400))
        monitor.search()
        assertFalse(monitor.observe(true, 600))
        assertTrue(monitor.observe(true, 800))
    }
}
