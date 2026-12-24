package pk.roshni.core.aim

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.quality.LumaFrame

/** D-080. The frame check sees detail in the middle of the frame and ticks once on arrival. */
class SubjectCheckTest {
    private fun frame(luma: (Int, Int) -> Int): LumaFrame {
        val pixels = ByteArray(SIZE * SIZE)
        for (y in 0 until SIZE) for (x in 0 until SIZE) pixels[y * SIZE + x] = luma(x, y).toByte()
        return LumaFrame(SIZE, SIZE, pixels)
    }

    private fun stripes(
        x: Int,
        y: Int,
    ) = if ((x / STRIPE + y / STRIPE) % 2 == 0) DARK else LIGHT

    private fun inMiddle(
        x: Int,
        y: Int,
    ) = x in MIDDLE && y in MIDDLE

    @Test
    fun aFlatFrameHoldsNothing() {
        val flat = frame { _, _ -> LIGHT }
        assertEquals(0.0, SubjectCheck.busyFraction(flat), 0.0)
        assertFalse(SubjectCheck.present(flat))
    }

    @Test
    fun printInTheMiddleIsASubject() {
        val print = frame { x, y -> if (inMiddle(x, y)) stripes(x, y) else LIGHT }
        assertTrue(SubjectCheck.present(print))
    }

    @Test
    fun detailOnlyAtTheEdgeIsNotASubject() {
        val edge = frame { x, y -> if (x < EDGE || y < EDGE) stripes(x, y) else LIGHT }
        assertFalse(SubjectCheck.present(edge))
    }

    @Test
    fun aSmallSubjectInOneCornerOfTheMiddleIsNotEnough() {
        val small = frame { x, y -> if (x in SMALL && y in SMALL) stripes(x, y) else LIGHT }
        assertFalse(SubjectCheck.present(small))
    }

    @Test
    fun aTinyFrameIsNeverASubject() {
        assertFalse(SubjectCheck.present(LumaFrame(2, 2, ByteArray(4))))
    }

    @Test
    fun theMonitorTicksOnceWhenASubjectSettles() {
        val monitor = SubjectMonitor(settleFrames = 2, minGapMs = 1000)
        assertFalse(monitor.observe(true, 0))
        assertTrue(monitor.observe(true, 200))
        assertFalse(monitor.observe(true, 400))
        assertFalse(monitor.observe(true, 5000))
    }

    @Test
    fun theMonitorTicksAgainAfterTheSubjectLeftAndCameBack() {
        val monitor = SubjectMonitor(settleFrames = 2, minGapMs = 1000)
        monitor.observe(true, 0)
        assertTrue(monitor.observe(true, 200))
        monitor.observe(false, 400)
        monitor.observe(false, 600)
        assertFalse(monitor.observe(true, 2000))
        assertTrue(monitor.observe(true, 2200))
    }

    @Test
    fun oneMissedFrameDoesNotTickAgain() {
        val monitor = SubjectMonitor(settleFrames = 2, minGapMs = 1000)
        monitor.observe(true, 0)
        assertTrue(monitor.observe(true, 200))
        monitor.observe(false, 400)
        assertFalse(monitor.observe(true, 3000))
        assertFalse(monitor.observe(true, 3200))
    }

    @Test
    fun ticksKeepAGapBetweenThem() {
        val monitor = SubjectMonitor(settleFrames = 1, minGapMs = 1000)
        assertTrue(monitor.observe(true, 0))
        monitor.observe(false, 100)
        assertFalse(monitor.observe(true, 200))
        monitor.observe(false, 300)
        assertTrue(monitor.observe(true, 1200))
    }

    private companion object {
        const val SIZE = 120
        const val STRIPE = 2
        const val DARK = 20
        const val LIGHT = 220
        const val EDGE = 16
        val MIDDLE = 30 until 90
        val SMALL = 26 until 44
    }
}
