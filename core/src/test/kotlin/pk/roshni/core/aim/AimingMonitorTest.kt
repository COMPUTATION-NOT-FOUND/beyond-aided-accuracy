package pk.roshni.core.aim

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import pk.roshni.core.quality.QualityProblem

/**
 * Backlog P8-03. Registry T-023.
 *
 * Frames arrive every 200 ms. Ticks every 500 ms while usable, guidance once on
 * the change to unusable, nothing repeated, a single odd frame ignored.
 */
class AimingMonitorTest {
    private val good: QualityProblem? = null
    private val dark = QualityProblem.TOO_DARK
    private val blur = QualityProblem.BLUR

    private fun run(vararg frames: QualityProblem?): List<AimEvent?> {
        val monitor = AimingMonitor(tickIntervalMs = 500, settleFrames = 2)
        return frames.mapIndexed { i, p -> monitor.observe(p, i * 200L) }
    }

    @Test
    fun firstTickOnceTwoGoodFramesHaveSettled() {
        val events = run(good, good, good, good, good)
        assertNull(events[0])
        assertEquals(AimEvent.Tick, events[1])
        assertNull(events[2])
        assertNull(events[3])
        assertEquals(AimEvent.Tick, events[4])
    }

    @Test
    fun guidanceOnceWhenTheFrameGoesBad() {
        val events = run(good, good, dark, dark, dark, dark)
        assertEquals(AimEvent.Guidance(dark), events[3])
        assertNull(events[4])
        assertNull(events[5])
    }

    @Test
    fun singleBadFrameIsIgnored() {
        val events = run(good, good, blur, good, good, good)
        assertEquals(listOf<AimEvent?>(null), events.subList(2, 3))
        assertEquals(0, events.count { it is AimEvent.Guidance })
    }

    @Test
    fun ticksResumeWithoutSpeechWhenTheFrameRecovers() {
        val events = run(good, good, dark, dark, good, good, good, good)
        assertEquals(AimEvent.Guidance(dark), events[3])
        assertEquals(AimEvent.Tick, events[5])
        assertEquals(1, events.count { it is AimEvent.Guidance })
    }

    @Test
    fun startingBadSpeaksGuidanceOnceThenWaits() {
        val events = run(dark, dark, dark, blur, blur)
        assertNull(events[0])
        assertEquals(AimEvent.Guidance(dark), events[1])
        assertNull(events[2])
        // A different problem is a new state only once it settles, and the frame is still unusable, so no new speech.
        assertNull(events[3])
        assertNull(events[4])
    }

    @Test
    fun noTicksWhileUnusable() {
        val events = run(good, good, dark, dark, dark, dark, dark, dark)
        assertEquals(0, events.drop(4).count { it is AimEvent.Tick })
    }

    @Test
    fun resetForgetsState() {
        val monitor = AimingMonitor(tickIntervalMs = 500, settleFrames = 2)
        monitor.observe(good, 0)
        assertEquals(AimEvent.Tick, monitor.observe(good, 200))
        monitor.reset()
        assertNull(monitor.observe(good, 400))
        assertEquals(AimEvent.Tick, monitor.observe(good, 600))
    }
}
