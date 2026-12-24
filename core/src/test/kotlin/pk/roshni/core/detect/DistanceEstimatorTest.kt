package pk.roshni.core.detect

import org.junit.Assert.assertEquals
import org.junit.Test

/** Backlog P4-13, D-064. Registry T-041. */
class DistanceEstimatorTest {
    private fun box(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ) = Detection(1, 0.9f, top, left, bottom, right)

    @Test
    fun aChairFillingAThirdOfTheHeightIsAFewStepsAway() {
        // 0.9 m tall, a third of a 60 degree view is 20 degrees, about 2.6 m.
        val metres = DistanceEstimator.metres(1.0 / 3, 0.1, 0.9, 60.0, 0.75)!!
        assertEquals(2.55, metres, 0.1)
        assertEquals(DistanceBand.THREE_FOUR_STEPS, DistanceEstimator.band(box(0.4f, 0.3f, 0.5f, 0.633f), 0.9))
    }

    @Test
    fun aPersonFillingMostOfTheHeightIsCloseOrNear() {
        assertEquals(DistanceBand.ONE_TWO_STEPS, DistanceEstimator.band(box(0.3f, 0.1f, 0.6f, 0.9f), 1.65))
    }

    @Test
    fun aSmallCupInTheMiddleIsNear() {
        // 10 cm cup filling 15 percent of the height is about 0.6 m away.
        assertEquals(DistanceBand.NEAR, DistanceEstimator.band(box(0.45f, 0.4f, 0.55f, 0.55f), 0.1))
    }

    @Test
    fun aTinyCarIsFar() {
        assertEquals(DistanceBand.FAR, DistanceEstimator.band(box(0.4f, 0.45f, 0.5f, 0.5f), 1.5))
    }

    @Test
    fun aBoxSpanningTheWholeViewIsNear() {
        assertEquals(DistanceBand.NEAR, DistanceEstimator.band(box(0.2f, 0f, 0.6f, 1f), 1.65))
    }

    @Test
    fun withoutASizeTheShareOfTheFrameDecides() {
        assertEquals(DistanceBand.NEAR, DistanceEstimator.band(box(0.1f, 0.1f, 0.8f, 0.8f), null))
        assertEquals(DistanceBand.ONE_TWO_STEPS, DistanceEstimator.band(box(0.3f, 0.3f, 0.7f, 0.7f), null))
        assertEquals(DistanceBand.FAR, DistanceEstimator.band(box(0.45f, 0.45f, 0.5f, 0.5f), null))
    }
}
