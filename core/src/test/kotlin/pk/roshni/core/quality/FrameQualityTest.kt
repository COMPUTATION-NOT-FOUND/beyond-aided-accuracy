package pk.roshni.core.quality

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

/**
 * Backlog P2-08. Registry T-010.
 *
 * Synthetic frames with known properties. Real thresholds come from Spike B photos,
 * so these tests protect the ordering of checks and the direction of each measure,
 * not the exact cut points.
 */
class FrameQualityTest {
    private val quality = FrameQuality(step = 1)
    private val size = 64

    private fun frame(fill: (x: Int, y: Int) -> Int): LumaFrame {
        val pixels = ByteArray(size * size) { i -> fill(i % size, i / size).coerceIn(0, 255).toByte() }
        return LumaFrame(size, size, pixels)
    }

    private fun checkerboard(
        period: Int,
        dark: Int = 20,
        light: Int = 200,
    ) = frame { x, y -> if ((x / period + y / period) % 2 == 0) dark else light }

    @Test
    fun sharpHighContrastFrameIsUsable() {
        val verdict = quality.assess(checkerboard(4))
        assertNull(verdict.measures.toString(), verdict.problem)
        assertTrue(verdict.isUsable)
    }

    @Test
    fun darkFrameIsTooDark() {
        assertEquals(QualityProblem.TOO_DARK, quality.assess(frame { _, _ -> 10 }).problem)
    }

    /** D-096. A shine is a compact blown blob near the middle, with darker surface around it. */
    private fun withSpot(
        cx: Int = size / 2,
        cy: Int = size / 2,
        radius: Int = 8,
    ) = frame { x, y ->
        val dx = x - cx
        val dy = y - cy
        when {
            dx * dx + dy * dy <= radius * radius -> 255
            (x / 4 + y / 4) % 2 == 0 -> 60
            else -> 160
        }
    }

    @Test
    fun aCentredHotspotIsGlare() {
        val verdict = quality.assess(withSpot())
        assertEquals(QualityProblem.GLARE, verdict.problem)
        assertTrue(verdict.measures.glareFraction > 0.03)
    }

    @Test
    fun aBlownHalfIsTooBigToBeAShine() {
        val verdict = quality.assess(frame { x, _ -> if (x < size / 2) 255 else 120 })
        assertNotEquals(QualityProblem.GLARE, verdict.problem)
        assertTrue(verdict.measures.saturatedFraction > 0.4)
        assertEquals(0.0, verdict.measures.glareFraction, 0.0)
    }

    @Test
    fun aWhitePageIsNotGlare() {
        // A bright page with dark print, nothing blown.
        val page = frame { x, y -> if (y % 8 < 2 && x % 6 < 4) 30 else 240 }
        assertNotEquals(QualityProblem.GLARE, quality.assess(page).problem)
        // A page blown all over is bright, not a shine.
        assertNotEquals(QualityProblem.GLARE, quality.assess(frame { _, _ -> 255 }).problem)
    }

    @Test
    fun aBrightEdgeIsNotGlare() {
        val window =
            frame { x, y ->
                if (x < 8) {
                    255
                } else if ((x / 4 + y / 4) % 2 == 0) {
                    60
                } else {
                    160
                }
            }
        assertNotEquals(QualityProblem.GLARE, quality.assess(window).problem)
        assertNotEquals(QualityProblem.GLARE, quality.assess(withSpot(cx = 4, cy = 4)).problem)
    }

    @Test
    fun aSpeckIsNotGlare() {
        assertNotEquals(QualityProblem.GLARE, quality.assess(withSpot(radius = 2)).problem)
    }

    @Test
    fun aBloomWithNoFallOffIsNotGlare() {
        // A blown spot inside a near white surround is overexposure, not a reflection.
        val bloom =
            frame { x, y ->
                if (x in 24..40 &&
                    y in 24..40
                ) {
                    255
                } else if (x in 12..52 && y in 12..52) {
                    245
                } else {
                    60
                }
            }
        assertNotEquals(QualityProblem.GLARE, quality.assess(bloom).problem)
    }

    @Test
    fun smoothGradientIsBlur() {
        val verdict = quality.assess(frame { x, _ -> 60 + x * 2 })
        assertEquals(QualityProblem.BLUR, verdict.problem)
    }

    @Test
    fun flatGreyFrameIsBlurBeforeEmpty() {
        val verdict = quality.assess(frame { _, _ -> 128 })
        assertEquals(QualityProblem.BLUR, verdict.problem)
        assertEquals(0.0, verdict.measures.sharpness, 0.0)
        assertEquals(0.0, verdict.measures.contrast, 0.0)
    }

    @Test
    fun sharpNoiseWithNoContrastIsEmpty() {
        val random = Random(7)
        val verdict = FrameQuality(step = 1).assess(frame { _, _ -> 128 + random.nextInt(-8, 9) })
        assertEquals(QualityProblem.EMPTY, verdict.problem)
    }

    @Test
    fun sharpnessGrowsWithFinerDetail() {
        val coarse = quality.measure(checkerboard(16)).sharpness
        val fine = quality.measure(checkerboard(2)).sharpness
        assertTrue("fine $fine should exceed coarse $coarse", fine > coarse)
    }

    @Test
    fun contrastGrowsWithRange() {
        val low = quality.measure(checkerboard(4, dark = 100, light = 140)).contrast
        val high = quality.measure(checkerboard(4, dark = 20, light = 220)).contrast
        assertTrue(high > low)
    }

    @Test
    fun darkWinsOverEverythingElse() {
        val verdict = quality.assess(checkerboard(4, dark = 0, light = 30))
        assertEquals(QualityProblem.TOO_DARK, verdict.problem)
    }

    @Test
    fun subsamplingGivesSimilarMeanAndContrast() {
        val full = FrameQuality(step = 1).measure(checkerboard(8))
        val sampled = FrameQuality(step = 4).measure(checkerboard(8))
        assertEquals(full.meanLuma, sampled.meanLuma, 5.0)
        assertEquals(full.contrast, sampled.contrast, 5.0)
    }

    @Test
    fun frameRejectsWrongPixelCount() {
        assertThrows(IllegalArgumentException::class.java) { LumaFrame(4, 4, ByteArray(15)) }
        assertThrows(IllegalArgumentException::class.java) { LumaFrame(0, 4, ByteArray(0)) }
    }

    @Test
    fun provisionalThresholdsSaySo() {
        assertTrue(QualityThresholds.PROVISIONAL.source.contains("provisional"))
    }
}
