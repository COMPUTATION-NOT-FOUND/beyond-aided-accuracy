package pk.roshni.core.ocr

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.image.RgbaFrame
import kotlin.math.abs

/**
 * PP-OCRv6's model free parts, checked against the same cases as
 * training/tests/test_ocr.py, so the phone and the reference agree.
 */
class PaddleOcrTest {
    private fun map(
        w: Int,
        h: Int,
        fill: (Int, Int) -> Float,
    ) = FloatArray(w * h) { fill(it % w, it / w) }

    @Test
    fun oneRegionBecomesOneBoxGrownByTheUnclipDistance() {
        val prob = map(128, 64) { x, y -> if (x in 10 until 70 && y in 20 until 30) 0.9f else 0f }
        val box = PaddleOcr.boxes(prob, 128, 64, 2f, 2f).single()
        // Pixel centres span 59 by 9, so the rectangle is 59 by 9 before growing.
        val d = 59f * 9f * 1.4f / (2 * (59f + 9f))
        assertEquals((10 - d) * 2, box.corners[0], 0.01f)
        assertEquals((20 - d) * 2, box.corners[1], 0.01f)
        assertEquals((69 + d) * 2, box.corners[4], 0.01f)
        assertEquals((29 + d) * 2, box.corners[5], 0.01f)
        assertEquals(0.9f, box.score, 1e-4f)
    }

    @Test
    fun faintThinAndEmptyRegionsAreDropped() {
        val prob =
            map(64, 64) { x, y ->
                when {
                    x in 5 until 40 && y in 5 until 15 -> 0.35f
                    x in 5 until 40 && y in 30 until 32 -> 0.95f
                    else -> 0f
                }
            }
        assertTrue(PaddleOcr.boxes(prob, 64, 64, 1f, 1f).isEmpty())
    }

    @Test
    fun slantedLineGetsASlantedBox() {
        // A band four pixels thick from (10, 20) to (80, 55), slope one half.
        val prob = map(100, 100) { x, y -> if (x in 10..80 && abs(y - (20 + (x - 10) / 2f)) <= 2f) 0.9f else 0f }
        val box = PaddleOcr.boxes(prob, 100, 100, 1f, 1f).single()
        val dx = box.corners[2] - box.corners[0]
        val dy = box.corners[3] - box.corners[1]
        assertEquals(0.5f, dy / dx, 0.05f)
        assertTrue(box.height < 15f)
    }

    @Test
    fun ctcCollapsesRepeatsAndKeepsOnlyAllowedCharacters() {
        val classes = 5
        // Class 4 is a character outside the map and never wins even when it scores highest.
        val steps = listOf(1, 1, 0, 1, 2, 0, 4)
        val probs = FloatArray(steps.size * classes)
        for ((t, k) in steps.withIndex()) probs[t * classes + k] = 0.8f
        probs[6 * classes + 2] = 0.3f
        val (text, confidence) = PaddleOcr.ctc(probs, 0, steps.size, classes, mapOf(1 to 'a', 2 to 'b', 3 to 'c'))
        assertEquals("aabb", text)
        assertEquals((0.8f * 3 + 0.3f) / 4, confidence, 1e-6f)
    }

    @Test
    fun recInputIsHeight48WidthFromAspectAndPaddedWithZeros() {
        val white = RgbaFrame(400, 100, ByteArray(400 * 100 * 4) { 255.toByte() })
        val wide = OcrBox(floatArrayOf(0f, 0f, 400f, 0f, 400f, 50f, 0f, 50f), 1f)
        val small = OcrBox(floatArrayOf(0f, 0f, 48f, 0f, 48f, 48f, 0f, 48f), 1f)
        val (tensor, width) = PaddleOcr.recInput(white, listOf(wide, small))
        assertEquals(384, width)
        val plane = 48 * width
        assertEquals(1f, tensor[0], 1e-5f)
        assertEquals(1f, tensor[3 * plane + 47], 1e-5f)
        assertEquals(0f, tensor[3 * plane + 48], 0f)
    }

    @Test
    fun tallBoxesAreReadTurned() {
        val tall = OcrBox(floatArrayOf(0f, 0f, 20f, 0f, 20f, 100f, 0f, 100f), 1f)
        assertEquals(240, PaddleOcr.cropWidth(tall))
    }

    @Test
    fun detInputSidesAreMultiplesOf32AndScaleBack() {
        val frame = RgbaFrame(640, 480, ByteArray(640 * 480 * 4))
        val input = PaddleOcr.detInput(frame, 960)
        assertEquals(960, input.width)
        assertEquals(736, input.height)
        assertEquals(3 * 960 * 736, input.tensor.size)
        assertEquals(640f / 960, input.scaleX, 1e-6f)
        // Black is below the mean, so every value is negative, blue plane first.
        assertEquals(-0.485f / 0.229f, input.tensor[0], 1e-4f)
    }

    @Test
    fun readingOrderIsRowsThenLeftToRight() {
        fun box(
            x: Float,
            y: Float,
        ) = OcrBox(floatArrayOf(x, y, x + 50, y, x + 50, y + 10, x, y + 10), 1f)
        val ordered = PaddleOcr.readingOrder(listOf(box(100f, 41f), box(0f, 40f), box(0f, 2f)))
        assertEquals(listOf(2f, 40f, 41f), ordered.map { it.top })
    }
}
