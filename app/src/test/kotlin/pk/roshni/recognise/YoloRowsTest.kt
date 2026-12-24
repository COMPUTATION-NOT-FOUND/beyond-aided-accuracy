package pk.roshni.recognise

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import pk.roshni.core.detect.Detection

/** A retrained YOLO detector's rows become the same boxes Explore already uses. */
@RunWith(RobolectricTestRunner::class)
class YoloRowsTest {
    @Test
    fun theFinderCanKeepBoxesThatOverlapMore() {
        val rows = floatArrayOf(0f, 0f, 0.5f, 1f, 0.9f, 0f, 0f, 0f, 0.4f, 1f, 0.8f, 0f)
        assertEquals(1, YoloRows.decode(rows, 320).size)
        assertEquals(2, YoloRows.decode(rows, 320, limit = 0.9f).size)
    }

    @Test
    fun fractionRowsBecomeBoxesAndPaddingIsDropped() {
        val rows =
            floatArrayOf(
                0.1f,
                0.2f,
                0.5f,
                0.6f,
                0.83f,
                41f,
                0.6f,
                0.1f,
                0.9f,
                0.4f,
                0.47f,
                0f,
                0f,
                0f,
                0f,
                0f,
                0f,
                0f,
            )
        val boxes = YoloRows.decode(rows, 320)
        assertEquals(2, boxes.size)
        val cup = boxes[0]
        assertEquals(41, cup.classIndex)
        assertEquals(0.83f, cup.score)
        assertEquals(0.1f, cup.left)
        assertEquals(0.2f, cup.top)
        assertEquals(0.5f, cup.right)
        assertEquals(0.6f, cup.bottom)
    }

    @Test
    fun pixelRowsAreScaledToFractions() {
        val box = YoloRows.decode(floatArrayOf(32f, 64f, 160f, 320f, 0.7f, 2f), 320).single()
        assertEquals(0.1f, box.left, 1e-6f)
        assertEquals(0.2f, box.top, 1e-6f)
        assertEquals(0.5f, box.right, 1e-6f)
        assertEquals(1f, box.bottom, 1e-6f)
    }

    @Test
    fun overlappingBoxesOfOneClassKeepOnlyTheBest() {
        val rows =
            floatArrayOf(
                0.10f,
                0.10f,
                0.50f,
                0.50f,
                0.70f,
                3f,
                0.12f,
                0.11f,
                0.52f,
                0.50f,
                0.90f,
                3f,
                0.12f,
                0.11f,
                0.52f,
                0.50f,
                0.60f,
                7f,
                0.60f,
                0.60f,
                0.90f,
                0.90f,
                0.50f,
                3f,
            )
        val boxes = YoloRows.decode(rows, 320)
        assertEquals(listOf(0.90f, 0.60f, 0.50f), boxes.map { it.score })
        assertEquals(listOf(3, 7, 3), boxes.map { it.classIndex })
    }

    @Test
    fun candidatesUnderTheFloorAreDropped() {
        val rows =
            floatArrayOf(
                0.1f,
                0.1f,
                0.4f,
                0.4f,
                0.24f,
                1f,
                0.5f,
                0.5f,
                0.9f,
                0.9f,
                0.26f,
                1f,
            )
        assertEquals(listOf(0.26f), YoloRows.decode(rows, 320).map { it.score })
    }

    @Test
    fun overlapIsIntersectionOverUnion() {
        val a = Detection(classIndex = 0, score = 1f, top = 0f, left = 0f, bottom = 1f, right = 0.5f)
        val b = Detection(classIndex = 0, score = 1f, top = 0f, left = 0.25f, bottom = 1f, right = 0.75f)
        assertEquals(1f / 3f, YoloRows.overlap(a, b), 1e-6f)
        assertEquals(0f, YoloRows.overlap(a, a.copy(left = 0.6f, right = 0.9f)), 1e-6f)
    }

    @Test
    fun metadataDefaultsToTheCurrentModelOnTheCpu() {
        val json =
            JSONObject(
                """{"labels":["cup"],"names":{},"model_digest":"x","file":"o.tflite",
                "input_size":320,"min_score":0.4,"high_score":0.6}""",
            )
        val metadata = LiteRtDetector.parse(json)
        assertEquals("efficientdet", metadata.format)
        assertEquals("cpu", metadata.accelerator)
        val yolo = LiteRtDetector.parse(json.put("format", "yolo").put("accelerator", "gpu"))
        assertEquals("yolo", yolo.format)
        assertEquals("gpu", yolo.accelerator)
    }
}
