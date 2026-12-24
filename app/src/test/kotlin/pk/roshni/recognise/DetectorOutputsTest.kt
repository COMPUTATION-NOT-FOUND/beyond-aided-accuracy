package pk.roshni.recognise

import org.junit.Assert.assertEquals
import org.junit.Test

/** Backlog P4-13. Registry T-038. Outputs are told apart whatever order the runtime gives. */
class DetectorOutputsTest {
    private val boxes = FloatArray(8) { it / 10f }
    private val classes = floatArrayOf(46f, 66f)
    private val scores = floatArrayOf(0.61f, 0.54f)
    private val count = floatArrayOf(2f)

    @Test
    fun interpreterOrder() {
        val out = Outputs.sort(listOf(boxes, classes, scores, count))
        assertEquals(classes.toList(), out.classes.toList())
        assertEquals(scores.toList(), out.scores.toList())
        assertEquals(2, out.count)
    }

    @Test
    fun countFirstOrder() {
        val out = Outputs.sort(listOf(count, scores, classes, boxes))
        assertEquals(boxes.toList(), out.boxes.toList())
        assertEquals(classes.toList(), out.classes.toList())
        assertEquals(scores.toList(), out.scores.toList())
    }

    @Test
    fun onlyPersonAndBicycleStillSort() {
        val out = Outputs.sort(listOf(count, floatArrayOf(0.9f, 0.4f), floatArrayOf(0f, 1f), boxes))
        assertEquals(listOf(0f, 1f), out.classes.toList())
    }
}
