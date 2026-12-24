package pk.roshni.core.detect

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** Backlog P4-13, D-058. Registry T-038. */
class DetectionPickerTest {
    private fun box(
        classIndex: Int,
        score: Float,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ) = Detection(classIndex, score, top, left, bottom, right)

    @Test
    fun aBoxFillingTheFrameIsTheBackgroundNotTheItem() {
        val table = box(66, 0.61f, 0f, 0f, 1f, 1f)
        val cup = box(46, 0.54f, 0.3f, 0.3f, 0.7f, 0.8f)
        assertEquals(cup, DetectionPicker.pick(listOf(table, cup), minScore = 0.4f))
    }

    @Test
    fun weakBoxesAreIgnored() {
        assertNull(DetectionPicker.pick(listOf(box(1, 0.3f, 0.4f, 0.4f, 0.6f, 0.6f)), minScore = 0.4f))
    }

    @Test
    fun theCentreWinsBetweenEqualScores() {
        val edge = box(1, 0.6f, 0f, 0f, 0.2f, 0.2f)
        val middle = box(2, 0.6f, 0.4f, 0.4f, 0.6f, 0.6f)
        assertEquals(middle, DetectionPicker.pick(listOf(edge, middle), minScore = 0.4f))
    }

    @Test
    fun aStrongBoxAtTheEdgeBeatsAWeakOneInTheMiddle() {
        val edge = box(1, 0.9f, 0.75f, 0.4f, 0.95f, 0.6f)
        val middle = box(2, 0.45f, 0.4f, 0.4f, 0.6f, 0.6f)
        assertEquals(edge, DetectionPicker.pick(listOf(edge, middle), minScore = 0.4f))
    }

    @Test
    fun disallowedClassesAreSkipped() {
        val unnamed = box(11, 0.9f, 0.4f, 0.4f, 0.6f, 0.6f)
        val named = box(46, 0.5f, 0.4f, 0.4f, 0.6f, 0.6f)
        assertEquals(named, DetectionPicker.pick(listOf(unnamed, named), minScore = 0.4f) { it.classIndex != 11 })
    }

    @Test
    fun placeSplitsTheFrameIntoLeftAheadRight() {
        assertEquals(Place.LEFT, DetectionPicker.place(box(1, 1f, 0f, 0f, 0.5f, 1f)))
        assertEquals(Place.AHEAD, DetectionPicker.place(box(1, 1f, 0.3f, 0f, 0.7f, 1f)))
        assertEquals(Place.RIGHT, DetectionPicker.place(box(1, 1f, 0.5f, 0f, 1f, 1f)))
    }
}
