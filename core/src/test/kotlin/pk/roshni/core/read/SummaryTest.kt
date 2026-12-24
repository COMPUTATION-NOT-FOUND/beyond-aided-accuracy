package pk.roshni.core.read

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SummaryTest {
    @Test
    fun `fact rows follow the heading in page order`() {
        val rows = listOf("Made in Pakistan", "Price: Rs 250", "Best before 12/05/2027", "Net weight 50 g")
        assertEquals(
            "Tea. Price: Rs 250. Best before 12/05/2027. Net weight 50 g",
            Summary.of("Tea", rows),
        )
    }

    @Test
    fun `a row that does not fit whole is skipped`() {
        val rows = listOf("Price: " + List(20) { "salt" }.joinToString(" "), "MRP Rs 90")
        assertEquals("Tea. MRP Rs 90", Summary.of("Tea", rows))
    }

    @Test
    fun `left over words go to the row most like the page`() {
        val rows =
            listOf(
                "Exam timetable for class nine",
                "Physics exam on Monday morning",
                "Chemistry exam on Tuesday morning",
                "Bring your own pens",
            )
        assertEquals("Notice. Physics exam on Monday morning", Summary.of("Notice", rows))
    }

    @Test
    fun `nothing beyond the heading gives no summary`() {
        assertNull(Summary.of("Notice", listOf("Bring your own pens", "Be on time")))
    }
}
