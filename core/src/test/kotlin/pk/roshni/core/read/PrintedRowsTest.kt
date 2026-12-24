package pk.roshni.core.read

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import pk.roshni.core.expiry.DateLabel
import pk.roshni.core.expiry.ExpiryDateParser
import java.time.LocalDate

class PrintedRowsTest {
    private val parser = ExpiryDateParser(LocalDate.of(2026, 11, 6))

    private fun line(
        left: Int,
        top: Int,
        right: Int,
        bottom: Int,
        text: String,
    ) = PlacedLine(text, 1f, left.toFloat(), top.toFloat(), right.toFloat(), bottom.toFloat())

    /** Read off clip 183428 frame 0040, a tilted stamp the detector cut into eight boxes. */
    private val cutStamp =
        listOf(
            line(101, 744, 268, 788, "MFG DATE"),
            line(318, 758, 389, 788, ":14"),
            line(382, 759, 461, 793, "MAR"),
            line(565, 759, 809, 805, "CM#03 03:29"),
            line(93, 764, 566, 828, "Best Before:13 MAR 2028"),
            line(472, 764, 556, 794, "2026"),
            line(558, 775, 972, 843, "0926 B.N0:400003211"),
            line(949, 802, 989, 840, "14"),
        )

    /** Frame 0042 of the same clip, where the year of the best before date is its own box. */
    private val cutYear =
        listOf(
            line(640, 745, 865, 777, "CM#03 03:29"),
            line(196, 747, 352, 779, "MFG DATE"),
            line(465, 748, 538, 778, "MAR"),
            line(547, 749, 631, 775, "2026"),
            line(422, 753, 462, 773, "14"),
            line(635, 756, 1050, 820, "0926 B.NO:4000032114"),
            line(191, 765, 561, 811, "Best Before:13 MAR"),
            line(539, 765, 638, 807, "2028"),
        )

    private fun assertStamp(lines: List<PlacedLine>) {
        val reading = parser.parse(PrintedRows.stampText(PrintedRows.group(lines)))
        val best = requireNotNull(reading.best)
        assertEquals(LocalDate.of(2028, 3, 13), best.lastDay())
        assertEquals(DateLabel.EXPIRY, best.label)
        val made = reading.candidates.single { it.label == DateLabel.MANUFACTURE }
        assertEquals(LocalDate.of(2026, 3, 14), made.lastDay())
    }

    @Test
    fun `a stamp cut into pieces gives both its dates back`() {
        assertStamp(cutStamp)
        assertStamp(cutYear)
    }

    @Test
    fun `lines that sit on two tilted rows stay on their own rows`() {
        val rows = PrintedRows.group(cutYear).map { it.text }
        assertEquals("MFG DATE 14 MAR 2026 CM#03 03:29", rows[0])
        assertEquals("Best Before:13 MAR 2028 0926 B.NO:4000032114", rows[1])
    }

    @Test
    fun `a sideways stamp reads in the order it was printed`() {
        // Each box turned a quarter, so the first printed row is the rightmost column.
        val sideways =
            listOf(
                line(370, 441, 440, 667, "MFG DATE"),
                line(372, 690, 440, 760, "14"),
                line(374, 780, 440, 880, "MAR"),
                line(376, 900, 442, 1040, "2026"),
                line(280, 430, 350, 800, "Best Before:13"),
                line(284, 820, 352, 920, "MAR"),
                line(286, 940, 354, 1090, "2028"),
            )
        val rows = PrintedRows.group(sideways).map { it.text }
        assertEquals(listOf("MFG DATE 14 MAR 2026", "Best Before:13 MAR 2028"), rows)
    }

    @Test
    fun `a label alone above a date reaches that date`() {
        val lines =
            listOf(
                line(100, 100, 220, 140, "MFG"),
                line(400, 100, 520, 140, "EXP"),
                line(100, 160, 300, 200, "14/03/26"),
                line(400, 160, 600, 200, "13/03/28"),
            )
        val best = parser.parse(PrintedRows.stampText(PrintedRows.group(lines))).best
        assertEquals(LocalDate.of(2028, 3, 13), best?.lastDay())
    }

    @Test
    fun `the words manufactured by are not a date label on their own line`() {
        assertEquals(false, ExpiryDateParser.isOnlyALabel("MANUFACTURED BY:"))
        assertEquals(true, ExpiryDateParser.isOnlyALabel("Best Before:"))
        assertEquals(true, ExpiryDateParser.isOnlyALabel("MFG. DATE"))
    }

    @Test
    fun `no lines give no rows`() {
        assertEquals(emptyList<PrintedRow>(), PrintedRows.group(emptyList()))
        assertNull(parser.parse(PrintedRows.stampText(emptyList())).best)
    }
}
