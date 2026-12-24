package pk.roshni.core.read

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.expiry.DateLabel
import pk.roshni.core.expiry.ExpiryDateParser
import java.time.LocalDate

class ReadingTest {
    private val parser = ExpiryDateParser(LocalDate.of(2026, 11, 6))

    private fun row(
        text: String,
        top: Int = 100,
        confidence: Float = 0.9f,
        height: Int = 30,
        left: Int = 100,
    ) = PrintedRow(
        listOf(
            PlacedLine(text, confidence, left.toFloat(), top.toFloat(), left + 600f, (top + height).toFloat()),
        ),
    )

    private fun fusion(vararg frames: List<PrintedRow>) = ReadingFusion().apply { frames.forEach(::add) }

    @Test
    fun `two good reads outvote one garbled read word by word`() {
        val rows =
            fusion(
                listOf(row("BEST BEFORe 13 MAR 2026", confidence = 0.95f)),
                listOf(row("BEST BEFORE 13 MAR 2028", confidence = 0.85f)),
                listOf(row("BEST BEFORE 13 MAR 2028", confidence = 0.85f)),
            ).rows()
        assertEquals(listOf("BEST BEFORE 13 MAR 2028"), rows.map { it.text })
    }

    @Test
    fun `a weak row seen once is noise and seen twice is kept`() {
        val first = listOf(row("Shan Foods"), row("JBS SESGLHE", 200, 0.5f), row("Korangi Industrial Area", 300, 0.6f))
        val second = listOf(row("Shan Foods"), row("Korangi Industrial Area", 300, 0.6f))
        val rows = fusion(first, second).rows().map { it.text }
        assertEquals(listOf("Shan Foods", "Korangi Industrial Area"), rows)
    }

    @Test
    fun `a row only other frames saw comes back in its place`() {
        val base =
            listOf(
                row("Shan Foods Private Limited"),
                row("Karachi Pakistan", 200),
                row("Ingredients salt and chilli", 400),
            )
        val other =
            listOf(row("Shan Foods Private Limited"), row("Karachi Pakistan", 200), row("Sector 23 Pakistan", 300))
        val rows = fusion(base, other, other).rows().map { it.text }
        assertEquals("Sector 23 Pakistan", rows[2])
    }

    @Test
    fun `a new page is told from the same page`() {
        val fusion = fusion(listOf(row("Shan Foods"), row("Karachi Pakistan", 200)))
        assertTrue(fusion.sameDocument(listOf(row("Shan Fods"), row("Karachi Pakistan", 200))))
        assertFalse(fusion.sameDocument(listOf(row("National White Karahi"), row("Net weight 40 grams", 200))))
        assertFalse(fusion.sameDocument(emptyList()))
    }

    @Test
    fun `no frames give no rows`() {
        assertEquals(emptyList<PrintedRow>(), ReadingFusion().rows())
        assertEquals(0f, ReadingFusion().supported())
    }

    @Test
    fun `dates are decided by votes and a tie has no winner`() {
        val vote = DateVote()
        vote.add(parser.parse("EXP 13 MAR 2026"))
        assertFalse(vote.agreed)
        vote.add(parser.parse("EXP 13 MAR 2028"))
        assertNull(vote.reading.best)
        vote.add(parser.parse("EXP 13 MAR 2028"))
        assertTrue(vote.agreed)
        assertEquals(LocalDate.of(2028, 3, 13), vote.reading.best?.lastDay())
    }

    @Test
    fun `a label read on one frame stays with the date`() {
        val vote = DateVote()
        vote.add(parser.parse("13 MAR 2028"))
        vote.add(parser.parse("EXP 13 MAR 2028"))
        assertEquals(DateLabel.EXPIRY, vote.reading.best?.label)
    }

    @Test
    fun `an expiry date beats a manufacture date with more votes`() {
        val vote = DateVote()
        repeat(3) { vote.add(parser.parse("MFG 14 MAR 2026")) }
        vote.add(parser.parse("EXP 13 MAR 2028"))
        assertEquals(LocalDate.of(2028, 3, 13), vote.reading.best?.lastDay())
        assertEquals(2, vote.reading.candidates.size)
    }

    @Test
    fun `junk goes and a short page is one part`() {
        val rows = listOf(row("Shan Foods"), row("lIl Jvaw xQz", 150), row("Karachi", 200))
        assertEquals(listOf("Shan Foods Karachi"), DocumentChunker.chunk(rows).parts)
    }

    @Test
    fun `the tallest short row is the heading and blocks stay apart`() {
        val rows =
            listOf(
                row("small print above the name", 50, height = 20),
                row("Chicken Karahi", 90, height = 60),
                row("Ingredients are salt and chilli and garlic and ginger", 170, height = 20),
                row("Manufactured by Shan Foods of Karachi in Pakistan", 500, height = 20),
            )
        val parts = DocumentChunker.chunk(rows).parts
        assertEquals("Chicken Karahi", parts.first())
        assertEquals(4, parts.size)
    }

    @Test
    fun `a long row is cut and a field row is not`() {
        val long = List(15) { "salt" }.joinToString(" ")
        val cut = DocumentChunker.chunk(listOf(row("Heading"), row(long, 140)))
        assertEquals(12, cut.parts[1].split(" ").size)
        val field = "Ingredients: " + List(14) { "salt" }.joinToString(" ")
        val whole = DocumentChunker.chunk(listOf(row("Heading"), row(field, 140)))
        assertEquals(15, whole.parts[1].split(" ").size)
    }

    @Test
    fun `a heading too long to say at once is cut like any row`() {
        val long = List(15) { "salt" }.joinToString(" ")
        val parts = DocumentChunker.chunk(listOf(row(long), row("Karachi Pakistan", 400))).parts
        assertEquals(listOf(12, 3, 2), parts.map { it.split(" ").size })
    }

    @Test
    fun `nothing readable gives no parts`() {
        assertEquals(emptyList<String>(), DocumentChunker.chunk(listOf(row("lIl Jvaw xQz"))).parts)
        assertEquals(emptyList<String>(), DocumentChunker.chunk(emptyList()).parts)
    }

    @Test
    fun `a session walks forward and repeats without reading again`() {
        val session = ReadSession(ReadDocument(listOf("one", "two")))
        assertEquals("one", session.current)
        assertEquals(1, session.remaining)
        assertEquals("two", session.next())
        assertEquals("two", session.current)
        assertEquals(2, session.number)
        assertNull(session.next())
        assertEquals("two", session.current)
    }

    @Test
    fun `a better read keeps the place`() {
        val session = ReadSession(ReadDocument(listOf("one", "tw0", "three")))
        session.next()
        session.refine(ReadDocument(listOf("one", "two", "three")))
        assertEquals("two", session.current)
        session.refine(ReadDocument(listOf("one")))
        assertEquals("one", session.current)
        session.refine(ReadDocument(emptyList()))
        assertEquals("one", session.current)
    }

    @Test
    fun `a long page gets a summary of its heading and facts`() {
        val rows =
            listOf(
                row("Shan Masala", 90, height = 60),
                row("Ingredients are salt and chilli and garlic and ginger", 170, height = 20),
                row("Net weight 50 g", 200, height = 20),
                row("Manufactured by Shan Foods of Karachi in Pakistan", 500, height = 20),
            )
        val document = DocumentChunker.chunk(rows)
        assertTrue(document.parts.size >= Summary.MIN_PARTS)
        assertEquals("Shan Masala. Net weight 50 g", document.summary)
    }

    @Test
    fun `a short page has no summary`() {
        val document = DocumentChunker.chunk(listOf(row("Heading"), row("Net weight 50 g", 140)))
        assertNull(document.summary)
    }

    @Test
    fun `a session starts on the summary and next goes to part one`() {
        val session = ReadSession(ReadDocument(listOf("one", "two", "three"), "sum"))
        assertTrue(session.onSummary)
        assertEquals("sum", session.current)
        assertEquals(3, session.remaining)
        assertEquals(0, session.number)
        assertEquals("one", session.next())
        assertFalse(session.onSummary)
        assertEquals(1, session.number)
    }

    @Test
    fun `a summary from a later frame is used only before moving`() {
        val session = ReadSession(ReadDocument(listOf("one", "two", "three")))
        session.refine(ReadDocument(listOf("one", "two", "three"), "sum"))
        assertEquals("sum", session.current)
        session.next()
        session.refine(ReadDocument(listOf("one", "two", "three"), "other"))
        assertEquals("one", session.current)
        val lost = ReadSession(ReadDocument(listOf("one", "two", "three"), "sum"))
        lost.refine(ReadDocument(listOf("one", "two")))
        assertEquals("one", lost.current)
    }

    @Test
    fun `an empty document has no session`() {
        assertThrows(IllegalArgumentException::class.java) { ReadSession(ReadDocument(emptyList())) }
    }
}
