package pk.roshni.core.expiry

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDate

/**
 * Backlog P5-02. Registry T-004.
 *
 * Each row is one piece of recognised text and what the parser must return.
 * The parser never guesses day and month order, so ambiguous rows expect two
 * candidates and no best. Today is fixed so year windows are stable.
 */
class ExpiryDateParserTest {
    private val today = LocalDate.of(2026, 9, 20)
    private val parser = ExpiryDateParser(today)

    private fun d(
        year: Int,
        month: Int,
        day: Int?,
    ) = Triple(year, month, day)

    private fun single(text: String): DateCandidate {
        val reading = parser.parse(text)
        assertEquals("candidates for '$text': ${reading.candidates}", 1, reading.candidates.size)
        return reading.candidates.single()
    }

    private fun assertDate(
        text: String,
        expected: Triple<Int, Int, Int?>,
        label: DateLabel = DateLabel.NONE,
    ) {
        val c = single(text)
        assertEquals("'$text'", expected, d(c.year, c.month, c.day))
        assertEquals("'$text' label", label, c.label)
        assertEquals("'$text' ambiguous", false, c.ambiguous)
        assertEquals("'$text' best", c, parser.parse(text).best)
    }

    private fun assertAmbiguous(
        text: String,
        first: Triple<Int, Int, Int?>,
        second: Triple<Int, Int, Int?>,
    ) {
        val reading = parser.parse(text)
        assertEquals("'$text'", 2, reading.candidates.size)
        assertTrue("'$text' flagged", reading.candidates.all { it.ambiguous })
        assertEquals("'$text'", listOf(first, second), reading.candidates.map { d(it.year, it.month, it.day) })
        assertNull("'$text' must not pick", reading.best)
    }

    private fun assertNothing(text: String) {
        val reading = parser.parse(text)
        assertTrue("'$text' should find nothing, got ${reading.candidates}", reading.isEmpty)
        assertNull(reading.best)
    }

    // Unambiguous numeric forms. Day above twelve fixes the order.

    @Test fun ddmmyyyySlash() = assertDate("EXP 25/04/2026", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun ddmmyySlash() = assertDate("EXP 25/04/26", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun ddmmyyDash() = assertDate("EXP 25-04-26", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun ddmmyyDot() = assertDate("EXP 25.04.26", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun ddmmyyyyDot() = assertDate("25.04.2026", d(2026, 4, 25))

    @Test fun mmddyyyyWhenDayAboveTwelveInSecondPlace() = assertDate("04/25/2026", d(2026, 4, 25))

    @Test fun singleDigitDayAboveTwelve() = assertDate("EXP 25/4/26", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun isoDate() = assertDate("2026-04-25", d(2026, 4, 25))

    @Test fun isoDateWithExpLabel() = assertDate("EXP DATE 2026-04-25", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun thirtyFirstOfMonthWithThirtyOneDays() = assertDate("31/03/2026", d(2026, 3, 31))

    @Test fun leapDay() = assertDate("29/02/2028", d(2028, 2, 29))

    // Ambiguous numeric forms. Both readings returned, best is null.

    @Test fun ambiguousBothUnderThirteen() = assertAmbiguous("12/04/2026", d(2026, 4, 12), d(2026, 12, 4))

    @Test fun ambiguousTwoDigitYear() = assertAmbiguous("EXP 05/06/26", d(2026, 6, 5), d(2026, 5, 6))

    @Test fun ambiguousWithDots() = assertAmbiguous("01.02.2027", d(2027, 2, 1), d(2027, 1, 2))

    @Test fun ambiguousSingleDigits() = assertAmbiguous("EXP 5/4/26", d(2026, 4, 5), d(2026, 5, 4))

    @Test fun labelDoesNotReachPastAnEarlierDate() {
        val reading = parser.parse("MFD 15/01/2026  15/01/2027")
        assertEquals(listOf(DateLabel.MANUFACTURE, DateLabel.NONE), reading.candidates.map { it.label })
    }

    @Test fun letterOAtTheStartOfADayIsFixed() = assertAmbiguous("O5/O4/2026", d(2026, 4, 5), d(2026, 5, 4))

    @Test fun sameDayAndMonthIsNotAmbiguous() = assertDate("06/06/2026", d(2026, 6, 6))

    // Month and year only. Day is null and the candidate covers the whole month.

    @Test fun mmyy() = assertDate("EXP 04/26", d(2026, 4, null), DateLabel.EXPIRY)

    @Test fun mmyyyy() = assertDate("EXP 04/2026", d(2026, 4, null), DateLabel.EXPIRY)

    @Test fun mmyyDash() = assertDate("BEST BEFORE 12-27", d(2027, 12, null), DateLabel.EXPIRY)

    @Test fun monthOnlyLastDayIsEndOfMonth() {
        assertEquals(LocalDate.of(2026, 2, 28), single("02/2026").lastDay())
    }

    // Named months.

    @Test fun ddMmmYyyy() = assertDate("EXP 25 APR 2026", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun ddMmmYy() = assertDate("25 APR 26", d(2026, 4, 25))

    @Test fun ddMmmYyyyNoSpaces() = assertDate("25APR2026", d(2026, 4, 25))

    @Test fun ddMmmYyyyDashes() = assertDate("25-APR-2026", d(2026, 4, 25))

    @Test fun ddFullMonthYyyy() = assertDate("25 April 2026", d(2026, 4, 25))

    @Test fun ddMmmYyyyLowerCase() = assertDate("exp 25 apr 2026", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun mmmYyyy() = assertDate("BEST BEFORE APR 2026", d(2026, 4, null), DateLabel.EXPIRY)

    @Test fun mmmYy() = assertDate("BB APR 26", d(2026, 4, null), DateLabel.EXPIRY)

    @Test fun fullMonthYyyy() = assertDate("September 2027", d(2027, 9, null))

    @Test fun mmmDdYyyyAmericanOrder() = assertDate("APR 25, 2026", d(2026, 4, 25))

    @Test fun mmmDdYyyyNoComma() = assertDate("Apr 25 2026", d(2026, 4, 25))

    @Test fun septAbbreviation() = assertDate("SEPT 2027", d(2027, 9, null))

    @Test fun namedMonthNeverAmbiguous() = assertDate("12 APR 2026", d(2026, 4, 12))

    // Labels.

    @Test fun expiryLabelVariants() {
        for (label in listOf(
            "EXP",
            "EXP.",
            "EXP:",
            "EXPIRY",
            "EXPIRES",
            "EXP DATE",
            "BEST BEFORE",
            "BEST BY",
            "BBE",
            "USE BY",
            "USE BEFORE",
        )) {
            assertEquals(label, DateLabel.EXPIRY, single("$label 25/04/2026").label)
        }
    }

    @Test fun manufactureLabelVariants() {
        for (label in listOf("MFG", "MFD", "MANUFACTURED", "PKD", "PACKED", "PROD", "DOM")) {
            assertEquals(label, DateLabel.MANUFACTURE, single("$label 25/04/2026").label)
        }
    }

    @Test fun productOfPakistanIsNotAManufactureLabel() = assertDate("PRODUCT OF PAKISTAN 25/04/2026", d(2026, 4, 25))

    @Test fun labelTooFarAwayIsIgnored() = assertDate("EXP some other words in between 25/04/2026", d(2026, 4, 25))

    @Test fun nearestLabelWins() {
        val reading = parser.parse("MFG 25/01/2026 EXP 25/01/2027")
        assertEquals(listOf(DateLabel.MANUFACTURE, DateLabel.EXPIRY), reading.candidates.map { it.label })
        assertEquals(d(2027, 1, 25), reading.best!!.let { d(it.year, it.month, it.day) })
    }

    @Test fun labelOnPreviousLineStillCounts() = assertDate("EXP\n25/04/2026", d(2026, 4, 25), DateLabel.EXPIRY)

    // Choosing best.

    @Test fun manufactureAndUnlabelledPicksTheOther() {
        val reading = parser.parse("MFD 15/01/2026  15/01/2027")
        assertEquals(2, reading.candidates.size)
        assertEquals(d(2027, 1, 15), reading.best!!.let { d(it.year, it.month, it.day) })
    }

    @Test fun twoUnlabelledDatesDoNotPick() {
        val reading = parser.parse("15/01/2026 15/01/2027")
        assertEquals(2, reading.candidates.size)
        assertNull(reading.best)
    }

    @Test fun twoExpiryLabelsDoNotPick() {
        val reading = parser.parse("EXP 15/01/2026 EXP 15/01/2027")
        assertEquals(2, reading.candidates.size)
        assertNull(reading.best)
    }

    @Test fun expiryLabelledAmbiguousDoesNotPick() {
        val reading = parser.parse("EXP 03/04/2026")
        assertEquals(2, reading.candidates.size)
        assertNull(reading.best)
    }

    @Test fun manufactureAndAmbiguousOtherDoesNotPick() {
        val reading = parser.parse("MFG 15/01/2026 03/04/2027")
        assertEquals(3, reading.candidates.size)
        assertNull(reading.best)
    }

    @Test fun threeDatesDoNotPick() {
        assertNull(parser.parse("15/01/2026 15/01/2027 15/01/2028").best)
    }

    // OCR slips.

    @Test fun letterOForZeroInDay() = assertDate("EXP 25/O4/2026", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun letterOForZeroInYear() = assertDate("EXP 25/04/2O26", d(2026, 4, 25), DateLabel.EXPIRY)

    @Test fun lowerOForZero() = assertDate("25/o4/2026", d(2026, 4, 25))

    @Test fun letterIForOne() = assertDate("EXP 25/I1/2026", d(2026, 11, 25), DateLabel.EXPIRY)

    @Test fun lowerLForOne() = assertDate("25/l1/2026", d(2026, 11, 25))

    @Test fun pipeForOne() = assertDate("25/|1/2026", d(2026, 11, 25))

    @Test fun letterOInsideWordIsLeftAlone() = assertDate("Olpers 25/04/2026", d(2026, 4, 25))

    @Test fun surroundingNoise() = assertDate("LOT 4471B EXP:25/04/2026 PKR 250", d(2026, 4, 25), DateLabel.EXPIRY)

    // Nothing found, and things that look like dates but are not.

    @Test fun emptyText() = assertNothing("")

    @Test fun noDigits() = assertNothing("Olpers full cream milk")

    @Test fun priceIsNotADate() = assertNothing("Rs 250")

    @Test fun phoneNumberIsNotADate() = assertNothing("021 111 222 333")

    @Test fun invalidMonth() = assertNothing("25/13/2026")

    @Test fun invalidDayForMonth() = assertNothing("31/04/2026")

    @Test fun nonLeapYearFebruaryTwentyNine() = assertNothing("29/02/2027")

    @Test fun yearTooFarInThePast() = assertNothing("25/04/1998")

    @Test fun yearTooFarInTheFuture() = assertNothing("25/04/2060")

    @Test fun batchCodeWithSlashesIsNotADate() = assertNothing("B/99/00")

    @Test fun weightIsNotADate() = assertNothing("NET WT 500g")

    // Source substring is kept exactly.

    @Test fun sourceIsTheMatchedSubstring() {
        assertEquals("25/04/2026", single("EXP 25/04/2026 LOT 1").source)
    }

    @Test fun sourceKeepsOcrSlipCorrected() {
        assertEquals("25/04/2026", single("EXP 25/O4/2026").source)
    }

    @Test
    fun `whole dates written the long way are read`() {
        assertDate("15 July 2026", d(2026, 7, 15))
        assertDate("15th July 2026", d(2026, 7, 15))
        assertDate("15TH JULY 2026", d(2026, 7, 15))
        assertDate("15th of July 2026", d(2026, 7, 15))
        assertDate("July 15th, 2026", d(2026, 7, 15))
        assertDate("EXP 2026/07/15", d(2026, 7, 15), DateLabel.EXPIRY)
        assertDate("15 07 2026", d(2026, 7, 15))
    }

    @Test
    fun `the L of July misread as I is still July`() {
        assertDate("15 JUI 2026", d(2026, 7, 15))
    }

    @Test
    fun `a word that only starts like a month is not a month`() {
        assertTrue(parser.parse("Marinade 20").isEmpty)
        assertTrue(parser.parse("MARKET 2026").isEmpty)
        assertTrue(parser.parse("Decide 2027").isEmpty)
    }

    @Test
    fun `pieces joined with two spaces are still one date`() {
        assertEquals(LocalDate.of(2028, 3, 13), parser.parse("Best Before:13 MAR  2028").best?.lastDay())
    }

    @Test
    fun `one stamp printed twice is one date and keeps its best`() {
        val reading = parser.parse("EXP 13 MAR 2028\nEXP 13/03/2028")
        assertEquals(1, reading.candidates.size)
        assertEquals(LocalDate.of(2028, 3, 13), reading.best?.lastDay())
    }

    @Test
    fun `a manufacturing date label counts as manufacture`() {
        assertDate("MANUFACTURING DATE 14 MAR 2026", d(2026, 3, 14), DateLabel.MANUFACTURE)
    }
}
