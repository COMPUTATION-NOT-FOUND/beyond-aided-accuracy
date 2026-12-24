package pk.roshni.core.urdu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.time.LocalDate

/**
 * Backlog P2-03. Registry T-005.
 *
 * The expected Urdu strings are a draft and need native speaker sign off. Until
 * then this suite protects the composition rules, denominations, teens, hundreds,
 * thousands, months and the relative phrase, against accidental change.
 */
class UrduWordsTest {
    @Test
    fun zero() = assertEquals("صفر", UrduWords.number(0))

    @Test
    fun unitsAndTeens() {
        assertEquals("ایک", UrduWords.number(1))
        assertEquals("دس", UrduWords.number(10))
        assertEquals("بارہ", UrduWords.number(12))
        assertEquals("انیس", UrduWords.number(19))
        assertEquals("چھبیس", UrduWords.number(26))
        assertEquals("ننانوے", UrduWords.number(99))
    }

    @Test
    fun everyDenomination() {
        assertEquals("دس", UrduWords.number(10))
        assertEquals("بیس", UrduWords.number(20))
        assertEquals("پچاس", UrduWords.number(50))
        assertEquals("ایک سو", UrduWords.number(100))
        assertEquals("پانچ سو", UrduWords.number(500))
        assertEquals("ایک ہزار", UrduWords.number(1000))
        assertEquals("پانچ ہزار", UrduWords.number(5000))
    }

    @Test
    fun hundredsCompose() {
        assertEquals("دو سو", UrduWords.number(200))
        assertEquals("دو سو پچاس", UrduWords.number(250))
        assertEquals("نو سو ننانوے", UrduWords.number(999))
    }

    @Test
    fun thousandsCompose() {
        assertEquals("دو ہزار", UrduWords.number(2000))
        assertEquals("دو ہزار چھبیس", UrduWords.number(2026))
        assertEquals("ایک ہزار ایک سو ایک", UrduWords.number(1101))
        assertEquals("نو ہزار نو سو ننانوے", UrduWords.number(9999))
    }

    @Test
    fun totalsOfNotesReachThousandsAndLakhs() {
        assertEquals("دس ہزار", UrduWords.number(10000))
        assertEquals("پچیس ہزار پانچ سو", UrduWords.number(25500))
        assertEquals("ایک لاکھ پانچ ہزار", UrduWords.number(105000))
    }

    @Test
    fun outOfRangeThrows() {
        assertThrows(IllegalArgumentException::class.java) { UrduWords.number(-1) }
        assertThrows(IllegalArgumentException::class.java) { UrduWords.number(UrduWords.MAX_NUMBER + 1) }
    }

    @Test
    fun allTwelveMonths() {
        val expected =
            listOf(
                "جنوری",
                "فروری",
                "مارچ",
                "اپریل",
                "مئی",
                "جون",
                "جولائی",
                "اگست",
                "ستمبر",
                "اکتوبر",
                "نومبر",
                "دسمبر",
            )
        assertEquals(expected, UrduWords.months)
        for (m in 1..12) {
            assertEquals("${expected[m - 1]} دو ہزار چھبیس", UrduWords.monthYear(m, 2026))
        }
    }

    @Test
    fun fullDateIsDayMonthYear() {
        assertEquals("بارہ اپریل دو ہزار چھبیس", UrduWords.date(LocalDate.of(2026, 4, 12)))
        assertEquals("ایک جنوری دو ہزار ستائیس", UrduWords.date(LocalDate.of(2027, 1, 1)))
    }

    @Test
    fun relativeMonthsAgo() {
        val today = LocalDate.of(2026, 9, 20)
        assertEquals("پانچ مہینے پہلے", UrduWords.relative(LocalDate.of(2026, 4, 12), today))
    }

    @Test
    fun relativeMonthsLater() {
        val today = LocalDate.of(2026, 9, 20)
        assertEquals("تین مہینے بعد", UrduWords.relative(LocalDate.of(2026, 12, 25), today))
    }

    @Test
    fun relativeYearsBecomeMonths() {
        val today = LocalDate.of(2026, 9, 20)
        assertEquals("چودہ مہینے بعد", UrduWords.relative(LocalDate.of(2027, 11, 25), today))
    }

    @Test
    fun relativeDaysWhenUnderAMonth() {
        val today = LocalDate.of(2026, 9, 20)
        assertEquals("پانچ دن بعد", UrduWords.relative(LocalDate.of(2026, 9, 25), today))
        assertEquals("تین دن پہلے", UrduWords.relative(LocalDate.of(2026, 9, 17), today))
    }

    @Test
    fun relativeToday() {
        val today = LocalDate.of(2026, 9, 20)
        assertEquals("آج", UrduWords.relative(today, today))
    }

    @Test
    fun relativeNeverContainsAVerdict() {
        val today = LocalDate.of(2026, 9, 20)
        for (offset in listOf(-400L, -40L, -1L, 1L, 40L, 400L)) {
            val phrase = UrduWords.relative(today.plusDays(offset), today)
            for (verdict in listOf("خراب", "ٹھیک", "محفوظ", "expired", "safe")) {
                assertEquals("'$phrase' contains $verdict", false, phrase.contains(verdict))
            }
        }
    }
}
