package pk.roshni.core.urdu

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Test
import pk.roshni.core.phrase.Language
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import java.time.LocalDate

/** D-083. The English mode's numbers, dates and sentences. */
class EnglishWordsTest {
    @After
    fun reset() {
        Spoken.language = Language.URDU
    }

    @Test
    fun numbersAreSaidInWords() {
        assertEquals("zero", EnglishWords.number(0))
        assertEquals("thirteen", EnglishWords.number(13))
        assertEquals("twenty", EnglishWords.number(20))
        assertEquals("twenty one", EnglishWords.number(21))
        assertEquals("one hundred", EnglishWords.number(100))
        assertEquals("five thousand", EnglishWords.number(5000))
    }

    @Test
    fun datesAreSaidDayMonthYear() {
        assertEquals("12 May 2026", EnglishWords.date(LocalDate.of(2026, 5, 12)))
    }

    @Test
    fun urduWordsHandOverInEnglishMode() {
        val urdu = UrduWords.number(500)
        Spoken.language = Language.ENGLISH
        assertEquals("five hundred", UrduWords.number(500))
        Spoken.language = Language.URDU
        assertEquals(urdu, UrduWords.number(500))
    }

    @Test
    fun phrasesRenderTheirEnglishInEnglishMode() {
        Spoken.language = Language.ENGLISH
        assertEquals("This is a five hundred rupee note", Phrase.NOTE_IS.render(mapOf("amount" to "five hundred")))
        for (phrase in Phrase.entries) {
            val text = phrase.render(phrase.slots.associateWith { "x" })
            assertEquals("${phrase.name} keeps a slot", false, text.contains('{'))
            assertEquals("${phrase.name} is blank", false, text.isBlank())
        }
    }
}
