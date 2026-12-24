package pk.roshni.core.phrase

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** Backlog P2-01. Registry T-007. The catalogue's rules, not its wording. */
class PhraseTest {
    @Test
    fun everyShortPhraseIsAtMostEightWords() {
        for (phrase in Phrase.entries.filterNot { it.longForm }) {
            val words = phrase.urdu.split(" ").filter { it.isNotBlank() }
            assertTrue("${phrase.name} has ${words.size} words", words.size <= Phrase.MAX_WORDS)
        }
    }

    @Test
    fun onlyDateReadBacksAndHelpAreLongForm() {
        val help = Phrase.entries.filter { it.name.startsWith("HELP_") }
        assertEquals(6, help.size)
        assertEquals(
            setOf(
                Phrase.DATE_READS,
                Phrase.DATE_TWO_READINGS,
                Phrase.DATE_THEN_TEXT,
                Phrase.DATE_THEN_TEXT_MORE,
                Phrase.TEXT_READS_MORE,
                Phrase.PART_READS,
                Phrase.SUMMARY_READS,
                Phrase.DATE_THEN_SUMMARY,
                Phrase.EXPLORE_ITEMS,
                Phrase.PRODUCT_DATE,
                Phrase.DATES_BOTH,
                Phrase.PRODUCT_DATES_BOTH,
                Phrase.HOW_IT_WORKS_TEXT,
            ) + help,
            Phrase.entries.filter { it.longForm }.toSet(),
        )
    }

    @Test
    fun everyPhraseHasTransliterationAndGloss() {
        for (phrase in Phrase.entries) {
            assertTrue(phrase.name, phrase.transliteration.isNotBlank())
            assertTrue(phrase.name, phrase.gloss.isNotBlank())
        }
    }

    @Test
    fun slotsMatchAcrossUrduAndGloss() {
        for (phrase in Phrase.entries) {
            val inGloss = Regex("""\{(\w+)\}""").findAll(phrase.gloss).map { it.groupValues[1] }.toSet()
            assertEquals(phrase.name, phrase.slots.toSet(), inGloss)
        }
    }

    @Test
    fun renderFillsSlots() {
        assertEquals("یہ پانچ سو روپے کا نوٹ ہے", Phrase.NOTE_IS.render(mapOf("amount" to "پانچ سو")))
        assertEquals("تھوڑا قریب کریں", Phrase.GUIDE_CLOSER.render())
    }

    @Test
    fun renderRejectsMissingOrExtraSlots() {
        assertThrows(IllegalArgumentException::class.java) { Phrase.NOTE_IS.render() }
        assertThrows(IllegalArgumentException::class.java) { Phrase.GUIDE_CLOSER.render(mapOf("x" to "y")) }
    }

    @Test
    fun noPhraseContainsAVerdictWord() {
        for (phrase in Phrase.entries) {
            for (verdict in listOf("خراب", "محفوظ", "expired", "safe", "ٹھیک ہے")) {
                assertEquals("${phrase.name} contains $verdict", false, phrase.urdu.contains(verdict))
            }
        }
    }

    @Test
    fun noPhraseImpliesGenuineness() {
        for (phrase in Phrase.entries) {
            for (word in listOf("اصلی", "جعلی", "genuine", "fake")) {
                assertEquals(
                    "${phrase.name} contains $word",
                    false,
                    phrase.urdu.contains(word) || phrase.gloss.contains(word),
                )
            }
        }
    }

    /** D-093. Opening Read must not repeat the button name, or it sounds like Read, Read again. */
    @Test
    fun readEntryDiffersFromReadButton() {
        assertTrue(Phrase.READ_ENTERED.urdu != Phrase.READ_MENU.urdu)
        assertTrue(Phrase.READ_ENTERED.transliteration != Phrase.READ_MENU.transliteration)
        assertTrue(Phrase.READ_ENTERED.gloss != Phrase.READ_MENU.gloss)
    }
}
