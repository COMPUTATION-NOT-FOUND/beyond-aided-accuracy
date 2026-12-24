package pk.roshni.core.text

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Read mode noise filter. Real label words pass and recogniser junk does not.
 * The junk samples are the kind ML Kit returns for Urdu script and patterned cloth.
 */
class LatinWordsTest {
    @Test
    fun labelWordsPass() {
        for (word in listOf("OLPERS", "Full", "cream", "milk,", "(Tea)", "it's", "STRENGTHS", "Lipton")) {
            assertTrue(word, LatinWords.plausible(word))
        }
    }

    @Test
    fun numbersAndNumberFormsPass() {
        for (word in listOf("250", "12/05/2026", "Rs.50", "250ml", "1.5L", "EXP:", "100%")) {
            assertTrue(word, LatinWords.plausible(word))
        }
    }

    @Test
    fun shortAcronymsPass() {
        for (word in listOf("PK", "MG", "PSQ")) assertTrue(word, LatinWords.plausible(word))
    }

    @Test
    fun junkFails() {
        for (word in listOf("lIl", "Jvw", "x", "...", "~~", "IIII", "rrrr", "bcdfgh", "aB|c", "ﺍﺏ", "", "WkRt")) {
            assertFalse(word, LatinWords.plausible(word))
        }
    }

    @Test
    fun digitsWithManyLettersFail() = assertFalse(LatinWords.plausible("a1bcdef"))

    /** D-094. Units and money marks have no vowel but are real print. */
    @Test
    fun shortFormsPass() {
        for (word in listOf("kg", "Rs", "Rs.", "ml", "mg", "Pvt", "Ltd", "pcs", "Mfg")) {
            assertTrue(word, LatinWords.plausible(word))
        }
    }
}
