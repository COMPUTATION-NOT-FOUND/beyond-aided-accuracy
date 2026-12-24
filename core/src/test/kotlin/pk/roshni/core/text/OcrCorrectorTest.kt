package pk.roshni.core.text

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** D-094. Misread words are mended from a word list, and real words are left alone. */
class OcrCorrectorTest {
    private val small =
        Lexicon(
            mapOf(
                "no" to 4_000_000L,
                "chemicals" to 4_000L,
                "chemical" to 3_000L,
                "preservatives" to 2_400L,
                "oil" to 31_000L,
                "milk" to 33_000L,
                "sugar" to 20_000L,
                "added" to 9_000L,
                "nok" to 60L,
                "contains" to 5_000L,
            ),
        )
    private val corrector = OcrCorrector(small)

    @Test
    fun joinedWordsAreSplit() {
        assertEquals(listOf("No", "Chemicals"), corrector.correct("NOKhemicals"))
        assertEquals(listOf("no", "added", "sugar"), corrector.correct("noaddedsugar"))
    }

    @Test
    fun lookAlikeLettersAreSwapped() {
        assertEquals(listOf("PRESERVATIVES"), corrector.correct("PRESERVATlVES"))
        assertEquals(listOf("OIL"), corrector.correct("0IL"))
        assertEquals(listOf("milk"), corrector.correct("rnilk"))
    }

    @Test
    fun oneEditMendsABrokenWord() {
        assertEquals(listOf("Contains"), corrector.correct("Cont4ins"))
    }

    @Test
    fun punctuationStaysOnTheEnds() {
        assertEquals(listOf("(No", "Chemicals)."), corrector.correct("(NOKhemicals)."))
    }

    @Test
    fun knownWordsNumbersAndAcronymsAreLeftAlone() {
        for (word in listOf("Milk", "SUGAR", "2026", "1,200", "PSQCA", "ISO", "250ml", "Rs.50", "Shan")) {
            assertEquals(word, listOf(word), corrector.correct(word))
        }
    }

    @Test
    fun emptyListChangesNothing() {
        assertEquals(listOf("NOKhemicals"), OcrCorrector(Lexicon.EMPTY).correct("NOKhemicals"))
    }

    @Test
    fun shippedWordListMendsTheTesterExample() {
        val file = File("../app/src/main/assets/words.txt")
        assertTrue("words.txt missing", file.exists())
        val real = OcrCorrector(file.bufferedReader().useLines(Lexicon::parse))
        assertEquals(listOf("No", "Chemicals"), real.correct("NOKhemicals"))
        assertEquals(listOf("PRESERVATIVES"), real.correct("PRESERVATlVES"))
        assertEquals(listOf("Ingredients:"), real.correct("Ingredients:"))
    }
}
