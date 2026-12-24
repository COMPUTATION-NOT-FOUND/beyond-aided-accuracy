package pk.roshni.core.text

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** D-094. Short forms on packs are said as words, money number first. */
class AbbreviationsTest {
    private fun en(text: String) = Abbreviations.forSpeech(text, english = true)

    private fun ur(text: String) = Abbreviations.forSpeech(text, english = false)

    @Test
    fun joinedUnitIsExpanded() {
        assertEquals("250 millilitres", en("250ml"))
        assertEquals("250 ملی لیٹر", ur("250ml"))
        assertEquals("1.5 litres", en("1.5L"))
        assertEquals("1.5 لیٹر", ur("1.5L"))
    }

    @Test
    fun unitAfterANumberIsExpanded() {
        assertEquals("500 grams", en("500 g"))
        assertEquals("500 گرام", ur("500 g"))
        assertEquals("Net weight 2 kilograms,", en("Net weight 2 kg,"))
    }

    @Test
    fun unitWithoutANumberStays() {
        assertEquals("g is a letter", en("g is a letter"))
        assertEquals("kg", en("kg"))
    }

    @Test
    fun moneyIsSaidNumberFirst() {
        assertEquals("50 rupees", en("Rs. 50"))
        assertEquals("50 روپے", ur("Rs. 50"))
        assertEquals("1,200 rupees", en("Rs 1,200"))
        assertEquals("50 rupees only", en("Rs.50 only"))
        assertEquals("12500 روپے", ur("Rs.12500/-"))
        assertEquals("Price 90 rupees.", en("Price Rs 90."))
    }

    @Test
    fun labelWordsAreAlwaysExpanded() {
        assertEquals("expiry: 03/2027", en("Exp: 03/2027"))
        assertEquals("ایکسپائری: 03/2027", ur("Exp: 03/2027"))
        assertEquals("manufactured by Shan Foods private limited", en("Mfd by Shan Foods Pvt Ltd"))
    }

    @Test
    fun numberMarkOnlyBeforeANumber() {
        assertEquals("Reg number 123", en("Reg No. 123"))
        assertEquals("No. smoking", en("No. smoking"))
        assertEquals("No Chemicals", en("No Chemicals"))
    }

    @Test
    fun moneyStillReadsAsMoneyAfterDigits() {
        assertEquals("12500 rupees", SpokenDigits.forSpeech(en("Rs.12500")))
    }

    @Test
    fun knownShortForms() {
        for (word in listOf("kg", "Rs", "Rs.", "ml", "250ml", "Rs.50", "MRP", "Exp:", "50%")) {
            assertTrue(word, Abbreviations.known(word))
        }
        for (word in listOf("g", "l", "lIl", "Jvaw")) assertFalse(word, Abbreviations.known(word))
    }
}
