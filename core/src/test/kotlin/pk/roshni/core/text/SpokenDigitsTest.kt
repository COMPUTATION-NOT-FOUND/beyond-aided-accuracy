package pk.roshni.core.text

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.urdu.UrduWords

/** D-071. Numbers that identify something go digit by digit, numbers that count stay as printed. */
class SpokenDigitsTest {
    private fun d(digits: String) = UrduWords.digits(digits)

    private fun hasNoDigits(text: String) = text.none { it in '0'..'9' }

    @Test
    fun digitWordsAreOnePerDigit() {
        assertEquals("صفر تین نو", UrduWords.digits("039"))
    }

    /** Groups of digit words with the pause comma between them. */
    private fun g(vararg groups: String) = groups.joinToString("، ") { d(it) }

    @Test
    fun longRunsGoDigitByDigitInThrees() {
        assertEquals(g("123", "45"), SpokenDigits.forSpeech("12345"))
        assertEquals(g("123", "456"), SpokenDigits.forSpeech("123456"))
        assertEquals(g("123", "456", "78"), SpokenDigits.forSpeech("12345678"))
    }

    @Test
    fun aLoneLastDigitJoinsTheGroupBeforeIt() {
        assertEquals(g("123", "4567"), SpokenDigits.forSpeech("1234567"))
        assertEquals(g("123", "456", "7890"), SpokenDigits.forSpeech("1234567890"))
    }

    /** Parts of one number with the longer pause, a full stop, between them. D-079. */
    private fun e(vararg parts: String) = parts.joinToString("۔ ")

    @Test
    fun aMobileNumberIsCutFourThreeFour() {
        val mobile = e(g("0300"), g("123", "4567"))
        assertEquals(mobile, SpokenDigits.forSpeech("03001234567"))
        assertEquals(mobile, SpokenDigits.forSpeech("0300-1234567"))
        assertEquals(mobile, SpokenDigits.forSpeech("0300 1234567"))
        assertEquals(e(g("92"), g("300"), g("123", "4567")), SpokenDigits.forSpeech("923001234567"))
    }

    @Test
    fun aCnicIsThreePartsWithALongPauseAtEachHyphen() {
        val cnic = e(g("352", "02"), g("123", "4567"), g("1"))
        assertEquals(cnic, SpokenDigits.forSpeech("35202-1234567-1"))
        assertEquals(cnic, SpokenDigits.forSpeech("3520212345671"))
        assertEquals(cnic, SpokenDigits.forSpeech("35202 1234567 1"))
    }

    @Test
    fun aBarcodeIsNotCutAsACnic() {
        assertEquals(g("896", "400", "012", "3456"), SpokenDigits.forSpeech("8964000123456"))
    }

    @Test
    fun moneyStaysAsPrintedHoweverLong() {
        val printed =
            listOf("Rs 12500", "Rs. 12500", "Rs.12500", "PKR 125000", "12500/-", "12500/=", "MRP: 12500", "12500 روپے")
        for (price in printed) assertEquals(price, SpokenDigits.forSpeech(price))
        assertEquals("Price 12500 Code ${g("987", "65")}", SpokenDigits.forSpeech("Price 12500 Code 98765"))
    }

    @Test
    fun leadingZeroGoesDigitByDigit() {
        assertEquals(d("0300"), SpokenDigits.forSpeech("0300"))
    }

    @Test
    fun neighbouringNumbersBecomeOnePhoneNumberWithPauses() {
        val number = e(g("300"), g("123", "4567"))
        assertEquals("+ ${e(g("92"), number)}", SpokenDigits.forSpeech("+92 300 1234567"))
        assertEquals("+ ${e(g("92"), number)}", SpokenDigits.forSpeech("+92-300-1234567"))
        assertEquals(number, SpokenDigits.forSpeech("300 1234567"))
        assertEquals(e(g("300"), g("123"), g("4567")), SpokenDigits.forSpeech("300 123 4567"))
    }

    @Test
    fun printedPunctuationBetweenNumbersIsNotDoubled() {
        assertEquals("${g("0300")} , ${g("123", "4567")}", SpokenDigits.forSpeech("0300, 1234567"))
    }

    @Test
    fun wordsAroundANumberStay() {
        val said = SpokenDigits.forSpeech("Phone 03001234567 now")
        assertTrue(said, said.startsWith("Phone "))
        assertTrue(said, said.endsWith(" now"))
        assertTrue(said, hasNoDigits(said))
    }

    @Test
    fun aNumberStuckToALabelIsSplitOff() {
        assertEquals("ID: ${g("352", "02")}", SpokenDigits.forSpeech("ID:35202"))
    }

    @Test
    fun countingNumbersStayAsPrinted() {
        val printed =
            listOf("500", "2026", "1,250", "1,250,000", "12.50", "0.5", "1.5L", "250ml", "Rs.50", "100%", "9")
        for (number in printed) assertEquals(number, SpokenDigits.forSpeech(number))
    }

    @Test
    fun datesAndTimesStayAsPrinted() {
        for (text in listOf("12/05/2026", "05/2026", "12-05-2026", "2026-05-12", "2024-25", "12:05")) {
            assertEquals(text, SpokenDigits.forSpeech(text))
        }
    }

    @Test
    fun twoYearsSideBySideStayAsPrinted() {
        assertEquals("2024 2025", SpokenDigits.forSpeech("2024 2025"))
    }

    @Test
    fun plainWordsAreUntouched() {
        assertEquals("OLPERS Full cream", SpokenDigits.forSpeech("OLPERS Full cream"))
        assertEquals("", SpokenDigits.forSpeech(""))
    }

    @Test
    fun aPriceBesideALongNumberIsNotOneRunOfWords() {
        val said = SpokenDigits.forSpeech("Rs 500 Call 03001234567")
        assertTrue(said, said.startsWith("Rs 500 Call "))
        assertFalse(said, said.contains("0300"))
    }
}
