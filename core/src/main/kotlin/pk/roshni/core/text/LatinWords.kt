package pk.roshni.core.text

/**
 * Tells a printed Latin word from recogniser noise, so Read mode never speaks junk.
 *
 * ML Kit reads Latin script only. Pointed at Urdu script, cloth or a pattern it still
 * returns tokens like lIl or Jvaw, and the Urdu voice spoke them as if they were words,
 * found by a tester on 2026-10-25. A word passes when it is a number or a number form,
 * a short capital acronym, or letters in one plain case pattern with a vowel.
 */
object LatinWords {
    fun plausible(word: String): Boolean {
        val token = word.trim { !it.isLetterOrDigit() }
        if (token.isEmpty() || token.any { !allowed(it) }) return false
        if (Abbreviations.known(token)) return true
        val letters = token.filter { it.isLatinLetter() }
        if (REPEAT.containsMatchIn(token)) return false
        if (token.any { it.isDigit() }) return letters.length <= MAX_LETTERS_WITH_DIGITS
        if (letters.length < 2 || !plainCase(letters)) return false
        if (letters.all { it.isUpperCase() } && letters.length <= MAX_ACRONYM) return true
        return letters.any { it in VOWELS } && !CONSONANT_RUN.containsMatchIn(letters)
    }

    /** All capitals, all small, or one capital then small letters. */
    private fun plainCase(letters: String): Boolean =
        letters.all { it.isUpperCase() } ||
            letters.all { it.isLowerCase() } ||
            (letters.first().isUpperCase() && letters.drop(1).all { it.isLowerCase() })

    private fun allowed(c: Char) = c.isLatinLetter() || c.isDigit() || c in JOINERS

    private fun Char.isLatinLetter() = this in 'a'..'z' || this in 'A'..'Z'

    private const val JOINERS = "/.-:,'&%"
    private const val VOWELS = "aeiouyAEIOUY"
    private const val MAX_ACRONYM = 3
    private const val MAX_LETTERS_WITH_DIGITS = 4
    private val REPEAT = Regex("""([A-Za-z])\1\1""")
    private val CONSONANT_RUN = Regex("""[^aeiouyAEIOUY]{6,}""")
}
