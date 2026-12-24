package pk.roshni.core.text

import pk.roshni.core.phrase.Spoken

/**
 * Says the short forms printed on packs as words,
 *
 * A tester found on 2026-11-14 that Read mode dropped Rs, kg and ml, because the noise
 * filter wants a vowel, and that the voice spelled out the ones it kept. Money is said
 * number first, as a person says it: Rs.50 becomes 50 rupees. A unit is expanded only next
 * to a number, so a lone g or l stays as printed. A few label words are always expanded.
 *
 * Only for speech. Captions keep the printed text.
 */
object Abbreviations {
    /** True when the token is a short form this table speaks, so the noise filter keeps it. */
    fun known(word: String): Boolean {
        val token = word.trim { !it.isLetterOrDigit() && it != '%' }.lowercase()
        if (token.isEmpty()) return false
        if (token in ALWAYS || token in CURRENCY || token == "no") return true
        if (token in UNITS && token.length >= 2) return true
        return JOINED_MONEY.matches(token) || JOINED_UNIT.matches(token)
    }

    /** True for a unit word, such as g or ml, that counts only right after a number. */
    fun isUnit(word: String): Boolean = word.trimEnd { it in TRAIL }.trimEnd('.').lowercase() in UNITS

    /** True for a printed number such as 50, 1,200, 1.5 or 12500/-. */
    fun isNumber(word: String): Boolean = NUMBER.matches(word)

    fun forSpeech(
        text: String,
        english: Boolean = Spoken.english,
    ): String {
        val tokens = text.split(SPACE).filter { it.isNotEmpty() }
        val said = mutableListOf<String>()
        var index = 0
        while (index < tokens.size) {
            val token = tokens[index]
            val next = tokens.getOrNull(index + 1)
            val (spoken, used) =
                moneyOrUnit(token, next, english)
                    ?: (plain(token, next, tokens.getOrNull(index - 1), english) to 1)
            said += spoken
            index += used
        }
        return said.joinToString(" ")
    }

    /** Joined money, joined units and a currency mark, with how many tokens were used. */
    private fun moneyOrUnit(
        token: String,
        next: String?,
        english: Boolean,
    ): Pair<String, Int>? {
        JOINED_MONEY_PRINT.matchEntire(token)?.let {
            val (number, rest) = it.destructured
            return "$number ${rupees(english)}$rest" to 1
        }
        JOINED_UNIT_PRINT.matchEntire(token)?.let {
            val (number, short, rest) = it.destructured
            return "$number ${word(UNITS.getValue(short.lowercase()), english)}$rest" to 1
        }
        return currency(token, next, english)
    }

    /** Rs or PKR on its own, said after the number that follows it. */
    private fun currency(
        token: String,
        next: String?,
        english: Boolean,
    ): Pair<String, Int>? {
        val alone = CURRENCY_ALONE.matchEntire(token) ?: return null
        val number = next?.let { NUMBER_PRINT.matchEntire(it) }
        return if (number != null) {
            val (value, rest) = number.destructured
            "$value ${rupees(english)}$rest" to 2
        } else {
            rupees(english) + alone.groupValues[1] to 1
        }
    }

    /** A unit after a number, a label word, or No. before a number. */
    private fun plain(
        token: String,
        next: String?,
        previous: String?,
        english: Boolean,
    ): String {
        val core = token.trimEnd { it in TRAIL }
        val trail = token.substring(core.length)
        val bare = core.trimEnd('.', ':').lowercase()
        return when {
            previous != null && NUMBER.matches(previous) && isUnit(token) ->
                word(UNITS.getValue(bare), english) + trail
            bare in ALWAYS -> word(ALWAYS.getValue(bare), english) + trail
            NO_MARK.matches(token) && next != null && next.first().isDigit() -> word(NUMBER_WORD, english)
            else -> token
        }
    }

    private fun rupees(english: Boolean) = word(RUPEES, english)

    private fun word(
        said: Said,
        english: Boolean,
    ) = if (english) said.english else said.urdu

    private class Said(
        val urdu: String,
        val english: String,
    )

    private val RUPEES = Said("روپے", "rupees")
    private val NUMBER_WORD = Said("نمبر", "number")

    private val ALWAYS =
        mapOf(
            "mfg" to Said("تیاری", "manufactured"),
            "mfd" to Said("تیاری", "manufactured"),
            "exp" to Said("ایکسپائری", "expiry"),
            "pvt" to Said("پرائیویٹ", "private"),
            "ltd" to Said("لمیٹڈ", "limited"),
            "pcs" to Said("عدد", "pieces"),
            "approx" to Said("تقریباً", "about"),
            "mrp" to Said("قیمت", "price"),
        )

    private val UNITS =
        mapOf(
            "kg" to Said("کلو", "kilograms"),
            "kgs" to Said("کلو", "kilograms"),
            "g" to Said("گرام", "grams"),
            "gm" to Said("گرام", "grams"),
            "gms" to Said("گرام", "grams"),
            "mg" to Said("ملی گرام", "milligrams"),
            "ml" to Said("ملی لیٹر", "millilitres"),
            "l" to Said("لیٹر", "litres"),
            "ltr" to Said("لیٹر", "litres"),
            "ltrs" to Said("لیٹر", "litres"),
            "cm" to Said("سینٹی میٹر", "centimetres"),
            "mm" to Said("ملی میٹر", "millimetres"),
            "%" to Said("فیصد", "percent"),
        )

    private val CURRENCY = setOf("rs", "pkr")

    private const val TRAIL = ",;:!?)]"
    private const val NUM = """[0-9](?:[0-9,]*[0-9])?(?:\.[0-9]+)?"""
    private val NO_MARK = Regex("""^[Nn][Oo][.:]$""")
    private const val UNIT_ALT = "kgs|kg|gms|gm|mg|g|ml|ltrs|ltr|l|cm|mm|%"
    private val SPACE = Regex("""\s+""")
    private const val END = """[.,;:!?)\]]*"""
    private val NUMBER = Regex("""^$NUM(?:/-)?$END$""")
    private val NUMBER_PRINT = Regex("""^($NUM)(?:/-)?($END)$""")
    private val JOINED_MONEY = Regex("""^(?:rs|pkr)[.:]?$NUM(?:/-)?$""")
    private val JOINED_UNIT = Regex("""^$NUM(?:$UNIT_ALT)\.?$""")
    private val JOINED_MONEY_PRINT = Regex("""^(?:rs|pkr)[.:]?($NUM)(?:/-)?($END)$""", RegexOption.IGNORE_CASE)
    private val JOINED_UNIT_PRINT = Regex("""^($NUM)($UNIT_ALT)($END)$""", RegexOption.IGNORE_CASE)
    private val CURRENCY_ALONE = Regex("""^(?:rs|pkr)[.:]?([,;!?)\]]*)$""", RegexOption.IGNORE_CASE)
}
