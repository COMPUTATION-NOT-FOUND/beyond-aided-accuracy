package pk.roshni.core.text

import pk.roshni.core.phrase.Spoken
import pk.roshni.core.urdu.UrduWords

/**
 * Stops the Urdu voice saying a phone number as an amount,
 *
 * Read mode hands printed text to the voice, and the voice says 03001234567 as three
 * billion and something, found by a tester on 2026-11-04. Numbers that identify something
 * are turned into Urdu digit words here, one digit at a time. Numbers that count something
 * stay as printed, so the voice still says 500 and 2026 as a person would.
 *
 * Digit by digit. Five or more digits in a run or joined by hyphens, a leading zero, and
 * neighbouring numbers that together look like a phone number. As printed. Up to four
 * digits, comma amounts, decimals, times, and dates.
 *
 * Small groups, A tester still heard a CNIC and a phone number in one breath on
 * 2026-11-10. The digits now come three at a time with a comma between groups, which the
 * voice says as a short pause. Hyphens and spaces in the print are group edges too. A bare
 * mobile number is cut 4, 3, 4 and a bare CNIC 5, 7, 1 before the groups of three.
 *
 * Two pauses, The edge between two parts of a number, a hyphen in the print, is a
 * full stop, which the voice holds longer than the comma inside a part. Money stays as
 * printed however long it is.
 *
 * Only for speech. Captions and test logs keep the printed digits.
 */
object SpokenDigits {
    fun forSpeech(text: String): String {
        val tokens = text.split(SPACE).filter { it.isNotEmpty() }
        val forced = neighbours(tokens)
        val said = StringBuilder()
        tokens.forEachIndexed { index, token ->
            val samePhone = index > 0 && forced[index - 1] && forced[index]
            if (index > 0) said.append(if (samePhone && said.last().isLetter()) edge else " ")
            said.append(if (isMoney(tokens, index)) token else spoken(token, forced[index]))
        }
        return said.toString()
    }

    /**
     * An amount of money counts something, however long it is. Rs 12500 was said
     * digit by digit. A number is money when a currency word sits beside it or is stuck to
     * it, or when it ends in the price mark, as in 12500/-.
     */
    private fun isMoney(
        tokens: List<String>,
        index: Int,
    ): Boolean {
        val token = tokens[index]
        if (MONEY_TOKEN.containsMatchIn(token)) return true
        if (!isNumber(token)) return false
        val beside = listOfNotNull(tokens.getOrNull(index - 1), tokens.getOrNull(index + 1))
        return beside.any { bare(it).lowercase() in CURRENCY }
    }

    /** True for each token that sits in a run of numbers long enough to be one phone number. */
    private fun neighbours(tokens: List<String>): BooleanArray {
        val forced = BooleanArray(tokens.size)
        var start = 0
        while (start < tokens.size) {
            var end = start
            while (end < tokens.size && isNumber(tokens[end])) end += 1
            val run = tokens.subList(start, end).map(::bare)
            val phoneLike = run.size >= MIN_NEIGHBOURS || run.size > 1 && run.any(::identifies)
            if (phoneLike && run.sumOf(::digitCount) >= MIN_NEIGHBOUR_DIGITS) {
                forced.fill(true, start, end)
            }
            start = maxOf(end, start + 1)
        }
        return forced
    }

    private fun spoken(
        token: String,
        forced: Boolean,
    ): String {
        if (PROTECTED.containsMatchIn(token)) return token
        val replaced =
            CHAIN.replace(token) { match ->
                if (forced || identifies(match.value)) " ${say(match.value)} " else match.value
            }
        return replaced.trim().replace(SPACE, " ")
    }

    private fun identifies(chain: String): Boolean {
        if (DATE_CHAIN.matches(chain)) return false
        val parts = chain.split('-')
        return digitCount(chain) >= MIN_DIGITS || parts.any { it.length > 1 && it.startsWith('0') }
    }

    /**
     * Digit words in small groups. A comma, a short pause, sits between the groups of one
     * part. A full stop, a longer pause, sits where the print has a hyphen, so the
     * three parts of a CNIC are heard as three parts.
     */
    private fun say(chain: String): String =
        parts(chain).joinToString(edge) { part -> groups(part).joinToString(pause) { UrduWords.digits(it) } }

    /**
     * The parts between hyphens. A bare mobile number or CNIC is cut where its hyphens
     * would be. A CNIC starts with its province digit, 1 to 7, so a 13 digit barcode,
     * which starts with 8 in Pakistan, is not cut as one.
     */
    private fun parts(chain: String): List<String> {
        if ('-' in chain) return chain.split('-')
        val shape =
            when {
                chain.length == CNIC_SHAPE.sum() && chain.first() in CNIC_FIRST -> CNIC_SHAPE
                chain.length == MOBILE_SHAPE.sum() && chain.startsWith("0") -> MOBILE_SHAPE
                chain.length == ABROAD_SHAPE.sum() && chain.startsWith("92") -> ABROAD_SHAPE
                else -> return listOf(chain)
            }
        var at = 0
        return shape.map { size -> chain.substring(at, at + size).also { at += size } }
    }

    /** Threes. Four digits stay together, and a lone last digit joins the group before it. */
    private fun groups(part: String): List<String> {
        if (part.length <= MAX_UNBROKEN) return listOf(part)
        val threes = part.chunked(GROUP)
        if (threes.last().length > 1) return threes
        return threes.dropLast(2) + (threes[threes.size - 2] + threes.last())
    }

    private fun isNumber(token: String) = CHAIN.matches(bare(token))

    private fun bare(token: String) = token.trim { !it.isLetterOrDigit() }

    private fun digitCount(chain: String) = chain.count { it in '0'..'9' }

    private const val MIN_DIGITS = 5
    private const val MIN_NEIGHBOUR_DIGITS = 7
    private const val MIN_NEIGHBOURS = 3
    private const val MAX_UNBROKEN = 4
    private const val GROUP = 3

    // The English voice needs its own comma and full stop for the two pauses.
    private val pause get() = if (Spoken.english) ", " else "، "

    private val edge get() = if (Spoken.english) ". " else "۔ "

    /** 35202-1234567-1. */
    private val CNIC_SHAPE = listOf(5, 7, 1)
    private val CNIC_FIRST = '1'..'7'

    /** Words that make the number beside them an amount of money. */
    private val CURRENCY = setOf("rs", "pkr", "mrp", "price", "rupee", "rupees", "روپے", "روپیہ", "قیمت")

    /** Rs.12500 and PKR12500, or the price mark in 12500/- and 12500/=. */
    private val MONEY_TOKEN = Regex("""^(?:rs|pkr|mrp)[.:]?[0-9]|[0-9]/[-=]""", RegexOption.IGNORE_CASE)

    /** 0300-1234567. */
    private val MOBILE_SHAPE = listOf(4, 7)

    /** 92-300-1234567. */
    private val ABROAD_SHAPE = listOf(2, 3, 7)
    private val SPACE = Regex("""\s+""")
    private val CHAIN = Regex("""[0-9]+(?:-[0-9]+)*""")

    /** A digit, a joiner, a digit. Amounts, decimals, slash dates and times. */
    private val PROTECTED = Regex("""[0-9][.,/:][0-9]""")

    /** 12-05-2026, 2026-05-12 and 2024-25. */
    private val DATE_CHAIN = Regex("""[0-9]{1,2}-[0-9]{1,2}-[0-9]{2,4}|[0-9]{4}-[0-9]{1,2}(?:-[0-9]{1,2})?""")
}
