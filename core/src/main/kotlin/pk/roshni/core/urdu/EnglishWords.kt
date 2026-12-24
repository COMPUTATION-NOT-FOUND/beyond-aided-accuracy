package pk.roshni.core.urdu

import java.time.LocalDate
import java.time.Period

/**
 * Numbers and dates in English words, for the English mode. It mirrors
 * [UrduWords], which hands over to this object when English is the spoken language.
 */
object EnglishWords {
    /** 0 to 9,999,999 in words. Throws outside that range. */
    fun number(n: Int): String {
        require(n in 0..UrduWords.MAX_NUMBER) { "number out of range: $n" }
        val parts = mutableListOf<String>()
        val millions = n / MILLION
        val thousands = n % MILLION / THOUSAND
        val rest = n % THOUSAND
        if (millions > 0) parts += "${belowThousand(millions)} million"
        if (thousands > 0) parts += "${belowThousand(thousands)} thousand"
        if (rest > 0 || n == 0) parts += belowThousand(rest)
        return parts.joinToString(" ")
    }

    /** Each digit as its own word. Other characters are skipped. */
    fun digits(digits: String): String =
        digits.filter { it in '0'..'9' }.map { small[it.digitToInt()] }.joinToString(" ")

    /** Day, month and year, such as 12 May 2026. The voice reads the numerals. */
    fun date(date: LocalDate): String = "${date.dayOfMonth} ${months[date.monthValue - 1]} ${date.year}"

    fun monthYear(
        month: Int,
        year: Int,
    ): String = "${months[month - 1]} $year"

    /** How far [target] is from [today]. Months when a month or more away, days otherwise. */
    fun relative(
        target: LocalDate,
        today: LocalDate,
    ): String {
        if (target == today) return "today"
        val past = target.isBefore(today)
        val period = if (past) Period.between(target, today) else Period.between(today, target)
        val totalMonths = period.years * MONTHS_IN_YEAR + period.months
        val amount = if (totalMonths >= 1) count(totalMonths, "month") else count(period.days, "day")
        return if (past) "$amount ago" else "$amount from now"
    }

    private fun count(
        n: Int,
        unit: String,
    ): String = "${number(n)} $unit${if (n == 1) "" else "s"}"

    private fun belowThousand(n: Int): String {
        val parts = mutableListOf<String>()
        if (n >= HUNDRED) parts += "${small[n / HUNDRED]} hundred"
        val rest = n % HUNDRED
        when {
            rest == 0 && n > 0 -> Unit
            rest < small.size -> parts += small[rest]
            rest % TEN == 0 -> parts += tens[rest / TEN]
            else -> parts += "${tens[rest / TEN]} ${small[rest % TEN]}"
        }
        return parts.joinToString(" ")
    }

    private const val TEN = 10
    private const val HUNDRED = 100
    private const val THOUSAND = 1000
    private const val MILLION = 1_000_000
    private const val MONTHS_IN_YEAR = 12

    private val small: List<String> =
        listOf(
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        )

    private val tens: List<String> =
        listOf("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

    private val months: List<String> =
        listOf(
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        )
}
