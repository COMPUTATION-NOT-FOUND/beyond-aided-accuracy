package pk.roshni.core.urdu

import pk.roshni.core.phrase.Spoken
import java.time.LocalDate
import java.time.Period

/**
 * Turns numbers and dates into Urdu words for speech.
 *
 * Urdu numbers from one to ninety nine each have their own word, so they are a
 * table, not a rule. Hundreds and thousands compose. The words here are a draft by
 * a non native writer and must be signed off by a native speaker before the phrase
 * catalogue depends on them. See docs/TEST_REGISTRY.md T-005.
 */
object UrduWords {
    const val MAX_NUMBER = 9_999_999

    /** 0 to 99 lakh and more in words, for totals of notes, Throws outside that range. */
    fun number(n: Int): String = if (Spoken.english) EnglishWords.number(n) else urduNumber(n)

    private fun urduNumber(n: Int): String {
        require(n in 0..MAX_NUMBER) { "number out of range: $n" }
        if (n < HUNDRED) return units[n]
        val parts = mutableListOf<String>()
        val lakhs = n / LAKH
        val thousands = n % LAKH / THOUSAND
        val hundreds = n % THOUSAND / HUNDRED
        val rest = n % HUNDRED
        if (lakhs > 0) parts += "${units[lakhs]} $LAKH_WORD"
        if (thousands > 0) parts += "${units[thousands]} $THOUSAND_WORD"
        if (hundreds > 0) parts += "${units[hundreds]} $HUNDRED_WORD"
        if (rest > 0) parts += units[rest]
        return parts.joinToString(" ")
    }

    /** Each digit in [digits] as its own word, for numbers that are not amounts. Other characters are skipped. */
    fun digits(digits: String): String =
        if (Spoken.english) {
            EnglishWords.digits(digits)
        } else {
            digits.filter { it in '0'..'9' }.map { units[it.digitToInt()] }.joinToString(" ")
        }

    /** Twelve April two thousand twenty six, in Urdu, as day month year. */
    fun date(date: LocalDate): String =
        if (Spoken.english) {
            EnglishWords.date(date)
        } else {
            "${number(date.dayOfMonth)} ${months[date.monthValue - 1]} ${number(date.year)}"
        }

    /** Month and year only, for dates printed without a day. */
    fun monthYear(
        month: Int,
        year: Int,
    ): String = if (Spoken.english) EnglishWords.monthYear(month, year) else "${months[month - 1]} ${number(year)}"

    /**
     * How far [target] is from [today], as a short Urdu phrase. Months when a month or
     * more away, days otherwise. Says today when equal. Never says expired or safe.
     * Those are judgements, and the user makes them.
     */
    fun relative(
        target: LocalDate,
        today: LocalDate,
    ): String = if (Spoken.english) EnglishWords.relative(target, today) else urduRelative(target, today)

    private fun urduRelative(
        target: LocalDate,
        today: LocalDate,
    ): String {
        if (target == today) return TODAY_WORD
        val past = target.isBefore(today)
        val period = if (past) Period.between(target, today) else Period.between(today, target)
        val totalMonths = period.years * MONTHS_IN_YEAR + period.months
        val amount =
            when {
                totalMonths >= 1 -> "${number(totalMonths)} $MONTH_WORD"
                else -> "${number(period.days)} $DAY_WORD"
            }
        return if (past) "$amount $AGO_WORD" else "$amount $LATER_WORD"
    }

    private const val HUNDRED = 100
    private const val THOUSAND = 1000
    private const val LAKH = 100_000
    private const val LAKH_WORD = "لاکھ"
    private const val MONTHS_IN_YEAR = 12
    private const val HUNDRED_WORD = "سو"
    private const val THOUSAND_WORD = "ہزار"
    private const val MONTH_WORD = "مہینے"
    private const val DAY_WORD = "دن"
    private const val AGO_WORD = "پہلے"
    private const val LATER_WORD = "بعد"
    private const val TODAY_WORD = "آج"

    val months: List<String> =
        listOf(
            "جنوری",
            "فروری",
            "مارچ",
            "اپریل",
            "مئی",
            "جون",
            "جولائی",
            "اگست",
            "ستمبر",
            "اکتوبر",
            "نومبر",
            "دسمبر",
        )

    private val units: List<String> =
        listOf(
            "صفر",
            "ایک",
            "دو",
            "تین",
            "چار",
            "پانچ",
            "چھ",
            "سات",
            "آٹھ",
            "نو",
            "دس",
            "گیارہ",
            "بارہ",
            "تیرہ",
            "چودہ",
            "پندرہ",
            "سولہ",
            "سترہ",
            "اٹھارہ",
            "انیس",
            "بیس",
            "اکیس",
            "بائیس",
            "تئیس",
            "چوبیس",
            "پچیس",
            "چھبیس",
            "ستائیس",
            "اٹھائیس",
            "انتیس",
            "تیس",
            "اکتیس",
            "بتیس",
            "تینتیس",
            "چونتیس",
            "پینتیس",
            "چھتیس",
            "سینتیس",
            "اڑتیس",
            "انتالیس",
            "چالیس",
            "اکتالیس",
            "بیالیس",
            "تینتالیس",
            "چوالیس",
            "پینتالیس",
            "چھیالیس",
            "سینتالیس",
            "اڑتالیس",
            "انچاس",
            "پچاس",
            "اکاون",
            "باون",
            "ترپن",
            "چون",
            "پچپن",
            "چھپن",
            "ستاون",
            "اٹھاون",
            "انسٹھ",
            "ساٹھ",
            "اکسٹھ",
            "باسٹھ",
            "تریسٹھ",
            "چونسٹھ",
            "پینسٹھ",
            "چھیاسٹھ",
            "سڑسٹھ",
            "اڑسٹھ",
            "انہتر",
            "ستر",
            "اکہتر",
            "بہتر",
            "تہتر",
            "چوہتر",
            "پچہتر",
            "چھہتر",
            "ستتر",
            "اٹھہتر",
            "اناسی",
            "اسی",
            "اکیاسی",
            "بیاسی",
            "تراسی",
            "چوراسی",
            "پچاسی",
            "چھیاسی",
            "ستاسی",
            "اٹھاسی",
            "نواسی",
            "نوے",
            "اکانوے",
            "بانوے",
            "ترانوے",
            "چورانوے",
            "پچانوے",
            "چھیانوے",
            "ستانوے",
            "اٹھانوے",
            "ننانوے",
        )
}
