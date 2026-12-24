package pk.roshni.core.expiry

import java.time.LocalDate
import java.time.YearMonth

/** What a date on the package was labelled as, judged from the words just before it. */
enum class DateLabel { EXPIRY, MANUFACTURE, NONE }

/**
 * One date found in recognised text.
 *
 * [day] is null when only month and year were printed. [ambiguous] is true when the
 * day and month could be either way round, in which case the parser returns both
 * readings and never picks one. [source] is the exact substring the date came from,
 * kept so the spoken output and the study log can point at what was read.
 */
data class DateCandidate(
    val year: Int,
    val month: Int,
    val day: Int?,
    val source: String,
    val label: DateLabel,
    val ambiguous: Boolean,
) {
    /** The last day the date covers. A month only date covers the whole month. */
    fun lastDay(): LocalDate = day?.let { LocalDate.of(year, month, it) } ?: YearMonth.of(year, month).atEndOfMonth()
}

/**
 * The parser's answer. [best] is set only when the choice is not a guess. That means
 * one of: a candidate labelled as expiry, the only candidate found, or the one that is
 * not labelled manufacture when exactly two were found. Otherwise the caller reads
 * out every candidate and lets the user judge.
 */
data class ExpiryReading(
    val candidates: List<DateCandidate>,
    val best: DateCandidate?,
) {
    val isEmpty: Boolean get() = candidates.isEmpty()
}

/**
 * Finds dates in text recognised from packaging.
 *
 * Deterministic and pure. No model. Handles DD/MM/YY, DD/MM/YYYY, DD-MM-YY, DD.MM.YY,
 * DD MM YYYY, MM/YY, MM/YYYY, YYYY-MM-DD, YYYY/MM/DD, DD MMM YYYY, DDMMMYYYY, DDth MMMM
 * YYYY, MMM YYYY, MMM DD YYYY, and the labels EXP, EXPIRY, EXPIRES, BEST BEFORE, BB,
 * BBE, USE BY, MFG, MFD, MANUFACTURED, PKD, PACKED, PROD. Common OCR slips inside a date,
 * the letter O for zero and I or l for one, are corrected before matching. Ambiguous day
 * and month order is reported, never resolved.
 */
class ExpiryDateParser(
    private val today: LocalDate = LocalDate.now(),
) {
    fun parse(text: String): ExpiryReading {
        val cleaned = normalise(text.replace(SPACE_RUN, " "))
        val matches = mutableListOf<Pair<MatchResult, Pattern>>()

        for (pattern in patterns) {
            val fresh =
                pattern.regex.findAll(cleaned).filterNot { m ->
                    matches.any { it.first.range.overlaps(m.range) }
                }
            for (match in fresh) {
                if (pattern.build(match, DateLabel.NONE).isNotEmpty()) matches += match to pattern
            }
        }

        // Labels are read in text order, and a label never reaches past the previous date.
        val found = mutableListOf<DateCandidate>()
        var previousEnd = 0
        for ((match, pattern) in matches.sortedBy { it.first.range.first }) {
            found += pattern.build(match, labelBefore(cleaned, previousEnd, match.range.first))
            previousEnd = match.range.last + 1
        }
        // A pack often prints the same stamp twice. One date read twice is still one date.
        val distinct = found.distinctBy { listOf(it.year, it.month, it.day, it.label, it.ambiguous) }
        return ExpiryReading(distinct, chooseBest(distinct))
    }

    private fun chooseBest(candidates: List<DateCandidate>): DateCandidate? {
        val expiry = candidates.filter { it.label == DateLabel.EXPIRY }
        val sources = candidates.map { it.source }.distinct()
        val manufacture = candidates.filter { it.label == DateLabel.MANUFACTURE }.map { it.source }.distinct()
        return when {
            expiry.isNotEmpty() -> expiry.singleOrNull()
            sources.size == 1 -> candidates.singleOrNull()
            sources.size == 2 && manufacture.size == 1 ->
                candidates
                    .filter { it.source != manufacture.single() }
                    .singleOrNull()
            else -> null
        }
    }

    private fun labelBefore(
        text: String,
        floor: Int,
        position: Int,
    ): DateLabel {
        val start = (position - LABEL_WINDOW).coerceAtLeast(floor)
        val window = text.substring(start, position).uppercase()
        val expiryAt =
            expiryWords
                .findAll(window)
                .lastOrNull()
                ?.range
                ?.first
        val manufactureAt =
            manufactureWords
                .findAll(window)
                .lastOrNull()
                ?.range
                ?.first
        return when {
            expiryAt == null && manufactureAt == null -> DateLabel.NONE
            expiryAt == null -> DateLabel.MANUFACTURE
            manufactureAt == null -> DateLabel.EXPIRY
            expiryAt > manufactureAt -> DateLabel.EXPIRY
            else -> DateLabel.MANUFACTURE
        }
    }

    private fun yearOf(raw: String): Int? {
        val n = raw.toIntOrNull() ?: return null
        val year = if (raw.length == 2) CENTURY + n else n
        return year.takeIf { it in today.year - PAST_YEARS..today.year + FUTURE_YEARS }
    }

    private fun monthOf(raw: String): Int? = raw.toIntOrNull()?.takeIf { it in 1..MONTHS }

    private fun monthNameOf(raw: String): Int? {
        val word = raw.lowercase().let { if (it == MISREAD_JULY) "jul" else it }
        return monthNames[word.take(MONTH_ABBREVIATION)]?.takeIf { fullMonths[it - 1].startsWith(word) }
    }

    private fun dayOf(
        raw: String,
        year: Int,
        month: Int,
    ): Int? = raw.toIntOrNull()?.takeIf { it in 1..YearMonth.of(year, month).lengthOfMonth() }

    private fun numeric(
        first: String,
        second: String,
        yearRaw: String,
        source: String,
        label: DateLabel,
    ): List<DateCandidate> {
        val year = yearOf(yearRaw) ?: return emptyList()
        val dayMonth = monthOf(second)?.let { m -> dayOf(first, year, m)?.let { d -> d to m } }
        val monthDay = monthOf(first)?.let { m -> dayOf(second, year, m)?.let { d -> d to m } }
        return when {
            dayMonth != null && monthDay != null && dayMonth != monthDay ->
                listOf(
                    DateCandidate(year, dayMonth.second, dayMonth.first, source, label, ambiguous = true),
                    DateCandidate(year, monthDay.second, monthDay.first, source, label, ambiguous = true),
                )
            dayMonth != null -> listOf(DateCandidate(year, dayMonth.second, dayMonth.first, source, label, false))
            monthDay != null -> listOf(DateCandidate(year, monthDay.second, monthDay.first, source, label, false))
            else -> emptyList()
        }
    }

    private fun monthYear(
        monthRaw: String,
        yearRaw: String,
        source: String,
        label: DateLabel,
    ): List<DateCandidate> {
        val year = yearOf(yearRaw) ?: return emptyList()
        val month = monthOf(monthRaw) ?: return emptyList()
        return listOf(DateCandidate(year, month, null, source, label, false))
    }

    private fun named(
        dayRaw: String?,
        monthRaw: String,
        yearRaw: String,
        source: String,
        label: DateLabel,
    ): List<DateCandidate> {
        val year = yearOf(yearRaw) ?: return emptyList()
        val month = monthNameOf(monthRaw) ?: return emptyList()
        if (dayRaw == null) return listOf(DateCandidate(year, month, null, source, label, false))
        val day = dayOf(dayRaw, year, month) ?: return emptyList()
        return listOf(DateCandidate(year, month, day, source, label, false))
    }

    private fun iso(
        yearRaw: String,
        monthRaw: String,
        dayRaw: String,
        source: String,
        label: DateLabel,
    ): List<DateCandidate> {
        val year = yearOf(yearRaw) ?: return emptyList()
        val month = monthOf(monthRaw) ?: return emptyList()
        val day = dayOf(dayRaw, year, month) ?: return emptyList()
        return listOf(DateCandidate(year, month, day, source, label, false))
    }

    private inner class Pattern(
        val regex: Regex,
        val build: (MatchResult, DateLabel) -> List<DateCandidate>,
    )

    private val patterns: List<Pattern> =
        listOf(
            // 2026-04-12, 2026/04/12
            Pattern(Regex("""\b(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})\b""")) { m, l ->
                iso(m.groupValues[1], m.groupValues[2], m.groupValues[3], m.value, l)
            },
            // 12/04/2026, 12-04-26, 12.04.26
            Pattern(Regex("""\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2}|\d{4})\b""")) { m, l ->
                numeric(m.groupValues[1], m.groupValues[2], m.groupValues[3], m.value, l)
            },
            // 12 04 2026, only with the whole year, since two short numbers in a row are rarely a date
            Pattern(Regex("""\b(\d{1,2}) (\d{1,2}) (\d{4})\b""")) { m, l ->
                numeric(m.groupValues[1], m.groupValues[2], m.groupValues[3], m.value, l)
            },
            // 12 APR 2026, 12APR2026, 12 April 26, 12-APR-2026, 12th of April 2026
            Pattern(
                Regex("""\b(\d{1,2})$ORDINAL[ \-./]?(?:(?i:of) )?([A-Za-z]{3,9})[ \-./,]?(\d{2}|\d{4})\b"""),
            ) { m, l ->
                named(m.groupValues[1], m.groupValues[2], m.groupValues[3], m.value, l)
            },
            // APR 12, 2026 and APR 12 2026 and April 12th, 2026
            Pattern(Regex("""\b([A-Za-z]{3,9})[ \-.]?(\d{1,2})$ORDINAL,?[ ]?(\d{4})\b""")) { m, l ->
                named(m.groupValues[2], m.groupValues[1], m.groupValues[3], m.value, l)
            },
            // APR 2026, APR-26, April 2026
            Pattern(Regex("""\b([A-Za-z]{3,9})[ \-./]?(\d{2}|\d{4})\b""")) { m, l ->
                named(null, m.groupValues[1], m.groupValues[2], m.value, l)
            },
            // 04/2026, 04/26, 04-26
            Pattern(Regex("""\b(\d{1,2})[/.\-](\d{2}|\d{4})\b""")) { m, l ->
                monthYear(m.groupValues[1], m.groupValues[2], m.value, l)
            },
        )

    companion object {
        /** True when the text is a date label and nothing else, such as "BEST BEFORE:". */
        fun isOnlyALabel(text: String): Boolean = onlyALabel.matches(text.uppercase())

        /** True when the text holds a date label anywhere. */
        fun hasALabel(text: String): Boolean {
            val upper = text.uppercase()
            return expiryWords.containsMatchIn(upper) || manufactureWords.containsMatchIn(upper)
        }

        /** OCR lines can end in a space, so joined pieces read "13 MAR 2028". */
        private val SPACE_RUN = Regex("[ \\t]+")

        private const val LABEL_WINDOW = 24
        private const val CENTURY = 2000
        private const val PAST_YEARS = 15
        private const val FUTURE_YEARS = 15
        private const val MONTHS = 12
        private const val MONTH_ABBREVIATION = 3
        private const val ORDINAL = "(?i:st|nd|rd|th)?"

        /** The OCR reads the L of JUL as I. No other month looks like this. */
        private const val MISREAD_JULY = "jui"

        private const val EXPIRY_WORDS = "EXP\\w*|BEST BEFORE|BEST BY|BBE?|USE BY|USE BEFORE"
        private const val MANUFACTURE_WORDS = "MFG|MFD|MANUFACTUR\\w*|PKD|PACKED|PROD|DOM"

        private val expiryWords = Regex("\\b($EXPIRY_WORDS)\\b")
        private val manufactureWords = Regex("\\b($MANUFACTURE_WORDS)\\b")
        private val onlyALabel = Regex("\\s*($EXPIRY_WORDS|$MANUFACTURE_WORDS)\\.?(\\s+DATE)?\\s*[:.\\-]?\\s*")

        private val fullMonths =
            listOf(
                "january",
                "february",
                "march",
                "april",
                "may",
                "june",
                "july",
                "august",
                "september",
                "october",
                "november",
                "december",
            )

        private val monthNames: Map<String, Int> =
            fullMonths.withIndex().associate { (i, name) -> name.take(MONTH_ABBREVIATION) to i + 1 }

        /** Corrects OCR letter for digit slips where a letter sits inside a number or starts one. */
        private fun normalise(text: String): String {
            val chars = text.toCharArray()
            for (i in chars.indices) {
                val c = chars[i]
                val fix =
                    when (c) {
                        'O', 'o' -> '0'
                        'I', 'l', '|' -> '1'
                        else -> null
                    } ?: continue
                val before = chars.getOrNull(i - 1)
                val after = chars.getOrNull(i + 1)
                val insideNumber = before.isDigitLike() && after.isDigitLike()
                val startsNumber = (before == null || !before.isLetter()) && after != null && after.isDigit()
                if (insideNumber || startsNumber) chars[i] = fix
            }
            return String(chars)
        }

        private fun Char?.isDigitLike(): Boolean = this != null && (this.isDigit() || this in "/.-")

        private fun IntRange.overlaps(other: IntRange): Boolean = first <= other.last && other.first <= last
    }
}
