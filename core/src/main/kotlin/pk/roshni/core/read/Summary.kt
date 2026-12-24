package pk.roshni.core.read

import pk.roshni.core.text.Abbreviations

/**
 * A short extractive summary said before the parts of a long page. It only picks
 * whole rows that are already on the page, so it never says a word the page does not hold.
 *
 * The heading comes first. Then rows that carry a fact: a "label: value" row, an amount
 * with Rs, a date, or a number with a unit. Words left over go to the row whose words come
 * up most often on the page. A row that does not fit whole is skipped.
 */
object Summary {
    const val MOST_WORDS = 20
    const val MIN_PARTS = 3
    private const val CONTENT_LENGTH = 4
    private val SPACES = Regex("\\s+")
    private val FIELD = Regex("^[^:]+:\\s*\\S.*")
    private val MONEY = Regex("(?i)(^|\\s)(rs\\.?|pkr|rupees?)(\\s|\\d|$)")
    private val DATE =
        Regex(
            "(?i)\\b\\d{1,2}[/.-]\\d{1,2}[/.-]\\d{2,4}\\b|" +
                "\\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\.?\\s*\\d{2,4}\\b",
        )

    /** The summary of a page, or null when it would add nothing beyond the heading. */
    fun of(
        heading: String,
        rows: List<String>,
        mostWords: Int = MOST_WORDS,
    ): String? {
        val picked = mutableListOf<String>()
        var used = 0

        fun take(row: String): Boolean {
            val size = words(row).size
            if (size == 0 || used + size > mostWords || row in picked) return false
            picked += row
            used += size
            return true
        }
        take(heading)
        val start = picked.size
        rows.filter(::holdsFact).forEach(::take)
        if (used < mostWords) {
            val counts = rows.flatMap(::contentWords).groupingBy { it }.eachCount()
            rows
                .filterNot { it in picked }
                .map { row -> row to contentWords(row).sumOf { (counts[it] ?: 0) - 1 } }
                .filter { it.second > 0 }
                .maxByOrNull { it.second }
                ?.let { take(it.first) }
        }
        return if (picked.size == start) null else picked.joinToString(". ")
    }

    private fun holdsFact(row: String): Boolean {
        val words = words(row)
        return FIELD.matches(row) ||
            MONEY.containsMatchIn(row) ||
            DATE.containsMatchIn(row) ||
            words.zipWithNext().any { (a, b) -> Abbreviations.isNumber(a) && Abbreviations.isUnit(b) }
    }

    private fun words(row: String) = row.split(SPACES).filter { it.isNotEmpty() }

    private fun contentWords(row: String) =
        words(row)
            .map { word -> word.filter { it.isLetter() }.lowercase() }
            .filter { it.length >= CONTENT_LENGTH }
            .distinct()
}
