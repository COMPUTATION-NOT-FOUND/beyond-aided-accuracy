package pk.roshni.core.text

import kotlin.math.ln

/**
 * Mends words the recogniser misread, so Read mode speaks them instead of dropping them.
 *
 * A tester heard nothing for NOKhemicals on 2026-11-14, printed as NO Chemicals. A word is
 * left alone when it is a number, a short capital acronym, a known short form or a known
 * word. Otherwise these are tried in order, and the first that lands on known words wins.
 *
 * 1. Look-alike swaps, such as 0 for o, l for i, rn for m and K for C.
 * 2. A split into two or three known words, for words that already look broken or are long.
 * 3. One edit, for broken words of five or more letters, only when one candidate clearly wins.
 *
 * If nothing lands, the word is kept as printed and the noise filter decides. The case style
 * is kept: capitals stay capitals, and a mixed case word becomes Title Case.
 */
class OcrCorrector(
    private val lexicon: Lexicon,
) {
    fun correct(word: String): List<String> {
        val start = word.indexOfFirst { it.isLetterOrDigit() }
        if (start < 0 || lexicon.size == 0) return listOf(word)
        val end = word.indexOfLast { it.isLetterOrDigit() } + 1
        val core = word.substring(start, end)
        val fixed = fix(core) ?: return listOf(word)
        val cased = cased(core, fixed)
        return cased.mapIndexed { index, piece ->
            val before = if (index == 0) word.substring(0, start) else ""
            val after = if (index == cased.lastIndex) word.substring(end) else ""
            before + piece + after
        }
    }

    private fun fix(core: String): List<String>? {
        if (leftAlone(core)) return null
        val lower = core.lowercase()
        val broken = core.any { it.isDigit() } || !LatinWords.plausible(core)
        val canSplit = (broken || lower.length >= LONG_WORD) && lower.length <= MAX_SPLIT
        val canEdit = broken && lower.length >= MIN_EDIT
        return swapped(lower)?.let { listOf(it) }
            ?: (if (canSplit) split(lower) else null)
            ?: (if (canEdit) oneEdit(lower)?.let { listOf(it) } else null)
    }

    /** Numbers, known short forms, known words and short capital acronyms. */
    private fun leftAlone(core: String): Boolean =
        core.any { !it.isLatin() && !it.isDigit() } ||
            core.count { it.isDigit() } * 2 > core.length ||
            core.all { it.isDigit() } ||
            Abbreviations.known(core) ||
            core.lowercase() in lexicon ||
            (core.length <= MAX_ACRONYM && core.all { it.isUpperCase() })

    /** The most used known word reachable by look-alike swaps, with the fewest swaps. */
    private fun swapped(lower: String): String? {
        val found = mutableListOf<Pair<String, Int>>()
        variants(lower, 0, StringBuilder(), 0, found)
        return found
            .filter { (text, changes) -> changes > 0 && text.all { it.isLatin() } && text in lexicon }
            .minWithOrNull(compareBy<Pair<String, Int>> { it.second }.thenByDescending { lexicon.count(it.first) })
            ?.first
    }

    private fun variants(
        source: String,
        at: Int,
        built: StringBuilder,
        changes: Int,
        found: MutableList<Pair<String, Int>>,
    ) {
        if (found.size >= MAX_VARIANTS) return
        if (at == source.length) {
            found += built.toString() to changes
            return
        }
        val mark = built.length
        built.append(source[at])
        variants(source, at + 1, built, changes, found)
        built.setLength(mark)
        if (changes >= MAX_SWAPS) return
        for (swap in SINGLE[source[at]].orEmpty()) {
            built.append(swap)
            variants(source, at + 1, built, changes + 1, found)
            built.setLength(mark)
        }
        for ((from, to) in DOUBLE) {
            if (source.startsWith(from, at)) {
                built.append(to)
                variants(source, at + from.length, built, changes + 1, found)
                built.setLength(mark)
            }
        }
    }

    /** Two or three known pieces, fewer pieces first, then the most used. */
    private fun split(lower: String): List<String>? {
        var best: List<String>? = null
        var bestScore = Double.NEGATIVE_INFINITY
        val memo = HashMap<String, String?>()
        for (pieces in 2..MAX_PIECES) {
            for (cuts in cutsOf(lower.length, pieces)) {
                val parts = (listOf(0) + cuts + lower.length).zipWithNext { a, b -> lower.substring(a, b) }
                val resolved = parts.mapNotNull { part -> memo.getOrPut(part) { resolve(part) } }
                if (resolved.size < parts.size) continue
                val score = resolved.sumOf { ln(lexicon.count(it).toDouble()) }
                if (score > bestScore) {
                    best = resolved
                    bestScore = score
                }
            }
            if (best != null) return best
        }
        return null
    }

    private fun resolve(piece: String): String? {
        if (piece.length < MIN_PIECE && piece !in SHORT_WORDS) return null
        val word = if (piece in lexicon) piece else swapped(piece) ?: return null
        return word.takeIf { lexicon.count(it) >= MIN_PIECE_COUNT }
    }

    private fun cutsOf(
        length: Int,
        pieces: Int,
    ): List<List<Int>> =
        if (pieces == 2) {
            (1 until length).map { listOf(it) }
        } else {
            (1 until length - 1).flatMap { a -> (a + 1 until length).map { b -> listOf(a, b) } }
        }

    private fun oneEdit(lower: String): String? {
        val candidates = mutableSetOf<String>()
        for (i in 0..lower.length) {
            for (c in 'a'..'z') {
                candidates += lower.substring(0, i) + c + lower.substring(i)
                if (i < lower.length) candidates += lower.substring(0, i) + c + lower.substring(i + 1)
            }
            if (i < lower.length) candidates += lower.removeRange(i, i + 1)
            if (i < lower.length - 1) {
                candidates += lower.substring(0, i) + lower[i + 1] + lower[i] + lower.substring(i + 2)
            }
        }
        val ranked = candidates.filter { it != lower && it in lexicon }.sortedByDescending { lexicon.count(it) }
        val top = ranked.firstOrNull() ?: return null
        val second = ranked.getOrNull(1)?.let { lexicon.count(it) } ?: 0L
        return top.takeIf { lexicon.count(it) >= MIN_EDIT_COUNT && lexicon.count(it) >= second * CLEAR_WIN }
    }

    private fun cased(
        core: String,
        pieces: List<String>,
    ): List<String> {
        val letters = core.filter { it.isLatin() }
        val upper = letters.count { it.isUpperCase() }
        return when {
            letters.isNotEmpty() && upper >= letters.length * CAPS_SHARE -> pieces.map { it.uppercase() }
            upper == 0 -> pieces
            upper == 1 && letters.first().isUpperCase() ->
                pieces.mapIndexed { index, piece -> if (index == 0) piece.title() else piece }
            else -> pieces.map { it.title() }
        }
    }

    private companion object {
        const val MAX_ACRONYM = 3
        const val MAX_SWAPS = 3
        const val MAX_VARIANTS = 512
        const val MAX_PIECES = 3
        const val MAX_SPLIT = 24
        const val LONG_WORD = 12
        const val MIN_PIECE = 3
        const val MIN_PIECE_COUNT = 50L
        const val MIN_EDIT = 5
        const val MIN_EDIT_COUNT = 100L
        const val CLEAR_WIN = 3L

        /** A word with at least this share of capitals is printed in capitals. */
        const val CAPS_SHARE = 0.75

        val SINGLE =
            mapOf(
                '0' to listOf('o'),
                '1' to listOf('l', 'i'),
                '5' to listOf('s'),
                '8' to listOf('b'),
                'l' to listOf('i'),
                'i' to listOf('l'),
                'k' to listOf('c'),
            )
        val DOUBLE = listOf("rn" to "m", "vv" to "w", "cl" to "d")
        val SHORT_WORDS =
            "a i no of in on to is it at by or as an be do go up we he me my so us if"
                .split(' ')
                .toSet()
    }
}

private fun String.title() = replaceFirstChar { it.uppercaseChar() }

private fun Char.isLatin() = this in 'a'..'z' || this in 'A'..'Z'
