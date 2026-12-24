package pk.roshni.core.read

import pk.roshni.core.text.Abbreviations
import pk.roshni.core.text.LatinWords

/**
 * A page cut into what is spoken at one time. The first part is the heading. A page of
 * [Summary.MIN_PARTS] parts or more may have a [summary], which is said before part one.
 */
data class ReadDocument(
    val parts: List<String>,
    val summary: String? = null,
)

/**
 * Cuts a page into parts a listener can take in.
 *
 * Noise goes first. Rows then gather into blocks by how close they sit, and a part never
 * crosses from one block to the next. A "label: value" row is never cut. A page short
 * enough to say at once stays one part.
 */
object DocumentChunker {
    const val PART_WORDS = 12
    private const val MOST_HEADING_WORDS = 6
    private const val HEADING_SIZE = 1.2f
    private const val BLOCK_GAP = 1.5f
    private val SPACES = Regex("\\s+")
    private val FIELD = Regex("^[^:]+:\\s*\\S.*")

    fun chunk(
        rows: List<PrintedRow>,
        partWords: Int = PART_WORDS,
        correct: (String) -> List<String> = ::listOf,
    ): ReadDocument {
        val clean = rows.mapNotNull { cleaned(it, correct) }.sortedBy { it.row.top }
        if (clean.isEmpty()) return ReadDocument(emptyList())
        if (clean.sumOf { it.words.size } <= partWords) {
            return ReadDocument(listOf(clean.joinToString(" ") { it.text }))
        }
        val heading = headingOf(clean)
        val blocks = blocksOf(clean.filter { it !== heading })
        val parts = partsOf(listOf(heading), partWords) + blocks.flatMap { partsOf(it, partWords) }
        val summary =
            if (parts.size < Summary.MIN_PARTS) null else Summary.of(heading.text, blocks.flatten().map { it.text })
        return ReadDocument(parts, summary)
    }

    /**
     * The row without its noise, or null when noise is most of it. Words are mended
     * by [correct] first, and a unit such as g is kept when a number comes just before it.
     */
    private fun cleaned(
        row: PrintedRow,
        correct: (String) -> List<String>,
    ): Clean? {
        val words =
            row.text
                .split(SPACES)
                .filter { it.isNotEmpty() }
                .flatMap(correct)
        val kept =
            words.filterIndexed { index, word ->
                LatinWords.plausible(word) ||
                    index > 0 &&
                    Abbreviations.isNumber(words[index - 1]) &&
                    Abbreviations.isUnit(word)
            }
        return if (kept.isEmpty() || kept.size * 2 < words.size) null else Clean(row, kept)
    }

    private fun headingOf(rows: List<Clean>): Clean {
        val middle = (rows.first().row.top + rows.last().row.top) / 2
        val usual = rows.map { it.row.height }.sorted()[rows.size / 2]
        return rows
            .filter { it.row.top <= middle && it.words.size <= MOST_HEADING_WORDS }
            .filter { it.row.height >= HEADING_SIZE * usual }
            .maxByOrNull { it.row.height } ?: rows.first()
    }

    private fun blocksOf(rows: List<Clean>): List<List<Clean>> {
        val blocks = mutableListOf<MutableList<Clean>>()
        for (row in rows) {
            val block = blocks.lastOrNull { joins(it.last(), row) }
            if (block == null) blocks += mutableListOf(row) else block += row
        }
        return blocks.sortedWith(compareBy({ it.first().row.top }, { it.first().row.left }))
    }

    private fun joins(
        last: Clean,
        row: Clean,
    ): Boolean {
        val a = last.row
        val b = row.row
        return b.top - a.bottom <= BLOCK_GAP * maxOf(a.height, b.height) &&
            minOf(a.right, b.right) > maxOf(a.left, b.left)
    }

    private fun partsOf(
        block: List<Clean>,
        partWords: Int,
    ): List<String> {
        val parts = mutableListOf<String>()
        val open = mutableListOf<String>()

        fun flush() {
            if (open.isNotEmpty()) parts += open.joinToString(" ")
            open.clear()
        }
        for (row in block) {
            if (row.words.size <= partWords || FIELD.matches(row.text)) {
                if (open.size + row.words.size > partWords) flush()
                open += row.words
            } else {
                flush()
                parts += row.words.chunked(partWords).map { it.joinToString(" ") }
            }
        }
        flush()
        return parts
    }

    private class Clean(
        val row: PrintedRow,
        val words: List<String>,
    ) {
        val text: String get() = words.joinToString(" ")
    }
}
