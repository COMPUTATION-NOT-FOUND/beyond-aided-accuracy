package pk.roshni.core.read

import kotlin.math.max
import kotlin.math.min

/**
 * Joins several reads of one document into one better read.
 *
 * A hand held pack moves, so one frame garbles what the next frame reads well. The frame
 * with the most text keeps its layout. Every row of it is then matched with the same row
 * in the other frames, and each word is decided by a vote weighted by confidence. A row
 * that only one frame saw, with low confidence, is dropped as noise.
 */
class ReadingFusion {
    private val frames = ArrayDeque<List<PrintedRow>>()

    val frameCount: Int get() = frames.size

    fun add(rows: List<PrintedRow>) {
        if (rows.isEmpty()) return
        frames.addLast(rows)
        if (frames.size > MOST_FRAMES) frames.removeFirst()
    }

    /**
     * True when [rows] share enough with any frame held to be the same page. Any frame, since
     * a hand held pack shows a different side of itself from one moment to the next.
     */
    fun sameDocument(rows: List<PrintedRow>): Boolean {
        if (frames.isEmpty()) return true
        if (rows.isEmpty()) return false
        return frames.any { frame ->
            rows.count { match(it, frame) != null } >= SAME_SHARE * min(rows.size, frame.size)
        }
    }

    /** The share of rows in the best frame that another frame also saw. */
    fun supported(): Float {
        val base = frames.maxByOrNull(::weight) ?: return 0f
        val others = frames.filter { it !== base }
        return base.count { row -> others.any { match(row, it) != null } }.toFloat() / base.size
    }

    fun rows(): List<PrintedRow> {
        val base = frames.maxByOrNull(::weight) ?: return emptyList()
        val others = frames.filter { it !== base }
        val kept =
            base.mapNotNull { row ->
                val support = others.mapNotNull { match(row, it) }
                if (support.isEmpty() && row.confidence < SURE) null else fused(row, support)
            }
        return (kept + seenOutsideBase(base, others)).sortedBy { it.top }
    }

    private fun match(
        row: PrintedRow,
        frame: List<PrintedRow>,
    ): PrintedRow? {
        val key = key(row.text)
        return frame
            .map { it to distance(key, key(it.text)) }
            .filter { it.second <= SAME_ROW }
            .minByOrNull { it.second }
            ?.first
    }

    /** Rows the best frame missed, kept when two other frames agree on them. */
    private fun seenOutsideBase(
        base: List<PrintedRow>,
        others: List<List<PrintedRow>>,
    ): List<PrintedRow> {
        val groups = mutableListOf<MutableList<Pair<Int, PrintedRow>>>()
        others.forEachIndexed { index, frame ->
            val shift = shiftTo(base, frame) ?: return@forEachIndexed
            for (row in frame.filter { match(it, base) == null }) {
                val moved = moved(row, shift)
                val group = groups.firstOrNull { distance(key(it.first().second.text), key(row.text)) <= SAME_ROW }
                if (group == null) groups += mutableListOf(index to moved) else group += index to moved
            }
        }
        return groups
            .filter { group -> group.map { it.first }.distinct().size >= MIN_OUTSIDE_FRAMES }
            .map { group -> fused(group.first().second, group.drop(1).map { it.second }) }
    }

    /** How far [frame] sits from [base], measured on the rows they share. */
    private fun shiftTo(
        base: List<PrintedRow>,
        frame: List<PrintedRow>,
    ): Pair<Float, Float>? {
        val pairs = frame.mapNotNull { row -> match(row, base)?.let { row to it } }
        if (pairs.isEmpty()) return null
        val across = pairs.map { (row, same) -> same.left - row.left }.average().toFloat()
        val down = pairs.map { (row, same) -> same.top - row.top }.average().toFloat()
        return across to down
    }

    private fun fused(
        row: PrintedRow,
        support: List<PrintedRow>,
    ): PrintedRow {
        val words = wordsOf(row)
        val ballots = words.map { mutableMapOf(it.text to it.weight) }
        support.forEach { vote(words, wordsOf(it), ballots) }
        val text = ballots.joinToString(" ") { ballot -> ballot.maxBy { it.value }.key }
        val confidence = (support + row).maxOf { it.confidence }
        return PrintedRow(listOf(PlacedLine(text, confidence, row.left, row.top, row.right, row.bottom)))
    }

    /** Each word of the other row votes once. Exact matches claim their place first. */
    private fun vote(
        words: List<Word>,
        other: List<Word>,
        ballots: List<MutableMap<String, Float>>,
    ) {
        val open = other.toMutableList()
        val free = words.indices.toMutableList()
        for (index in words.indices) {
            val same = open.firstOrNull { it.key == words[index].key } ?: continue
            cast(ballots[index], same)
            open -= same
            free -= index
        }
        for (index in free) {
            val near =
                open
                    .map { it to distance(words[index].key, it.key) }
                    .filter { it.second <= SAME_WORD }
                    .minByOrNull { it.second }
                    ?.first ?: continue
            cast(ballots[index], near)
            open -= near
        }
    }

    private data class Word(
        val text: String,
        val key: String,
        val weight: Float,
    )

    private companion object {
        const val MOST_FRAMES = 8
        const val SAME_SHARE = 0.5f
        const val SAME_ROW = 0.34f
        const val SAME_WORD = 0.5f
        const val SURE = 0.8f
        const val MIN_OUTSIDE_FRAMES = 2
        val SPACES = Regex("\\s+")

        fun weight(frame: List<PrintedRow>): Float =
            frame.sumOf { (it.confidence * it.text.length).toDouble() }.toFloat()

        fun moved(
            row: PrintedRow,
            shift: Pair<Float, Float>,
        ): PrintedRow {
            val (across, down) = shift
            return PrintedRow(
                row.lines.map {
                    it.copy(
                        left = it.left + across,
                        top = it.top + down,
                        right = it.right + across,
                        bottom = it.bottom + down,
                    )
                },
            )
        }

        fun cast(
            ballot: MutableMap<String, Float>,
            word: Word,
        ) {
            ballot[word.text] = (ballot[word.text] ?: 0f) + word.weight
        }

        fun wordsOf(row: PrintedRow): List<Word> =
            row.lines.flatMap { line ->
                line.text
                    .split(SPACES)
                    .filter { it.isNotEmpty() }
                    .map { Word(it, it.uppercase(), line.confidence) }
            }

        fun key(text: String): String = text.uppercase().filterNot { it.isWhitespace() }

        /** Edit distance as a share of the longer text. */
        fun distance(
            a: String,
            b: String,
        ): Float {
            if (a.isEmpty() && b.isEmpty()) return 0f
            var before = IntArray(b.length + 1) { it }
            var now = IntArray(b.length + 1)
            for (i in a.indices) {
                now[0] = i + 1
                for (j in b.indices) {
                    val swap = before[j] + if (a[i] == b[j]) 0 else 1
                    now[j + 1] = min(swap, min(before[j + 1], now[j]) + 1)
                }
                val done = before
                before = now
                now = done
            }
            return before[b.length].toFloat() / max(a.length, b.length)
        }
    }
}
