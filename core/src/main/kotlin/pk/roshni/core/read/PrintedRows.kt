package pk.roshni.core.read

import pk.roshni.core.expiry.ExpiryDateParser
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** One line the OCR read, with its box in frame pixels. */
data class PlacedLine(
    val text: String,
    val confidence: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val middle: Float get() = (top + bottom) / 2
}

/** Lines that sit side by side on one printed row, left to right. */
data class PrintedRow(
    val lines: List<PlacedLine>,
) {
    val text: String get() = lines.joinToString(" ") { it.text }
    val left: Float get() = lines.minOf { it.left }
    val top: Float get() = lines.minOf { it.top }
    val right: Float get() = lines.maxOf { it.right }
    val bottom: Float get() = lines.maxOf { it.bottom }
    val height: Float get() = lines.maxOf { it.height }
    val confidence: Float get() = lines.minOf { it.confidence }
}

/**
 * Puts OCR lines back into the rows they were printed on.
 *
 * The detector cuts a stamp into pieces, so "14", "MAR" and "2026" arrive as three lines
 * that sort among the lines of the row below when the pack is tilted. A date can only be
 * parsed once its pieces are next to each other again. Each line is compared with the
 * last line of a row, not with the row as a whole, so a tilted row is followed along.
 */
object PrintedRows {
    private const val TALL = 1.5f
    private const val MOST_OVERLAP = 0.25f
    private const val FURTHEST_GAP = 3f
    private const val MOST_DRIFT = 0.6f
    private const val LABEL_REACH = 1.5f

    fun group(lines: List<PlacedLine>): List<PrintedRow> {
        val upright = if (isSideways(lines)) lines.map(::turned) else lines
        val rows = mutableListOf<MutableList<PlacedLine>>()
        for (line in upright.sortedBy { it.left }) {
            val row = rows.filter { follows(it.last(), line) }.minByOrNull { abs(it.last().middle - line.middle) }
            if (row == null) rows += mutableListOf(line) else row += line
        }
        return rows.map(::PrintedRow).sortedBy { it.lines.first().middle }
    }

    /**
     * The rows as text for the date parser. A label printed alone above a date moves down
     * to the date it stands over, so two labels over two dates each find their own date.
     */
    fun stampText(rows: List<PrintedRow>): String {
        val labels = rows.flatMap { it.lines }.filter { ExpiryDateParser.isOnlyALabel(it.text) }
        val labelOf = mutableMapOf<PlacedLine, PlacedLine>()
        for (row in rows.filterNot { ExpiryDateParser.hasALabel(it.text) }) {
            for (line in row.lines.filter { it.text.any(Char::isDigit) }) {
                labels.firstOrNull { it !in labelOf.values && standsOver(it, line) }?.let { labelOf[line] = it }
            }
        }
        return rows
            .map { row ->
                row.lines
                    .filter { it !in labelOf.values }
                    .joinToString(" ") { line -> labelOf[line]?.let { "${it.text} ${line.text}" } ?: line.text }
            }.filter { it.isNotEmpty() }
            .joinToString("\n")
    }

    private fun follows(
        last: PlacedLine,
        line: PlacedLine,
    ): Boolean {
        val shared = min(last.right, line.right) - max(last.left, line.left)
        val gap = line.left - last.right
        return shared <= MOST_OVERLAP * min(last.width, line.width) &&
            gap <= FURTHEST_GAP * max(last.height, line.height) &&
            abs(last.middle - line.middle) <= MOST_DRIFT * min(last.height, line.height)
    }

    private fun standsOver(
        label: PlacedLine,
        line: PlacedLine,
    ): Boolean =
        min(label.right, line.right) > max(label.left, line.left) &&
            line.top >= label.middle &&
            line.top - label.bottom <= LABEL_REACH * label.height

    private fun isSideways(lines: List<PlacedLine>): Boolean =
        lines.count { it.height > TALL * it.width } * 2 > lines.size

    /**
     * Tall boxes are read after a quarter turn, so a line that reads well runs down the
     * frame and the next line sits to its left. This maps a line to where it would be on
     * the upright page. Text running up the frame reads as noise and is not recoverable here.
     */
    private fun turned(line: PlacedLine): PlacedLine =
        line.copy(left = line.top, top = -line.right, right = line.bottom, bottom = -line.left)
}
