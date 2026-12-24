package pk.roshni.text

import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.read.PlacedLine

/** Where a block sits in the frame, in frame pixels. */
data class TextBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
)

/**
 * One block of recognised text, how much of the frame it covered, and the recogniser's
 * mean word confidence from 0 to 1. Read mode drops blocks it does not trust. [box] puts
 * the block back on the page, so the pieces of a stamp can be joined up.
 */
data class TextBlock(
    val text: String,
    val area: Int,
    val confidence: Float = 1f,
    val box: TextBox? = null,
)

/**
 * Latin text and digits from a frame.
 *
 * Blocks come back in reading order. An empty list means nothing was found. Null
 * means the recogniser failed. Implementations must not write the frame anywhere
 * and must not log the text.
 */
interface TextSource {
    suspend fun read(frame: RgbaFrame): List<TextBlock>?
}

/**
 * One line per printed line. A block of several lines shares its box out evenly. A block
 * with no box takes the next place down, so reading order stands in for the page.
 */
fun placedLines(blocks: List<TextBlock>): List<PlacedLine> {
    var nextTop = 0f
    return blocks.flatMap { block ->
        val lines =
            block.text
                .lines()
                .map { it.trim() }
                .filter { it.isNotEmpty() }
        val box =
            block.box ?: TextBox(0f, nextTop, STACKED_WIDTH, nextTop + STACKED_LINE * lines.size).also {
                nextTop = it.bottom
            }
        val each = (box.bottom - box.top) / lines.size.coerceAtLeast(1)
        lines.mapIndexed { n, line ->
            PlacedLine(line, block.confidence, box.left, box.top + n * each, box.right, box.top + (n + 1) * each)
        }
    }
}

private const val STACKED_WIDTH = 600f
private const val STACKED_LINE = 30f
