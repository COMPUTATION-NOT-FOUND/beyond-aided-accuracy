package pk.roshni.core.aim

import pk.roshni.core.quality.LumaFrame
import kotlin.math.abs

/**
 * A cheap look at a streamed frame before any model runs. It answers one question:
 * is there something with detail in the middle of the picture.
 *
 * The middle of the frame is cut into a grid. A cell is busy when neighbouring samples in
 * it differ enough, which print, a pack or a bank note do and a bare wall, a table top or
 * the sky do not. The frame holds a subject when enough cells are busy.
 *
 * It cannot tell text from an object, and a patterned cloth counts as a subject. It only
 * tells a user who cannot see the screen that the camera is on something and not on nothing.
 * The cut points are first guesses and were not tuned on photos.
 */
object SubjectCheck {
    /** The share of middle cells that hold detail, 0 to 1. */
    fun busyFraction(frame: LumaFrame): Double {
        val left = (frame.width * MARGIN).toInt()
        val top = (frame.height * MARGIN).toInt()
        val cellWidth = (frame.width - 2 * left) / GRID
        val cellHeight = (frame.height - 2 * top) / GRID
        if (cellWidth < MIN_CELL || cellHeight < MIN_CELL) return 0.0
        var busy = 0
        for (row in 0 until GRID) {
            for (column in 0 until GRID) {
                val cell = Cell(left + column * cellWidth, top + row * cellHeight, cellWidth, cellHeight)
                if (detail(frame, cell) >= BUSY_DETAIL) busy += 1
            }
        }
        return busy.toDouble() / (GRID * GRID)
    }

    fun present(frame: LumaFrame): Boolean = busyFraction(frame) >= PRESENT_FRACTION

    private class Cell(
        val x: Int,
        val y: Int,
        val width: Int,
        val height: Int,
    )

    /** The mean change between a sample and the ones to its right and below it. */
    private fun detail(
        frame: LumaFrame,
        cell: Cell,
    ): Double {
        val step = maxOf(1, minOf(cell.width, cell.height) / SAMPLES)
        var sum = 0L
        var count = 0
        var y = cell.y
        while (y + step < cell.y + cell.height) {
            var x = cell.x
            while (x + step < cell.x + cell.width) {
                val here = frame.at(x, y)
                sum += abs(here - frame.at(x + step, y)) + abs(here - frame.at(x, y + step))
                count += 1
                x += step
            }
            y += step
        }
        return if (count == 0) 0.0 else sum.toDouble() / count
    }

    /** The outer fifth on each side is ignored, the subject is held in the middle. */
    private const val MARGIN = 0.2
    private const val GRID = 6
    private const val MIN_CELL = 4
    private const val SAMPLES = 8
    private const val BUSY_DETAIL = 12.0
    private const val PRESENT_FRACTION = 0.35
}

/**
 * Turns the frame by frame answer of [SubjectCheck] into one event, the moment a
 * subject has settled in view. A steady tick was felt as random buzzing, so there is
 * one tick on arrival and silence until the subject has left and another arrives.
 */
class SubjectMonitor(
    private val settleFrames: Int = SETTLE_FRAMES,
    private val minGapMs: Long = MIN_GAP_MS,
) {
    private var seen = 0
    private var missed = 0
    private var told = false
    private var lastTickAt: Long? = null

    /** True when this frame is the one to tick on. */
    fun observe(
        present: Boolean,
        now: Long,
    ): Boolean {
        if (!present) {
            seen = 0
            missed += 1
            if (missed >= settleFrames) told = false
            return false
        }
        missed = 0
        seen += 1
        val last = lastTickAt
        val rested = last == null || now - last >= minGapMs
        if (told || seen < settleFrames || !rested) return false
        told = true
        lastTickAt = now
        return true
    }

    fun reset() {
        seen = 0
        missed = 0
        told = false
    }

    /**
     * Counts the subject now in view as already told. Used right after an answer,
     * so the item the user just scanned gives no tick. The next tick needs it to leave first.
     */
    fun settle() {
        seen = 0
        missed = 0
        told = true
    }

    /**
     * The user is sweeping the phone to find something. Whatever settles in view
     * next gives a tick, even the item that was just told and even inside the usual gap.
     */
    fun search() {
        seen = 0
        missed = 0
        told = false
        lastTickAt = null
    }

    private companion object {
        const val SETTLE_FRAMES = 2
        const val MIN_GAP_MS = 1500L
    }
}
