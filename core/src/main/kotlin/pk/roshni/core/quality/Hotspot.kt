package pk.roshni.core.quality

/**
 * A shine on the thing being held, found on the subsampled luma grid.
 *
 * A tester heard "too much shine" on 2026-11-14 with no shine in view. The old rule counted
 * bright pixels over the whole frame, so a white page, a bright window or a lit table all
 * passed. A reflection looks different. It is one compact blob of blown pixels, near the
 * middle where the user aims, with darker surface around it, in a scene that is not bright
 * all over. All four must hold.
 */
internal object Hotspot {
    /** Cut points for a hotspot. Provisional, set on synthetic frames, like the other checks. */
    const val MIN_SHARE = 0.015
    const val MAX_SHARE = 0.35
    const val EDGE = 0.15
    const val MAX_RING_LUMA = 220.0
    const val MAX_MEAN_LUMA = 190.0
    const val SATURATED = 250
    private const val RING_DIVISOR = 16
    private const val MIN_RING = 2

    /**
     * The share of the grid the hotspot covers, or 0.0 when there is none. [grid] holds
     * [width] times [height] luma values in row order, already subsampled.
     */
    fun share(
        grid: IntArray,
        width: Int,
        height: Int,
        mean: Double,
    ): Double {
        if (mean >= MAX_MEAN_LUMA) return 0.0
        val blob = largestBlob(grid, width, height)
        val share = blob.size.toDouble() / grid.size
        val qualifies =
            share in MIN_SHARE..MAX_SHARE &&
                centred(blob, width, height) &&
                ringMean(grid, width, height, blob) <= MAX_RING_LUMA
        return if (qualifies) share else 0.0
    }

    private fun centred(
        blob: IntArray,
        width: Int,
        height: Int,
    ): Boolean {
        val x = blob.sumOf { (it % width).toDouble() } / blob.size / width
        val y = blob.sumOf { (it / width).toDouble() } / blob.size / height
        val inner = EDGE..(1.0 - EDGE)
        return x in inner && y in inner
    }

    /** The mean luma of cells near the blob but outside it. */
    private fun ringMean(
        grid: IntArray,
        width: Int,
        height: Int,
        blob: IntArray,
    ): Double {
        val reach = maxOf(MIN_RING, minOf(width, height) / RING_DIVISOR)
        val inBlob = BooleanArray(grid.size).also { marks -> blob.forEach { marks[it] = true } }
        val ring = BooleanArray(grid.size)
        for (cell in blob) {
            val (cx, cy) = cell % width to cell / width
            for (y in maxOf(0, cy - reach)..minOf(height - 1, cy + reach)) {
                for (x in maxOf(0, cx - reach)..minOf(width - 1, cx + reach)) {
                    val i = y * width + x
                    if (!inBlob[i]) ring[i] = true
                }
            }
        }
        val cells = ring.indices.filter { ring[it] }
        return if (cells.isEmpty()) Double.MAX_VALUE else cells.sumOf { grid[it].toDouble() } / cells.size
    }

    /** The cells of the largest four-connected group of saturated cells. */
    private fun largestBlob(
        grid: IntArray,
        width: Int,
        height: Int,
    ): IntArray {
        val seen = BooleanArray(grid.size)
        var best = IntArray(0)
        val stack = ArrayDeque<Int>()
        for (start in grid.indices) {
            if (seen[start] || grid[start] < SATURATED) continue
            val cells = mutableListOf<Int>()
            seen[start] = true
            stack.addLast(start)
            while (stack.isNotEmpty()) {
                val cell = stack.removeLast()
                cells += cell
                neighbours(cell, width, height).forEach { next ->
                    if (!seen[next] && grid[next] >= SATURATED) {
                        seen[next] = true
                        stack.addLast(next)
                    }
                }
            }
            if (cells.size > best.size) best = cells.toIntArray()
        }
        return best
    }

    private fun neighbours(
        cell: Int,
        width: Int,
        height: Int,
    ): List<Int> {
        val (x, y) = cell % width to cell / width
        return buildList {
            if (x > 0) add(cell - 1)
            if (x < width - 1) add(cell + 1)
            if (y > 0) add(cell - width)
            if (y < height - 1) add(cell + width)
        }
    }
}
