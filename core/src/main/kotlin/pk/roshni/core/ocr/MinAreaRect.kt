package pk.roshni.core.ocr

import kotlin.math.hypot

/**
 * The smallest rotated rectangle around a region of pixel centres, OpenCV's minAreaRect.
 * The hull is built from the leftmost and rightmost pixel of each row, which has the same
 * hull as the whole region, then every hull edge is tried as one side, rotating calipers.
 */
class MinAreaRect(
    val centreX: Float,
    val centreY: Float,
    /** Unit vector along the first side. */
    val ux: Float,
    val uy: Float,
    val width: Float,
    val height: Float,
) {
    fun grow(distance: Float) = MinAreaRect(centreX, centreY, ux, uy, width + 2 * distance, height + 2 * distance)

    /** Corners clockwise from the top left, as x, y pairs. */
    fun corners(): FloatArray {
        val vx = -uy
        val vy = ux
        val hw = width / 2
        val hh = height / 2
        val pts =
            listOf(
                centreX - ux * hw - vx * hh to centreY - uy * hw - vy * hh,
                centreX + ux * hw - vx * hh to centreY + uy * hw - vy * hh,
                centreX + ux * hw + vx * hh to centreY + uy * hw + vy * hh,
                centreX - ux * hw + vx * hh to centreY - uy * hw + vy * hh,
            )
        // Top left has the smallest x + y, bottom right the largest, top right the smallest y - x.
        val tl = pts.minBy { it.first + it.second }
        val br = pts.maxBy { it.first + it.second }
        val tr = pts.minBy { it.second - it.first }
        val bl = pts.maxBy { it.second - it.first }
        return floatArrayOf(tl.first, tl.second, tr.first, tr.second, br.first, br.second, bl.first, bl.second)
    }

    companion object {
        /** The rectangle around the first [count] pixel indices in [pixels], or null for a line or a dot. */
        fun of(
            pixels: IntArray,
            count: Int,
            width: Int,
        ): MinAreaRect? {
            val rowMin = HashMap<Int, Int>()
            val rowMax = HashMap<Int, Int>()
            for (i in 0 until count) {
                val x = pixels[i] % width
                val y = pixels[i] / width
                rowMin[y] = minOf(rowMin[y] ?: x, x)
                rowMax[y] = maxOf(rowMax[y] ?: x, x)
            }
            val points = rowMin.flatMap { (y, x) -> listOf(x to y, rowMax.getValue(y) to y) }.distinct()
            val hull = hull(points)
            if (hull.size < MIN_HULL) return null
            var best: MinAreaRect? = null
            var bestArea = Float.MAX_VALUE
            for (i in hull.indices) {
                val (ax, ay) = hull[i]
                val (bx, by) = hull[(i + 1) % hull.size]
                val len = hypot((bx - ax).toFloat(), (by - ay).toFloat())
                if (len == 0f) continue
                val ux = (bx - ax) / len
                val uy = (by - ay) / len
                var minU = Float.MAX_VALUE
                var maxU = -Float.MAX_VALUE
                var minV = Float.MAX_VALUE
                var maxV = -Float.MAX_VALUE
                for ((px, py) in hull) {
                    val u = px * ux + py * uy
                    val v = -px * uy + py * ux
                    minU = minOf(minU, u)
                    maxU = maxOf(maxU, u)
                    minV = minOf(minV, v)
                    maxV = maxOf(maxV, v)
                }
                val area = (maxU - minU) * (maxV - minV)
                if (area < bestArea) {
                    bestArea = area
                    val cu = (minU + maxU) / 2
                    val cv = (minV + maxV) / 2
                    best = MinAreaRect(cu * ux - cv * uy, cu * uy + cv * ux, ux, uy, maxU - minU, maxV - minV)
                }
            }
            return best
        }

        /** Andrew's monotone chain, counter clockwise, no collinear points. */
        private fun hull(points: List<Pair<Int, Int>>): List<Pair<Int, Int>> {
            val sorted = points.sortedWith(compareBy({ it.first }, { it.second }))
            if (sorted.size < MIN_HULL) return sorted

            fun cross(
                o: Pair<Int, Int>,
                a: Pair<Int, Int>,
                b: Pair<Int, Int>,
            ): Long =
                (a.first - o.first).toLong() * (b.second - o.second) -
                    (a.second - o.second).toLong() * (b.first - o.first)
            val lower = mutableListOf<Pair<Int, Int>>()
            for (p in sorted) {
                while (lower.size >= 2 &&
                    cross(lower[lower.size - 2], lower.last(), p) <= 0
                ) {
                    lower.removeAt(lower.lastIndex)
                }
                lower += p
            }
            val upper = mutableListOf<Pair<Int, Int>>()
            for (p in sorted.asReversed()) {
                while (upper.size >= 2 &&
                    cross(upper[upper.size - 2], upper.last(), p) <= 0
                ) {
                    upper.removeAt(upper.lastIndex)
                }
                upper += p
            }
            return lower.dropLast(1) + upper.dropLast(1)
        }

        private const val MIN_HULL = 3
    }
}
