package pk.roshni.core.image

import pk.roshni.core.quality.LumaFrame

/**
 * A colour frame as the camera delivered it, four bytes per pixel, red first, then
 * green, blue and alpha, in row order. [rotationDegrees] is how far clockwise it
 * must turn to be upright. This is the only colour image type the pure code sees.
 */
class RgbaFrame(
    val width: Int,
    val height: Int,
    val pixels: ByteArray,
    val rotationDegrees: Int = 0,
) {
    init {
        require(width > 0 && height > 0) { "frame must have size" }
        require(pixels.size == width * height * CHANNELS) { "pixels must be width times height times four" }
        require(rotationDegrees in setOf(0, QUARTER, HALF, THREE_QUARTERS)) { "rotation must be a right angle" }
    }

    fun red(
        x: Int,
        y: Int,
    ): Int = channel(x, y, 0)

    fun green(
        x: Int,
        y: Int,
    ): Int = channel(x, y, 1)

    fun blue(
        x: Int,
        y: Int,
    ): Int = channel(x, y, 2)

    private fun channel(
        x: Int,
        y: Int,
        c: Int,
    ): Int = pixels[(y * width + x) * CHANNELS + c].toInt() and BYTE_MASK

    /** Rec. 601 luma, the same weighting the camera's own Y plane uses. Rotation carried over. */
    fun luma(): LumaFrame {
        val out = ByteArray(width * height)
        var i = 0
        var o = 0
        while (o < out.size) {
            val r = pixels[i].toInt() and BYTE_MASK
            val g = pixels[i + 1].toInt() and BYTE_MASK
            val b = pixels[i + 2].toInt() and BYTE_MASK
            out[o] = ((LUMA_R * r + LUMA_G * g + LUMA_B * b) / LUMA_SCALE).toByte()
            i += CHANNELS
            o += 1
        }
        return LumaFrame(width, height, out, rotationDegrees)
    }

    /** Width after the rotation has been applied. */
    val uprightWidth: Int get() = if (rotationDegrees == QUARTER || rotationDegrees == THREE_QUARTERS) height else width

    val uprightHeight: Int get() =
        if (rotationDegrees == QUARTER ||
            rotationDegrees == THREE_QUARTERS
        ) {
            width
        } else {
            height
        }

    /**
     * Red, green and blue of the upright image at [x], [y], where the coordinates are
     * in upright space. Rotation is applied by index arithmetic, no copy is made.
     */
    fun uprightRgb(
        x: Int,
        y: Int,
    ): IntArray {
        val i = uprightIndex(x, y)
        return intArrayOf(
            pixels[i].toInt() and BYTE_MASK,
            pixels[i + 1].toInt() and BYTE_MASK,
            pixels[i + 2].toInt() and BYTE_MASK,
        )
    }

    /**
     * Index in [pixels] of the red byte of the upright pixel at [x], [y]. Allocates
     * nothing, so the resize can call it once per source pixel. The bugreport of
     * 2026-10-24 caught a Pair per pixel here costing over a second per answer.
     */
    fun uprightIndex(
        x: Int,
        y: Int,
    ): Int {
        val sx: Int
        val sy: Int
        when (rotationDegrees) {
            QUARTER -> {
                sx = y
                sy = height - 1 - x
            }
            HALF -> {
                sx = width - 1 - x
                sy = height - 1 - y
            }
            THREE_QUARTERS -> {
                sx = width - 1 - y
                sy = x
            }
            else -> {
                sx = x
                sy = y
            }
        }
        return (sy * width + sx) * CHANNELS
    }

    /**
     * The part of the upright image inside a box given as fractions of the upright
     * width and height, as a new upright frame. The box is clamped to the image and is
     * at least one pixel each way.
     */
    fun uprightCrop(
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
    ): RgbaFrame {
        val w = uprightWidth
        val h = uprightHeight
        val x0 = (left.coerceIn(0f, 1f) * w).toInt().coerceAtMost(w - 1)
        val y0 = (top.coerceIn(0f, 1f) * h).toInt().coerceAtMost(h - 1)
        val x1 = (right.coerceIn(0f, 1f) * w).toInt().coerceIn(x0 + 1, w)
        val y1 = (bottom.coerceIn(0f, 1f) * h).toInt().coerceIn(y0 + 1, h)
        val out = ByteArray((x1 - x0) * (y1 - y0) * CHANNELS)
        var o = 0
        for (y in y0 until y1) {
            for (x in x0 until x1) {
                val rgb = uprightRgb(x, y)
                out[o] = rgb[0].toByte()
                out[o + 1] = rgb[1].toByte()
                out[o + 2] = rgb[2].toByte()
                out[o + ALPHA] = OPAQUE
                o += CHANNELS
            }
        }
        return RgbaFrame(x1 - x0, y1 - y0, out)
    }

    companion object {
        const val CHANNELS = 4
        private const val OPAQUE = 0xFF.toByte()
        private const val ALPHA = 3
        private const val BYTE_MASK = 0xFF
        private const val QUARTER = 90
        private const val HALF = 180
        private const val THREE_QUARTERS = 270
        private const val LUMA_R = 299
        private const val LUMA_G = 587
        private const val LUMA_B = 114
        private const val LUMA_SCALE = 1000
    }
}
