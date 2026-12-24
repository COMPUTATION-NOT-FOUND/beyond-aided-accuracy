package pk.roshni.core.image

import pk.roshni.core.detect.Detection

/**
 * Turns a frame into the float tensor the recognisers were trained on.
 *
 * Must match training/src/roshni_train/data.py exactly. Upright image, resized to
 * [size] by [size] by averaging the source pixels that fall in each output cell,
 * which is PIL's BOX filter, then scaled to 0 to 1, normalised with the ImageNet
 * mean and standard deviation, and laid out as one image, three channels, rows,
 * columns. Any drift here silently costs accuracy, so the numbers are shared
 * constants and ModelInputTest checks them against hand computed values.
 */
object ModelInput {
    const val SIZE = 224
    val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    fun fromFrame(
        frame: RgbaFrame,
        size: Int = SIZE,
    ): FloatArray {
        val out = FloatArray(CHANNELS * size * size)
        val plane = size * size
        boxAverage(frame, size) { x, y, rgb ->
            for (c in 0 until CHANNELS) {
                val value = rgb[c] / MAX_BYTE
                out[c * plane + y * size + x] = (value - MEAN[c]) / STD[c]
            }
        }
        return out
    }

    /**
     * The detector's input. Same box filter resize, but raw bytes 0 to 255 laid
     * out as rows, columns, three channels, which is what EfficientDet Lite0 expects.
     */
    fun bytesFromFrame(
        frame: RgbaFrame,
        size: Int,
    ): ByteArray {
        val out = ByteArray(size * size * CHANNELS)
        boxAverage(frame, size) { x, y, rgb ->
            for (c in 0 until CHANNELS) out[(y * size + x) * CHANNELS + c] = (rgb[c] + HALF).toInt().toByte()
        }
        return out
    }

    /**
     * A YOLO detector's input, exported by Ultralytics. Same box filter resize, scaled
     * to 0 to 1 with no mean or deviation, laid out as rows, columns, three channels.
     */
    fun unitFromFrame(
        frame: RgbaFrame,
        size: Int,
        pad: Boolean = false,
    ): FloatArray {
        val out = FloatArray(size * size * CHANNELS)
        boxAverage(frame, size, pad) { x, y, rgb ->
            for (c in 0 until CHANNELS) out[(y * size + x) * CHANNELS + c] = rgb[c] / MAX_BYTE
        }
        return out
    }

    /**
     * A box found on the padded square, moved back to fractions of the upright frame.
     * Must match training/src/roshni_train/home.py square() exactly.
     */
    fun unpad(
        box: Detection,
        frame: RgbaFrame,
    ): Detection {
        val w = frame.uprightWidth.toFloat()
        val h = frame.uprightHeight.toFloat()
        val side = maxOf(w, h)
        val dx = (side - w) / 2f / w
        val dy = (side - h) / 2f / h
        return box.copy(
            left = (box.left * side / w - dx).coerceIn(0f, 1f),
            right = (box.right * side / w - dx).coerceIn(0f, 1f),
            top = (box.top * side / h - dy).coerceIn(0f, 1f),
            bottom = (box.bottom * side / h - dy).coerceIn(0f, 1f),
        )
    }

    /**
     * Averages the upright source pixels in each output cell and hands each cell's red, green,
     * blue to [sink]. With [pad] the source is the frame centred on a grey square (), the
     * same as Ultralytics training, so nothing is stretched.
     */
    private inline fun boxAverage(
        frame: RgbaFrame,
        size: Int,
        pad: Boolean = false,
        sink: (x: Int, y: Int, rgb: FloatArray) -> Unit,
    ) {
        val frameW = frame.uprightWidth
        val frameH = frame.uprightHeight
        val side = maxOf(frameW, frameH)
        val srcW = if (pad) side else frameW
        val srcH = if (pad) side else frameH
        val offX = if (pad) (side - frameW) / 2 else 0
        val offY = if (pad) (side - frameH) / 2 else 0
        val sums = IntArray(CHANNELS)
        val mean = FloatArray(CHANNELS)
        for (y in 0 until size) {
            val y0 = y * srcH / size
            val y1 = maxOf(y0 + 1, (y + 1) * srcH / size)
            for (x in 0 until size) {
                val x0 = x * srcW / size
                val x1 = maxOf(x0 + 1, (x + 1) * srcW / size)
                sums.fill(0)
                for (sy in y0 until y1) {
                    for (sx in x0 until x1) addPixel(frame, sx - offX, sy - offY, sums)
                }
                val count = ((y1 - y0) * (x1 - x0)).toFloat()
                for (c in 0 until CHANNELS) mean[c] = sums[c] / count
                sink(x, y, mean)
            }
        }
    }

    /** Adds one upright pixel's red, green, blue to [sums], or grey when it lies off the frame. */
    private fun addPixel(
        frame: RgbaFrame,
        fx: Int,
        fy: Int,
        sums: IntArray,
    ) {
        if (fx !in 0 until frame.uprightWidth || fy !in 0 until frame.uprightHeight) {
            for (c in 0 until CHANNELS) sums[c] += PAD_GREY
            return
        }
        val i = frame.uprightIndex(fx, fy)
        for (c in 0 until CHANNELS) sums[c] += frame.pixels[i + c].toInt() and BYTE_MASK
    }

    private const val CHANNELS = 3
    private const val MAX_BYTE = 255f
    private const val HALF = 0.5f
    private const val BYTE_MASK = 0xFF

    /** Ultralytics' letterbox grey, home.py PAD_GREY. */
    private const val PAD_GREY = 114
}
