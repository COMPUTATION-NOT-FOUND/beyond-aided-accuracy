package pk.roshni.core.image

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import pk.roshni.core.detect.Detection

/**
 * Backlog P3-06. Registry T-020.
 *
 * Colour frame, luma derivation, rotation by index arithmetic, and the model input
 * against hand computed values so the phone matches training.
 */
class ImageTest {
    private fun frame(
        w: Int,
        h: Int,
        rotation: Int = 0,
        fill: (x: Int, y: Int) -> IntArray,
    ): RgbaFrame {
        val pixels = ByteArray(w * h * 4)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val rgb = fill(x, y)
                val i = (y * w + x) * 4
                pixels[i] = rgb[0].toByte()
                pixels[i + 1] = rgb[1].toByte()
                pixels[i + 2] = rgb[2].toByte()
                pixels[i + 3] = 255.toByte()
            }
        }
        return RgbaFrame(w, h, pixels, rotation)
    }

    @Test
    fun channelsReadBackUnsigned() {
        val f = frame(1, 1) { _, _ -> intArrayOf(255, 128, 0) }
        assertEquals(255, f.red(0, 0))
        assertEquals(128, f.green(0, 0))
        assertEquals(0, f.blue(0, 0))
    }

    @Test
    fun lumaUsesRec601Weights() {
        val white = frame(1, 1) { _, _ -> intArrayOf(255, 255, 255) }.luma()
        assertEquals(255, white.at(0, 0))
        val pureRed = frame(1, 1) { _, _ -> intArrayOf(255, 0, 0) }.luma()
        assertEquals(76, pureRed.at(0, 0))
        val pureGreen = frame(1, 1) { _, _ -> intArrayOf(0, 255, 0) }.luma()
        assertEquals(149, pureGreen.at(0, 0))
    }

    @Test
    fun lumaCarriesRotation() {
        assertEquals(90, frame(2, 2, rotation = 90) { _, _ -> intArrayOf(0, 0, 0) }.luma().rotationDegrees)
    }

    @Test
    fun rotationNinetyTurnsClockwise() {
        // 3 wide, 2 tall, red at the top left corner, blue at the top right.
        val f =
            frame(3, 2, rotation = 90) { x, y ->
                when {
                    x == 0 && y == 0 -> intArrayOf(255, 0, 0)
                    x == 2 && y == 0 -> intArrayOf(0, 0, 255)
                    else -> intArrayOf(0, 0, 0)
                }
            }
        assertEquals(2, f.uprightWidth)
        assertEquals(3, f.uprightHeight)
        // After a clockwise quarter turn the old top left is at the top right, the old top right at the bottom right.
        assertEquals(listOf(255, 0, 0), f.uprightRgb(1, 0).toList())
        assertEquals(listOf(0, 0, 255), f.uprightRgb(1, 2).toList())
    }

    @Test
    fun rotationOneEightyFlipsBoth() {
        val f = frame(2, 1, rotation = 180) { x, _ -> if (x == 0) intArrayOf(255, 0, 0) else intArrayOf(0, 0, 255) }
        assertEquals(listOf(0, 0, 255), f.uprightRgb(0, 0).toList())
        assertEquals(listOf(255, 0, 0), f.uprightRgb(1, 0).toList())
    }

    @Test
    fun modelInputLayoutAndNormalisation() {
        val f = frame(4, 4) { _, _ -> intArrayOf(255, 0, 128) }
        val input = ModelInput.fromFrame(f, size = 2)
        assertEquals(3 * 2 * 2, input.size)
        val red = (1f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        val green = (0f - ModelInput.MEAN[1]) / ModelInput.STD[1]
        val blue = (128f / 255f - ModelInput.MEAN[2]) / ModelInput.STD[2]
        for (i in 0 until 4) assertEquals(red, input[i], 1e-5f)
        for (i in 4 until 8) assertEquals(green, input[i], 1e-5f)
        for (i in 8 until 12) assertEquals(blue, input[i], 1e-5f)
    }

    @Test
    fun modelInputAveragesEachCell() {
        // Left half black, right half white, shrunk to 2 by 1 cells of 2 by 2 pixels each.
        val f = frame(4, 2) { x, _ -> if (x < 2) intArrayOf(0, 0, 0) else intArrayOf(255, 255, 255) }
        val input = ModelInput.fromFrame(f, size = 2)
        val black = (0f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        val white = (1f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        assertEquals(black, input[0], 1e-5f)
        assertEquals(white, input[1], 1e-5f)
        // A cell straddling the edge averages to grey.
        val g = ModelInput.fromFrame(f, size = 1)
        val grey = (0.5f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        assertEquals(grey, g[0], 1e-5f)
    }

    @Test
    fun modelInputUsesUprightOrientation() {
        // 2 wide, 4 tall, top half red, rotated 90 so upright it is 4 wide, 2 tall with red on the right.
        val f = frame(2, 4, rotation = 90) { _, y -> if (y < 2) intArrayOf(255, 0, 0) else intArrayOf(0, 0, 0) }
        val input = ModelInput.fromFrame(f, size = 2)
        val redValue = (1f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        val blackValue = (0f - ModelInput.MEAN[0]) / ModelInput.STD[0]
        assertEquals(blackValue, input[0], 1e-5f)
        assertEquals(redValue, input[1], 1e-5f)
    }

    @Test
    fun detectorBytesAreRowsColumnsChannels() {
        val f = frame(2, 2) { x, y -> intArrayOf(x * 100, y * 100, 7) }
        val bytes = ModelInput.bytesFromFrame(f, 2).map { it.toInt() and 0xFF }
        assertEquals(listOf(0, 0, 7, 100, 0, 7, 0, 100, 7, 100, 100, 7), bytes)
    }

    @Test
    fun yoloInputIsZeroToOneInRowsColumnsChannels() {
        val f = frame(2, 1) { x, _ -> intArrayOf(x * 255, 51, 0) }
        assertEquals(listOf(0f, 0.2f, 0f, 1f, 0.2f, 0f), ModelInput.unitFromFrame(f, 2).toList().take(6))
    }

    @Test
    fun paddedYoloInputCentresTheFrameOnGrey() {
        // 2 wide, 1 tall: the square is 2 by 2, the frame sits on row 0 with grey below
        val f = frame(2, 1) { x, _ -> intArrayOf(x * 255, 51, 0) }
        val grey = 114f / 255f
        val expected = listOf(0f, 0.2f, 0f, 1f, 0.2f, 0f, grey, grey, grey, grey, grey, grey)
        assertEquals(expected, ModelInput.unitFromFrame(f, 2, pad = true).toList())
    }

    @Test
    fun paddedYoloInputSplitsGreyOnBothSides() {
        // 1 wide, 3 tall: one grey column each side
        val f = frame(1, 3) { _, _ -> intArrayOf(255, 255, 255) }
        val row = ModelInput.unitFromFrame(f, 3, pad = true).toList().take(9)
        val grey = 114f / 255f
        assertEquals(listOf(grey, grey, grey, 1f, 1f, 1f, grey, grey, grey), row)
    }

    @Test
    fun unpadMovesBoxesBackToTheFrame() {
        // 400 by 300: the square is 400, the frame sits from 50 to 350 down it
        val f = frame(400, 300) { _, _ -> intArrayOf(0, 0, 0) }
        val onSquare = Detection(3, 0.9f, top = 0.125f, left = 0.25f, bottom = 0.875f, right = 0.75f)
        val back = ModelInput.unpad(onSquare, f)
        assertEquals(0f, back.top, 1e-6f)
        assertEquals(1f, back.bottom, 1e-6f)
        assertEquals(0.25f, back.left, 1e-6f)
        assertEquals(0.75f, back.right, 1e-6f)
        assertEquals(3, back.classIndex)
    }

    @Test
    fun detectorBytesAverageEachCell() {
        val f = frame(2, 1) { x, _ -> intArrayOf(if (x == 0) 10 else 21, 0, 0) }
        assertEquals(16, ModelInput.bytesFromFrame(f, 1)[0].toInt() and 0xFF)
    }

    @Test
    fun cropTakesTheUprightBox() {
        val f = frame(4, 2) { x, y -> intArrayOf(x * 10, y * 10, 0) }
        val crop = f.uprightCrop(0.5f, 0f, 1f, 0.5f)
        assertEquals(2, crop.width)
        assertEquals(1, crop.height)
        assertEquals(listOf(20, 0, 0), crop.uprightRgb(0, 0).toList())
        assertEquals(listOf(30, 0, 0), crop.uprightRgb(1, 0).toList())
    }

    @Test
    fun cropFollowsRotationAndNeverCollapses() {
        val f =
            frame(3, 2, rotation = 90) { x, y ->
                if (x == 0 &&
                    y == 0
                ) {
                    intArrayOf(255, 0, 0)
                } else {
                    intArrayOf(0, 0, 0)
                }
            }
        val corner = f.uprightCrop(0.5f, 0f, 1f, 0.34f)
        assertEquals(listOf(255, 0, 0), corner.uprightRgb(0, 0).toList())
        val sliver = f.uprightCrop(0.9f, 0.9f, 0.9f, 0.9f)
        assertEquals(1, sliver.width)
        assertEquals(1, sliver.height)
    }

    /** The resize as it was before it read bytes directly, one uprightRgb call per source pixel. */
    private fun referenceBytes(
        f: RgbaFrame,
        size: Int,
    ): List<Byte> {
        val expected = ByteArray(size * size * 3)
        for (cell in 0 until size * size) {
            val x = cell % size
            val y = cell / size
            val y0 = y * f.uprightHeight / size
            val y1 = maxOf(y0 + 1, (y + 1) * f.uprightHeight / size)
            val x0 = x * f.uprightWidth / size
            val x1 = maxOf(x0 + 1, (x + 1) * f.uprightWidth / size)
            val sums = IntArray(3)
            for (sy in y0 until y1) {
                for (sx in x0 until x1) f.uprightRgb(sx, sy).forEachIndexed { c, v -> sums[c] += v }
            }
            val count = ((y1 - y0) * (x1 - x0)).toFloat()
            for (c in 0 until 3) expected[cell * 3 + c] = (sums[c] / count + 0.5f).toInt().toByte()
        }
        return expected.toList()
    }

    @Test
    fun resizeMatchesPerPixelReferenceAtEveryRotation() {
        // Odd sizes so cells cover uneven pixel counts, values that differ everywhere.
        for (rotation in listOf(0, 90, 180, 270)) {
            val f = frame(37, 23, rotation) { x, y -> intArrayOf((x * 7 + y) % 256, (x * y) % 256, (y * 11) % 256) }
            for (size in listOf(1, 5, 16)) {
                val actual = ModelInput.bytesFromFrame(f, size).toList()
                assertEquals("rotation $rotation size $size", referenceBytes(f, size), actual)
            }
        }
    }

    @Test
    fun frameRejectsBadSizesAndRotations() {
        assertThrows(IllegalArgumentException::class.java) { RgbaFrame(2, 2, ByteArray(15)) }
        assertThrows(IllegalArgumentException::class.java) { RgbaFrame(2, 2, ByteArray(16), 45) }
    }
}
