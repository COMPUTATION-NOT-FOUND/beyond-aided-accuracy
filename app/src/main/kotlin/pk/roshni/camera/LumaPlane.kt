package pk.roshni.camera

import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.quality.LumaFrame
import java.nio.ByteBuffer

/**
 * Copies camera planes into packed frames.
 *
 * Camera planes may have padding at the end of each row, the row stride, and may
 * interleave samples, the pixel stride. This handles both, so the pure code only
 * ever sees a tightly packed array. Pure and testable without a camera.
 */
object LumaPlane {
    /** An RGBA_8888 plane, four bytes per pixel, into an [RgbaFrame]. */
    fun packRgba(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        rotationDegrees: Int = 0,
    ): RgbaFrame {
        val rowBytes = width * RgbaFrame.CHANNELS
        require(rowStride >= rowBytes) { "row stride too small for width" }
        val out = ByteArray(rowBytes * height)
        val source = buffer.duplicate()
        source.rewind()
        for (y in 0 until height) {
            source.position(y * rowStride)
            source.get(out, y * rowBytes, minOf(rowBytes, source.remaining()))
        }
        return RgbaFrame(width, height, out, rotationDegrees)
    }

    fun pack(
        buffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        rotationDegrees: Int = 0,
    ): LumaFrame {
        require(pixelStride >= 1) { "pixel stride must be at least 1, got $pixelStride, is this a JPEG plane" }
        require(rowStride >= width * pixelStride) { "row stride too small for width" }
        val out = ByteArray(width * height)
        val source = buffer.duplicate()
        source.rewind()
        if (pixelStride == 1 && rowStride == width) {
            source.get(out, 0, out.size)
            return LumaFrame(width, height, out, rotationDegrees)
        }
        val row = ByteArray(rowStride)
        for (y in 0 until height) {
            source.position(y * rowStride)
            val length = minOf(rowStride, source.remaining())
            source.get(row, 0, length)
            for (x in 0 until width) {
                out[y * width + x] = row[x * pixelStride]
            }
        }
        return LumaFrame(width, height, out, rotationDegrees)
    }
}
