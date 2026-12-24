package pk.roshni.camera

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.nio.ByteBuffer

/** Backlog P2-07. Registry T-011. Row and pixel stride handling without a camera. */
class LumaPlaneTest {
    @Test
    fun packedPlaneCopiesStraightThrough() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 4, 5, 6))
        val frame = LumaPlane.pack(buffer, width = 3, height = 2, rowStride = 3, pixelStride = 1)
        assertEquals(listOf(1, 2, 3, 4, 5, 6), frame.pixels.map { it.toInt() })
    }

    @Test
    fun rowPaddingIsDropped() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 99, 4, 5, 6, 99))
        val frame = LumaPlane.pack(buffer, width = 3, height = 2, rowStride = 4, pixelStride = 1)
        assertEquals(listOf(1, 2, 3, 4, 5, 6), frame.pixels.map { it.toInt() })
    }

    @Test
    fun interleavedSamplesAreSkipped() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 0, 2, 0, 3, 0, 4, 0))
        val frame = LumaPlane.pack(buffer, width = 2, height = 2, rowStride = 4, pixelStride = 2)
        assertEquals(listOf(1, 2, 3, 4), frame.pixels.map { it.toInt() })
    }

    @Test
    fun lastRowMayBeShort() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 2, 99, 3, 4))
        val frame = LumaPlane.pack(buffer, width = 2, height = 2, rowStride = 3, pixelStride = 1)
        assertEquals(listOf(1, 2, 3, 4), frame.pixels.map { it.toInt() })
    }

    @Test
    fun unsignedValuesSurvive() {
        val buffer = ByteBuffer.wrap(byteArrayOf(0xFF.toByte(), 0x80.toByte()))
        val frame = LumaPlane.pack(buffer, width = 2, height = 1, rowStride = 2, pixelStride = 1)
        assertEquals(255, frame.at(0, 0))
        assertEquals(128, frame.at(1, 0))
    }

    @Test
    fun sourceBufferPositionIsNotDisturbed() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 4))
        buffer.position(2)
        LumaPlane.pack(buffer, width = 2, height = 2, rowStride = 2, pixelStride = 1)
        assertEquals(2, buffer.position())
    }

    @Test
    fun rgbaRowsArePackedAndPaddingDropped() {
        val buffer = ByteBuffer.wrap(byteArrayOf(1, 2, 3, 4, 9, 9, 5, 6, 7, 8, 9, 9))
        val frame = LumaPlane.packRgba(buffer, width = 1, height = 2, rowStride = 6, rotationDegrees = 90)
        assertEquals(listOf(1, 2, 3, 4, 5, 6, 7, 8), frame.pixels.map { it.toInt() })
        assertEquals(90, frame.rotationDegrees)
    }

    @Test
    fun zeroStridesAreRejectedWithAClearMessage() {
        val error =
            assertThrows(IllegalArgumentException::class.java) {
                LumaPlane.pack(ByteBuffer.allocate(8), width = 4, height = 2, rowStride = 0, pixelStride = 0)
            }
        assertEquals(true, error.message!!.contains("JPEG"))
    }

    @Test
    fun rowStrideSmallerThanRowIsRejected() {
        assertThrows(IllegalArgumentException::class.java) {
            LumaPlane.pack(ByteBuffer.allocate(8), width = 4, height = 2, rowStride = 3, pixelStride = 1)
        }
    }
}
