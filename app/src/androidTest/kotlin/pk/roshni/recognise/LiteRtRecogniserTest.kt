package pk.roshni.recognise

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import pk.roshni.core.image.RgbaFrame

/**
 * Backlog P3-06. Registry T-022. Runs on a device or emulator, `./gradlew connectedDebugAndroidTest`.
 *
 * The model under androidTest/assets was trained on the GPU on synthetic images, red
 * for pkr_500 and blue for pkr_5000, and exported under WSL on 2026-09-20. It is a
 * test fixture, not a currency model, and never ships in the app.
 */
@RunWith(AndroidJUnit4::class)
class LiteRtRecogniserTest {
    private val assets = InstrumentationRegistry.getInstrumentation().context.assets

    private fun solid(
        r: Int,
        g: Int,
        b: Int,
        size: Int = 64,
    ): RgbaFrame {
        val pixels = ByteArray(size * size * 4)
        for (i in 0 until size * size) {
            pixels[i * 4] = r.toByte()
            pixels[i * 4 + 1] = g.toByte()
            pixels[i * 4 + 2] = b.toByte()
            pixels[i * 4 + 3] = 255.toByte()
        }
        return RgbaFrame(size, size, pixels)
    }

    @Test
    fun loadsMetadataAndChecksTheDigest() {
        val recogniser = LiteRtRecogniser.load(assets, "synthetic")
        assertNotNull(recogniser)
        assertEquals(listOf("pkr_500", "pkr_5000"), recogniser!!.metadata.classes)
        assertTrue(recogniser.metadata.threshold > 0.5)
        recogniser.close()
    }

    @Test
    fun readsUrduNamesAndTheHighThreshold() {
        val metadata = LiteRtRecogniser.readMetadata(assets, "named")
        assertNotNull(metadata)
        assertEquals(ItemName("کپ", "cup"), metadata!!.names["cup"])
        assertNull(metadata.names["person"])
        assertEquals(0.9, metadata.highThreshold!!, 1e-9)
        assertNull(LiteRtRecogniser.readMetadata(assets, "synthetic")!!.highThreshold)
    }

    @Test
    fun redIsFirstClassAndBlueIsSecond() {
        val recogniser = LiteRtRecogniser.load(assets, "synthetic")!!
        val red = recogniser.recognise(solid(200, 60, 60))
        val blue = recogniser.recognise(solid(60, 60, 200))
        assertEquals(0, red.topIndex)
        assertEquals(1, blue.topIndex)
        assertEquals(1f, red.scores.sum(), 1e-3f)
        recogniser.close()
    }

    @Test
    fun rotatedFrameGivesTheSameAnswer() {
        val recogniser = LiteRtRecogniser.load(assets, "synthetic")!!
        val upright = recogniser.recognise(solid(200, 60, 60))
        val rotated = recogniser.recognise(RgbaFrame(64, 64, solid(200, 60, 60).pixels, 90))
        assertEquals(upright.topIndex, rotated.topIndex)
        recogniser.close()
    }

    @Test
    fun missingModelIsNull() {
        assertNull(LiteRtRecogniser.load(assets, "does_not_exist"))
    }

    @Test
    fun tamperedDigestRefusesToLoad() {
        assertNull(LiteRtRecogniser.load(assets, "tampered"))
    }
}
