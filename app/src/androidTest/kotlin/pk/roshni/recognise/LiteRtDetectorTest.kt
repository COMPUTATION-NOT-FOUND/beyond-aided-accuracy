package pk.roshni.recognise

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.modes.ExploreHandler
import pk.roshni.modes.ExploreTarget
import java.nio.ByteBuffer

/**
 * Backlog P4-13. Registry T-039. Runs on a device or emulator, `./gradlew connectedDebugAndroidTest`.
 *
 * Loads the detector that ships in the app's own assets and runs it on the scikit-image
 * coffee photo, CC0, which shows a cup of coffee on a table. Proves the digest check,
 * the byte input, the static output shapes and the output sorting on a real runtime.
 */
@RunWith(AndroidJUnit4::class)
class LiteRtDetectorTest {
    private val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
    private val testAssets = InstrumentationRegistry.getInstrumentation().context.assets

    private fun coffee(): RgbaFrame {
        val bitmap =
            testAssets
                .open(
                    "coffee.jpg",
                ).use { BitmapFactory.decodeStream(it) }
                .copy(Bitmap.Config.ARGB_8888, false)
        val buffer = ByteBuffer.allocate(bitmap.byteCount)
        bitmap.copyPixelsToBuffer(buffer)
        return RgbaFrame(bitmap.width, bitmap.height, buffer.array())
    }

    @Test
    fun findsTheCup() {
        val detector = checkNotNull(LiteRtDetector.load(appAssets, "objects")) { "detector did not load" }
        try {
            val boxes = detector.detect(coffee())
            // EfficientDet always gives 25 rows. YOLO gives what survives NMS, D-070.
            assertTrue("no boxes", boxes.isNotEmpty())
            val cup =
                checkNotNull(boxes.firstOrNull { detector.metadata.label(it) == "cup" }) {
                    "no cup in ${boxes.take(5).map { detector.metadata.label(it) to it.score }}"
                }
            assertTrue("cup score ${cup.score}", cup.score >= detector.metadata.minScore)
            assertTrue(cup.left in 0f..1f && cup.right in 0f..1f && cup.left < cup.right)
        } finally {
            detector.close()
        }
    }

    @Test
    fun exploreSaysTheCup() =
        runBlocking {
            val detector = LiteRtDetector.load(appAssets, "objects")!!
            try {
                val handler = ExploreHandler(detector, products = null)
                handler.target = ExploreTarget.ALL
                val answer = handler.answer(coffee())
                assertEquals(Phrase.EXPLORE_ITEMS, answer.phrase)
                assertTrue(answer.args.getValue("items"), answer.args.getValue("items").contains("کپ"))
            } finally {
                detector.close()
            }
        }
}
