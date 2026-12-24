package pk.roshni.text

import android.graphics.Bitmap
import android.util.Log
import androidx.core.graphics.createBitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.TextRecognizer
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.suspendCancellableCoroutine
import pk.roshni.core.image.RgbaFrame
import java.nio.ByteBuffer
import kotlin.coroutines.resume

/**
 * ML Kit's bundled Latin recogniser. Runs on the device. and threat T15.
 *
 * The frame is copied into an in memory bitmap, which is the input type ML Kit
 * accepts for RGBA. Nothing is written anywhere. Logs carry counts and timings only.
 */
class MlKitTextSource : TextSource {
    private val recogniser: TextRecognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    override suspend fun read(frame: RgbaFrame): List<TextBlock>? {
        val image = InputImage.fromBitmap(toBitmap(frame), frame.rotationDegrees)
        val started = System.nanoTime()
        return suspendCancellableCoroutine { cont ->
            recogniser
                .process(image)
                .addOnSuccessListener { text ->
                    val blocks =
                        text.textBlocks.map { block ->
                            val box = block.boundingBox
                            val words = block.lines.flatMap { it.elements }
                            val confidence =
                                if (words.isEmpty()) {
                                    0f
                                } else {
                                    words
                                        .map { it.confidence }
                                        .average()
                                        .toFloat()
                                }
                            val place =
                                box?.let {
                                    TextBox(
                                        it.left.toFloat(),
                                        it.top.toFloat(),
                                        it.right.toFloat(),
                                        it.bottom.toFloat(),
                                    )
                                }
                            TextBlock(block.text, if (box == null) 0 else box.width() * box.height(), confidence, place)
                        }
                    Log.i(TAG, "${blocks.size} blocks in ${(System.nanoTime() - started) / NANOS_PER_MS} ms")
                    cont.resume(blocks)
                }.addOnFailureListener { error ->
                    Log.w(TAG, "recognition failed, ${error.javaClass.simpleName}")
                    cont.resume(null)
                }
        }
    }

    fun close() = recogniser.close()

    private fun toBitmap(frame: RgbaFrame): Bitmap {
        val bitmap = createBitmap(frame.width, frame.height)
        bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(frame.pixels))
        return bitmap
    }

    private companion object {
        const val TAG = "MlKitTextSource"
        const val NANOS_PER_MS = 1_000_000L
    }
}
