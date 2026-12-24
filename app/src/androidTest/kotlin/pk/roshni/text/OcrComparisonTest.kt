package pk.roshni.text

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import pk.roshni.core.image.RgbaFrame
import java.io.File

/**
 * ML Kit against PP-OCRv6 on the same COCO-Text photos, through the app's own text
 * sources, plan of 2026-10-26. Skipped unless the photos are pushed:
 *
 *     adb push <photos> /data/local/tmp/ocr_set/
 *
 * with list.txt naming one photo per line. Writes files/ocr_compare.json in the app,
 * pulled with `adb shell run-as pk.roshni cat files/ocr_compare.json`, and scored by
 * `roshni-train ocr score`. Timings here are the device's own.
 *
 * D-069. `-e xnnpack true` and `-e threads 2` override ocr.json, so providers and thread
 * counts can be timed on the same photos. `-e mlkit false` skips ML Kit.
 */
@RunWith(AndroidJUnit4::class)
class OcrComparisonTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun bothEnginesReadTheSamePhotos(): Unit =
        runBlocking {
            val dir = File(SET_DIR)
            val list = File(dir, "list.txt")
            assumeTrue("photos not pushed to $SET_DIR", list.canRead())
            val args = InstrumentationRegistry.getArguments()
            val paddle =
                PaddleTextSource.load(
                    context.assets,
                    xnnpack = args.getString("xnnpack")?.toBoolean(),
                    threads = args.getString("threads")?.toInt(),
                )
            val mlKit = if (args.getString("mlkit") == "false") null else MlKitTextSource()
            val out = JSONArray()
            val engines = listOfNotNull(paddle?.let { "ppocrv6" to it }, mlKit?.let { "mlkit" to it })
            // One warm up each, so the first photo does not carry the one time setup.
            val first = frame(File(dir, list.readLines().first { it.isNotBlank() }))
            if (first != null) engines.forEach { (_, source) -> source.read(first) }
            for (name in list.readLines().filter { it.isNotBlank() }) {
                val frame = frame(File(dir, name)) ?: continue
                val row = JSONObject().put("file", name)
                for ((engine, source) in engines) {
                    val started = System.nanoTime()
                    val blocks = source.read(frame).orEmpty()
                    row.put("${engine}_ms", (System.nanoTime() - started) / NANOS_PER_MS)
                    row.put(engine, JSONArray(blocks.map { it.text }))
                }
                out.put(row)
            }
            File(context.filesDir, "ocr_compare.json").writeText(out.toString())
            paddle?.close()
            mlKit?.close()
        }

    private fun frame(file: File): RgbaFrame? {
        val bitmap = BitmapFactory.decodeFile(file.path) ?: return null
        val argb = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(argb, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        val rgba = ByteArray(argb.size * 4)
        for ((i, p) in argb.withIndex()) {
            rgba[i * 4] = (p shr 16).toByte()
            rgba[i * 4 + 1] = (p shr 8).toByte()
            rgba[i * 4 + 2] = p.toByte()
            rgba[i * 4 + 3] = (p ushr 24).toByte()
        }
        return RgbaFrame(bitmap.width, bitmap.height, rgba)
    }

    private companion object {
        const val SET_DIR = "/data/local/tmp/ocr_set"
        const val NANOS_PER_MS = 1_000_000L
    }
}
