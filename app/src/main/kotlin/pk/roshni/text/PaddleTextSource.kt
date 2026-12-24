package pk.roshni.text

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.res.AssetManager
import android.util.Log
import org.json.JSONObject
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.ocr.DetInput
import pk.roshni.core.ocr.OcrBox
import pk.roshni.core.ocr.OcrConfig
import pk.roshni.core.ocr.PaddleOcr
import java.nio.FloatBuffer
import java.security.MessageDigest

/**
 * PP-OCRv6 on the phone through ONNX Runtime, plan of 2026-10-26. Apache-2.0 models, MIT
 * runtime, nothing sent anywhere and no Google terms, unlike ML Kit.
 *
 * Tiny detection and small recognition read 50 percent of COCO-Text's words at 63 percent
 * precision with the 0.8 confidence cut, docs/reports/2026-10-26-ocr.md. Each line comes
 * back as one block in reading order with its recognition confidence. Lines under the cut
 * are dropped here, so Read never hears them. Same digest rule as the other models: a
 * model file that does not match ocr.json is never loaded. Logs carry counts and timings only.
 *
 * An optional handwriting recogniser, PP-OCRv5 en_mobile with the same ASCII head.
 * Lines the main recogniser reads with confidence under [Hand.below] are read again by it,
 * and the more confident read wins. Lines the main one reads well never reach it, so
 * printed text reads as before. Missing or mismatched hand files only switch this off.
 */
class PaddleTextSource private constructor(
    private val env: OrtEnvironment,
    private val det: OrtSession,
    private val rec: OrtSession,
    private val characters: Map<Int, Char>,
    private val classes: Int,
    private val config: OcrConfig,
    private val minConfidence: Float,
    private val hand: Hand? = null,
) : TextSource {
    /** The second recogniser and the confidence under which it reads a line again. */
    class Hand(
        val rec: OrtSession,
        val characters: Map<Int, Char>,
        val classes: Int,
        val below: Float,
    )

    override suspend fun read(frame: RgbaFrame): List<TextBlock>? =
        try {
            recognise(frame)
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.w(TAG, "recognition failed, ${error.javaClass.simpleName}")
            null
        }

    /**
     * Runs detection at the real input size and one full recognition batch, so the
     * first press does not pay ONNX Runtime's first run setup. A blank 224 px frame found no
     * boxes, so the recogniser never ran before the first press.
     */
    fun warmUp(
        width: Int = WARM_WIDTH,
        height: Int = WARM_HEIGHT,
    ) {
        val started = System.nanoTime()
        detect(RgbaFrame(width, height, ByteArray(width * height * RGBA)))
        val shape = longArrayOf(BATCH.toLong(), 3, PaddleOcr.REC_HEIGHT.toLong(), WARM_CROP_WIDTH.toLong())
        val dummy = FloatArray(BATCH * 3 * PaddleOcr.REC_HEIGHT * WARM_CROP_WIDTH)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(dummy), shape).use { input ->
            rec.run(mapOf(rec.inputNames.first() to input)).close()
            hand?.rec?.run(mapOf(hand.rec.inputNames.first() to input))?.close()
        }
        Log.i(TAG, "warm up ${(System.nanoTime() - started) / NANOS_PER_MS} ms")
    }

    private fun detect(frame: RgbaFrame): Pair<DetInput, FloatArray> {
        val input = PaddleOcr.detInput(frame, config.longSide)
        val prob =
            OnnxTensor
                .createTensor(
                    env,
                    FloatBuffer.wrap(input.tensor),
                    longArrayOf(1, 3, input.height.toLong(), input.width.toLong()),
                ).use { tensor ->
                    det.run(mapOf(det.inputNames.first() to tensor)).use { out ->
                        val buffer = (out[0] as OnnxTensor).floatBuffer
                        FloatArray(buffer.remaining()).also { buffer.get(it) }
                    }
                }
        return input to prob
    }

    private fun recognise(frame: RgbaFrame): List<TextBlock> {
        val started = System.nanoTime()
        val (input, prob) = detect(frame)
        val ran = System.nanoTime()
        val boxes =
            PaddleOcr.readingOrder(
                PaddleOcr.boxes(prob, input.width, input.height, input.scaleX, input.scaleY, config),
            )
        val detected = System.nanoTime()
        val lines = readAll(frame, boxes, boxes.indices.toList(), rec, characters, classes)
        val main = System.nanoTime()
        val again = hand?.let { h -> boxes.indices.filter { lines.getValue(it).second < h.below } }.orEmpty()
        if (hand != null && again.isNotEmpty()) {
            for ((i, read) in readAll(frame, boxes, again, hand.rec, hand.characters, hand.classes)) {
                if (read.second > lines.getValue(i).second) lines[i] = read
            }
        }
        val ordered =
            boxes.indices.mapNotNull { i ->
                val (text, confidence) = lines.getValue(i)
                val box = boxes[i]
                if (text.isBlank() || confidence < minConfidence) return@mapNotNull null
                val place = TextBox(box.left, box.top, box.left + box.width, box.top + box.height)
                TextBlock(text.trim(), (box.width * box.height).toInt(), confidence, place)
            }
        Log.i(
            TAG,
            "${boxes.size} boxes, ${ordered.size} lines kept, detect ${(ran - started) / NANOS_PER_MS} ms, " +
                "boxes ${(detected - ran) / NANOS_PER_MS} ms, read ${(main - detected) / NANOS_PER_MS} ms, " +
                "hand ${again.size} lines ${(System.nanoTime() - main) / NANOS_PER_MS} ms",
        )
        return ordered
    }

    /** Reads the boxes at [which] with one recogniser, similar widths batched together. */
    private fun readAll(
        frame: RgbaFrame,
        boxes: List<OcrBox>,
        which: List<Int>,
        session: OrtSession,
        chars: Map<Int, Char>,
        count: Int,
    ): MutableMap<Int, Pair<String, Float>> {
        val out = HashMap<Int, Pair<String, Float>>(which.size)
        // Similar widths batch together, so short words are not padded to the longest line.
        for (chunk in which.sortedBy { PaddleOcr.cropWidth(boxes[it]) }.chunked(BATCH)) {
            val reads = recogniseBatch(frame, chunk.map { boxes[it] }, session, chars, count)
            for ((n, line) in reads.withIndex()) out[chunk[n]] = line
        }
        return out
    }

    private fun recogniseBatch(
        frame: RgbaFrame,
        boxes: List<OcrBox>,
        session: OrtSession,
        chars: Map<Int, Char>,
        count: Int,
    ): List<Pair<String, Float>> {
        val (tensor, width) = PaddleOcr.recInput(frame, boxes)
        val shape = longArrayOf(boxes.size.toLong(), 3, PaddleOcr.REC_HEIGHT.toLong(), width.toLong())
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(tensor), shape).use { input ->
            session.run(mapOf(session.inputNames.first() to input)).use { out ->
                val result = out[0] as OnnxTensor
                val steps = result.info.shape[1].toInt()
                val buffer = result.floatBuffer
                val probs = FloatArray(buffer.remaining()).also { buffer.get(it) }
                boxes.indices.map { n -> PaddleOcr.ctc(probs, n * steps * count, steps, count, chars) }
            }
        }
    }

    fun close() {
        det.close()
        rec.close()
        hand?.rec?.close()
    }

    companion object {
        private const val TAG = "PaddleTextSource"
        private const val NANOS_PER_MS = 1_000_000L
        private const val BATCH = 6
        private const val THREADS = 4
        private const val RGBA = 4

        // A 4 by 3 camera frame, and a crop as wide as a short line at height 48.
        private const val WARM_WIDTH = 1280
        private const val WARM_HEIGHT = 960
        private const val WARM_CROP_WIDTH = 320
        const val META = "ocr.json"

        /**
         * Null when the OCR assets are missing or a digest does not match, then ML Kit reads
         * instead. [xnnpack] and [threads] override ocr.json, for timing runs on a phone.
         */
        fun load(
            assets: AssetManager,
            xnnpack: Boolean? = null,
            threads: Int? = null,
        ): PaddleTextSource? {
            val present = assets.list("")?.toSet().orEmpty()
            if (META !in present) return null
            val json = JSONObject(assets.open(META).use { it.readBytes().decodeToString() })
            val det = model(assets, present, json.getString("det_file"), json.getString("det_digest")) ?: return null
            val rec = model(assets, present, json.getString("rec_file"), json.getString("rec_digest")) ?: return null
            val characters = characterMap(json.getJSONObject("characters"))
            val env = OrtEnvironment.getEnvironment()
            val threadCount = threads ?: json.optInt("threads", THREADS)
            val useXnnpack = xnnpack ?: json.optBoolean("xnnpack", false)
            val config =
                OcrConfig(
                    longSide = json.optInt("long_side", OcrConfig().longSide),
                    thresh = json.optDouble("thresh", OcrConfig().thresh.toDouble()).toFloat(),
                    boxThresh = json.optDouble("box_thresh", OcrConfig().boxThresh.toDouble()).toFloat(),
                    unclip = json.optDouble("unclip", OcrConfig().unclip.toDouble()).toFloat(),
                )
            Log.i(TAG, "loaded, ${characters.size} characters of ${json.getInt("classes")}")
            return PaddleTextSource(
                env,
                session(env, det, threadCount, useXnnpack),
                session(env, rec, threadCount, useXnnpack),
                characters,
                json.getInt("classes"),
                config,
                json.optDouble("min_confidence", DEFAULT_MIN_CONFIDENCE).toFloat(),
                hand(assets, present, json, env, threadCount, useXnnpack),
            )
        }

        private fun characterMap(chars: JSONObject): Map<Int, Char> =
            chars.keys().asSequence().associate { it.toInt() to chars.getString(it).single() }

        /** Null when ocr.json names no hand recogniser or its file is missing or mismatched. */
        private fun hand(
            assets: AssetManager,
            present: Set<String>,
            json: JSONObject,
            env: OrtEnvironment,
            threads: Int,
            xnnpack: Boolean,
        ): Hand? {
            val file = json.optString("hand_file", "")
            if (file.isEmpty()) return null
            val bytes = model(assets, present, file, json.getString("hand_digest")) ?: return null
            Log.i(TAG, "hand recogniser loaded")
            return Hand(
                session(env, bytes, threads, xnnpack),
                characterMap(json.getJSONObject("hand_characters")),
                json.getInt("hand_classes"),
                json.optDouble("hand_below", DEFAULT_HAND_BELOW).toFloat(),
            )
        }

        /**
         * With XNNPACK its own pool does the work and ONNX Runtime's pool stays at one
         * thread, as ONNX Runtime advises. A phone where XNNPACK fails gets the plain CPU.
         */
        private fun session(
            env: OrtEnvironment,
            model: ByteArray,
            threads: Int,
            xnnpack: Boolean,
        ): OrtSession {
            if (xnnpack) {
                try {
                    val options =
                        OrtSession.SessionOptions().apply {
                            addXnnpack(mapOf("intra_op_num_threads" to "$threads"))
                            setIntraOpNumThreads(1)
                            addConfigEntry("session.intra_op.allow_spinning", "0")
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        }
                    return env.createSession(model, options).also { Log.i(TAG, "XNNPACK, $threads threads") }
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: Exception,
                ) {
                    Log.w(TAG, "XNNPACK failed, plain CPU instead, ${error.javaClass.simpleName}")
                }
            }
            val options =
                OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(threads)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
            return env.createSession(model, options)
        }

        private fun model(
            assets: AssetManager,
            present: Set<String>,
            file: String,
            digest: String,
        ): ByteArray? {
            if (file !in present) return null
            val bytes = assets.open(file).use { it.readBytes() }
            val actual = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            if (actual != digest) {
                Log.w(TAG, "$file digest mismatch, refusing to load")
                return null
            }
            return bytes
        }

        private const val DEFAULT_MIN_CONFIDENCE = 0.8
        private const val DEFAULT_HAND_BELOW = 0.95
    }
}
