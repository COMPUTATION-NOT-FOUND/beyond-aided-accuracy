package pk.roshni.recognise

import android.content.res.AssetManager
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import org.json.JSONObject
import pk.roshni.core.detect.Detection
import pk.roshni.core.detect.DistanceBand
import pk.roshni.core.detect.DistanceEstimator
import pk.roshni.core.image.ModelInput
import pk.roshni.core.image.RgbaFrame
import java.security.MessageDigest

/** What the detector knows, from `objects.json`. */
data class DetectorMetadata(
    val labels: List<String>,
    val names: Map<String, ItemName>,
    val modelDigest: String,
    val file: String,
    val inputSize: Int,
    /** Boxes below this are never spoken. */
    val minScore: Float,
    /** Boxes at or above this are spoken plainly, the rest are hedged. */
    val highScore: Float,
    /** Typical largest size in metres per label, for rough distance, */
    val sizes: Map<String, Double> = emptyMap(),
    val verticalFovDegrees: Double = DistanceEstimator.DEFAULT_VERTICAL_FOV,
    /** [EFFICIENTDET] or [YOLO], so a retrained model swaps in through the assets alone. */
    val format: String = EFFICIENTDET,
    /** "cpu" or "gpu". GPU falls back to the CPU when the phone cannot run it. */
    val accelerator: String = CPU,
    /** Boxes overlapping by more than this keep only the best one. The note finder sets its own. */
    val overlap: Float = YoloRows.OVERLAP,
    /** [SQUASH] stretches the frame to the square, [PAD] centres it on grey, */
    val input: String = SQUASH,
) {
    /** Rough distance band for a box, */
    fun distance(detection: Detection): DistanceBand =
        DistanceEstimator.band(detection, sizes[label(detection)], verticalFovDegrees)

    fun label(detection: Detection): String = labels.getOrElse(detection.classIndex) { "?" }

    /** Null when the class has no reviewed Urdu name, so it is never spoken. */
    fun name(detection: Detection): ItemName? = names[label(detection)]

    companion object {
        const val EFFICIENTDET = "efficientdet"
        const val YOLO = "yolo"
        const val CPU = "cpu"
        const val GPU = "gpu"
        const val SQUASH = "squash"
        const val PAD = "pad"
    }
}

/**
 * The detector's four outputs, told apart by shape and values rather than position.
 * The LiteRT interpreter gave boxes, classes, scores, count, but CompiledModel gave the
 * count first on an emulator on 2026-10-24, so position cannot be trusted.
 */
data class Outputs(
    val boxes: FloatArray,
    val classes: FloatArray,
    val scores: FloatArray,
    val count: Int,
) {
    companion object {
        /**
         * Count is the one value. Boxes are four values per detection, the longest.
         * Of the two left, class indexes are whole numbers and reach above one, scores
         * never do. If neither reaches above one, which only happens when every class is
         * person or bicycle, the one with a fraction is the scores.
         */
        fun sort(arrays: List<FloatArray>): Outputs {
            require(arrays.size == OUTPUTS) { "detector must have four outputs, got ${arrays.size}" }
            val count = arrays.single { it.size == 1 }
            val boxes = arrays.maxBy { it.size }
            val (a, b) = arrays.filter { it !== count && it !== boxes }
            val classesFirst =
                when {
                    a.any { it > 1f } -> true
                    b.any { it > 1f } -> false
                    else -> b.any { it != it.toInt().toFloat() }
                }
            val (classes, scores) = if (classesFirst) a to b else b to a
            return Outputs(boxes, classes, scores, count.first().toInt())
        }

        private const val OUTPUTS = 4
    }
}

/**
 * A YOLO model's rows, six values per box, left, top, right, bottom, score, class.
 * Corners are fractions of the input, or pixels on some exports, which are divided by
 * [inputSize]. : our export gives one row per candidate with no NMS inside, so
 * rows under [FLOOR] are dropped and boxes of the same class that overlap by more than
 * [OVERLAP] keep only the highest score. On rows already through NMS this changes nothing.
 */
object YoloRows {
    private const val WIDTH = 6

    fun decode(
        rows: FloatArray,
        inputSize: Int,
        limit: Float = OVERLAP,
    ): List<Detection> {
        val starts = 0 until rows.size / WIDTH * WIDTH step WIDTH
        val inPixels =
            starts.any { at ->
                rows[at + SCORE] >= FLOOR &&
                    (0 until EDGES).any { rows[at + it] > PIXEL_HINT }
            }
        val scale = if (inPixels) inputSize.toFloat() else 1f
        val candidates =
            starts
                .filter { rows[it + SCORE] >= FLOOR }
                .map { at ->
                    Detection(
                        classIndex = rows[at + CLASS].toInt(),
                        score = rows[at + SCORE],
                        top = (rows[at + 1] / scale).coerceIn(0f, 1f),
                        left = (rows[at] / scale).coerceIn(0f, 1f),
                        bottom = (rows[at + 3] / scale).coerceIn(0f, 1f),
                        right = (rows[at + 2] / scale).coerceIn(0f, 1f),
                    )
                }.sortedByDescending { it.score }
        val kept = mutableListOf<Detection>()
        for (box in candidates) {
            if (kept.size == MAX_BOXES) break
            if (kept.none { it.classIndex == box.classIndex && overlap(it, box) > limit }) kept += box
        }
        return kept
    }

    /** Intersection over union of two boxes. */
    fun overlap(
        a: Detection,
        b: Detection,
    ): Float {
        val w = (minOf(a.right, b.right) - maxOf(a.left, b.left)).coerceAtLeast(0f)
        val h = (minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)).coerceAtLeast(0f)
        val inter = w * h
        val union = (a.right - a.left) * (a.bottom - a.top) + (b.right - b.left) * (b.bottom - b.top) - inter
        return if (union > 0f) inter / union else 0f
    }

    /** Below every spoken cut, 0.4 in objects.json, so hedged answers still see their boxes. */
    const val FLOOR = 0.25f
    const val OVERLAP = 0.45f
    private const val MAX_BOXES = 100
    private const val EDGES = 4
    private const val SCORE = 4
    private const val CLASS = 5
    private const val PIXEL_HINT = 1.5f
}

/** Finds boxes in a frame. An interface so handlers are tested without a model. */
interface Detector {
    val metadata: DetectorMetadata

    fun detect(frame: RgbaFrame): List<Detection>

    fun close()
}

/**
 * EfficientDet Lite0 from assets on the CPU, or a retrained YOLO
 * model when objects.json says `"format": "yolo"`, and the GPU when it says
 * `"accelerator": "gpu"`, so a better model swaps in through the assets alone.
 *
 * Same safety as LiteRtRecogniser. The model file's SHA-256 must match the metadata or
 * nothing loads. Input is the upright frame resized to 320 by 320 bytes. Outputs, in
 * order, are boxes as top, left, bottom, right fractions, class indexes, scores and a
 * count, checked with the LiteRT interpreter on 2026-10-24. The model in assets has its
 * output shapes made static by scripts/patch_detector.py, because CompiledModel gives
 * one value per output when the shapes are left open.
 */
class LiteRtDetector private constructor(
    override val metadata: DetectorMetadata,
    private val model: CompiledModel,
) : Detector {
    private val inputs = model.createInputBuffers()
    private val outputs = model.createOutputBuffers()

    override fun detect(frame: RgbaFrame): List<Detection> {
        val started = System.nanoTime()
        val found = if (metadata.format == DetectorMetadata.YOLO) runYolo(frame) else runEfficientDet(frame)
        val best = found.maxByOrNull { it.score }
        Log.i(
            TAG,
            "${found.count { it.score >= metadata.minScore }} boxes over the cut, best ${best?.let {
                metadata.label(
                    it,
                )
            }} " +
                "${"%.2f".format(best?.score ?: 0f)} in ${(System.nanoTime() - started) / NANOS_PER_MS} ms",
        )
        return found
    }

    private fun runYolo(frame: RgbaFrame): List<Detection> {
        val pad = metadata.input == DetectorMetadata.PAD
        inputs[0].writeFloat(ModelInput.unitFromFrame(frame, metadata.inputSize, pad))
        model.run(inputs, outputs)
        val found = YoloRows.decode(outputs[0].readFloat(), metadata.inputSize, metadata.overlap)
        return if (pad) found.map { ModelInput.unpad(it, frame) } else found
    }

    private fun runEfficientDet(frame: RgbaFrame): List<Detection> {
        inputs[0].writeInt8(ModelInput.bytesFromFrame(frame, metadata.inputSize))
        model.run(inputs, outputs)
        val out = Outputs.sort(outputs.map { it.readFloat() })
        val boxes = out.boxes
        val classes = out.classes
        val scores = out.scores
        val count = out.count
        val found =
            (0 until minOf(count, scores.size)).map { i ->
                Detection(
                    classIndex = classes[i].toInt(),
                    score = scores[i],
                    top = boxes[i * EDGES],
                    left = boxes[i * EDGES + 1],
                    bottom = boxes[i * EDGES + 2],
                    right = boxes[i * EDGES + 3],
                )
            }
        return found
    }

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }

    companion object {
        private const val TAG = "LiteRtDetector"
        private const val NANOS_PER_MS = 1_000_000L
        private const val EDGES = 4

        /** Null when the assets are missing or the digest does not match. */
        fun load(
            assets: AssetManager,
            name: String,
        ): LiteRtDetector? {
            val present = assets.list("")?.toSet().orEmpty()
            if ("$name.json" !in present) return null
            val metadata = parse(JSONObject(assets.open("$name.json").use { it.readBytes().decodeToString() }))
            if (metadata.file !in present) return null
            val bytes = assets.open(metadata.file).use { it.readBytes() }
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            if (digest != metadata.modelDigest) {
                Log.w(TAG, "${metadata.file} digest mismatch, refusing to load")
                return null
            }
            val model = compile(assets, metadata)
            Log.i(TAG, "$name loaded, ${metadata.format}, ${metadata.labels.size} labels, ${metadata.names.size} named")
            return LiteRtDetector(metadata, model)
        }

        /** The GPU when the metadata asks for it and the phone can run it, otherwise the CPU. */
        private fun compile(
            assets: AssetManager,
            metadata: DetectorMetadata,
        ): CompiledModel {
            if (metadata.accelerator == DetectorMetadata.GPU) {
                try {
                    return CompiledModel.create(assets, metadata.file, CompiledModel.Options(Accelerator.GPU)).also {
                        Log.i(TAG, "running on the gpu")
                    }
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: RuntimeException,
                ) {
                    Log.w(TAG, "gpu unavailable, ${error.javaClass.simpleName}, using the cpu")
                }
            }
            return CompiledModel.create(assets, metadata.file, CompiledModel.Options(Accelerator.CPU))
        }

        fun parse(json: JSONObject): DetectorMetadata {
            val labels = json.getJSONArray("labels")
            val names = json.getJSONObject("names")
            return DetectorMetadata(
                labels = List(labels.length()) { labels.getString(it) },
                names =
                    names.keys().asSequence().associateWith { key ->
                        val entry = names.getJSONObject(key)
                        ItemName(entry.getString("urdu"), entry.optString("transliteration"))
                    },
                modelDigest = json.getString("model_digest"),
                file = json.getString("file"),
                inputSize = json.getInt("input_size"),
                minScore = json.getDouble("min_score").toFloat(),
                highScore = json.getDouble("high_score").toFloat(),
                overlap = json.optDouble("nms_overlap", YoloRows.OVERLAP.toDouble()).toFloat(),
                sizes =
                    json.optJSONObject("sizes_m")?.let { sizes ->
                        sizes.keys().asSequence().associateWith { sizes.getDouble(it) }
                    } ?: emptyMap(),
                verticalFovDegrees = json.optDouble("vertical_fov_deg", DistanceEstimator.DEFAULT_VERTICAL_FOV),
                format = json.optString("format", DetectorMetadata.EFFICIENTDET),
                accelerator = json.optString("accelerator", DetectorMetadata.CPU),
                input = json.optString("input", DetectorMetadata.SQUASH),
            )
        }
    }
}
