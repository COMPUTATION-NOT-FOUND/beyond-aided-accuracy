package pk.roshni.recognise

import android.content.res.AssetManager
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import org.json.JSONObject
import pk.roshni.core.image.ModelInput
import pk.roshni.core.image.RgbaFrame
import java.security.MessageDigest
import kotlin.math.exp

/**
 * Runs an exported LiteRT model from assets on the CPU.
 *
 * Loads `<name>.json` and the model file it names, checks the file's SHA-256 against the
 * digest in the metadata and refuses to load on a mismatch, so a repackaged APK with
 * a swapped model speaks nothing rather than something wrong. Threats T9 and T10.
 * Output logits are divided by the calibration temperature before the softmax, so
 * the scores mean what the report says they mean.
 */
class LiteRtRecogniser private constructor(
    override val metadata: ModelMetadata,
    private val model: CompiledModel,
) : Recogniser {
    private val inputs = model.createInputBuffers()
    private val outputs = model.createOutputBuffers()

    override fun recognise(frame: RgbaFrame): Recognition {
        val started = System.nanoTime()
        inputs[0].writeFloat(ModelInput.fromFrame(frame))
        model.run(inputs, outputs)
        val logits = outputs[0].readFloat()
        val scores = Calibrated.softmax(logits, metadata.temperature.toFloat())
        val top = scores.indices.maxByOrNull { scores[it] } ?: 0
        Log.i(
            TAG,
            "top index $top score ${"%.3f".format(scores[top])} in ${(System.nanoTime() - started) / NANOS_PER_MS} ms",
        )
        return Recognition(scores, top)
    }

    override fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }

    companion object {
        private const val TAG = "LiteRtRecogniser"
        private const val NANOS_PER_MS = 1_000_000L

        /** Null when the assets are missing, the digest does not match, or the metadata has no threshold. */
        fun load(
            assets: AssetManager,
            name: String,
        ): LiteRtRecogniser? {
            val metadata = readMetadata(assets, name) ?: return null
            val bytes = assets.open(metadata.file).use { it.readBytes() }
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
            if (digest != metadata.modelDigest) {
                Log.w(TAG, "${metadata.file} digest mismatch, refusing to load")
                return null
            }
            val model = CompiledModel.create(assets, metadata.file, CompiledModel.Options(Accelerator.CPU))
            Log.i(TAG, "$name loaded, ${metadata.classes.size} classes, ${bytes.size} bytes")
            return LiteRtRecogniser(metadata, model)
        }

        fun readMetadata(
            assets: AssetManager,
            name: String,
        ): ModelMetadata? {
            val present = assets.list("")?.toSet().orEmpty()
            if ("$name.json" !in present) return null
            val json = JSONObject(assets.open("$name.json").use { it.readBytes().decodeToString() })
            val file = json.optString("file", "$name.tflite")
            if (file !in present) return null
            if (json.isNull("threshold") || json.isNull("temperature")) {
                Log.w(TAG, "$name.json has no calibration, refusing to load")
                return null
            }
            val classes = json.getJSONArray("classes")
            val names = json.optJSONObject("names")
            return ModelMetadata(
                classes = List(classes.length()) { classes.getString(it) },
                modelDigest = json.getString("model_digest"),
                temperature = json.getDouble("temperature"),
                threshold = json.getDouble("threshold"),
                source = "$name.json, weights ${json.optString("weights_digest", "unknown")}",
                file = file,
                names =
                    names?.keys()?.asSequence()?.associateWith { id ->
                        val entry = names.getJSONObject(id)
                        ItemName(entry.getString("urdu"), entry.optString("transliteration"))
                    } ?: emptyMap(),
                highThreshold = if (json.isNull("high_threshold")) null else json.optDouble("high_threshold"),
            )
        }
    }
}

/** Pure helpers, tested in CalibratedTest. */
object Calibrated {
    fun softmax(
        logits: FloatArray,
        temperature: Float,
    ): FloatArray {
        require(temperature > 0f) { "temperature must be positive" }
        val scaled = FloatArray(logits.size) { logits[it] / temperature }
        val max = scaled.maxOrNull() ?: 0f
        val exps = FloatArray(scaled.size) { exp(scaled[it] - max) }
        val sum = exps.sum()
        return FloatArray(exps.size) { exps[it] / sum }
    }
}
