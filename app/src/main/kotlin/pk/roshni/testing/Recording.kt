package pk.roshni.testing

import pk.roshni.core.detect.Detection
import pk.roshni.core.image.RgbaFrame
import pk.roshni.recognise.Detector
import pk.roshni.recognise.Recogniser
import pk.roshni.recognise.Recognition

/**
 * Passes every call through unchanged and tells testing mode what the model
 * answered, the top [TOP] classes with their calibrated scores. Costs nothing when
 * testing is off, because the recorder drops the text at once.
 */
class RecordingRecogniser(
    private val inner: Recogniser,
    private val name: String,
    private val recorder: TestRecorder,
) : Recogniser by inner {
    override fun recognise(frame: RgbaFrame): Recognition {
        val result = inner.recognise(frame)
        if (recorder.recording) recorder.model("$name: ${top(result)}")
        return result
    }

    private fun top(result: Recognition): String =
        result.scores.indices
            .sortedByDescending { result.scores[it] }
            .take(TOP)
            .joinToString(", ") { "${metadata.classes[it]} ${"%.3f".format(result.scores[it])}" }

    private companion object {
        const val TOP = 3
    }
}

/** The same for the detector, its strongest boxes with label, score and position. */
class RecordingDetector(
    private val inner: Detector,
    private val recorder: TestRecorder,
    private val name: String = "objects",
) : Detector by inner {
    override fun detect(frame: RgbaFrame): List<Detection> {
        val found = inner.detect(frame)
        if (recorder.recording) {
            val boxes =
                found
                    .sortedByDescending { it.score }
                    .take(TOP)
                    .joinToString(", ") { describe(it) }
            recorder.model("$name: $boxes")
        }
        return found
    }

    private fun describe(box: Detection): String {
        val edges = listOf(box.left, box.top, box.right, box.bottom).joinToString(" ") { "%.2f".format(it) }
        return "${metadata.label(box)} ${"%.2f".format(box.score)} at $edges"
    }

    private companion object {
        const val TOP = 5
    }
}
