package pk.roshni.recognise

import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Spoken

/**
 * Metadata written by `roshni-train export` next to the model file. Read from assets.
 * The digest is checked against the model bytes at load, threat T9 and T10.
 */
data class ModelMetadata(
    val classes: List<String>,
    val modelDigest: String,
    val temperature: Double,
    val threshold: Double,
    val source: String,
    /** Asset file name of the model. Defaults to the metadata name with a tflite suffix. */
    val file: String,
    /**
     * Urdu names by class id, looked up, never recognised, Empty for the note
     * model, whose amounts are spoken by UrduWords. A class with no name is never spoken.
     */
    val names: Map<String, ItemName> = emptyMap(),
    /**
     * Calibrated score at or above which an answer is spoken plainly. Null until a
     * report measures it, and then every accepted answer is hedged, never promoted.
     */
    val highThreshold: Double? = null,
)

/** A class's spoken Urdu name and its transliteration for reviewers and TalkBack. */
data class ItemName(
    val urdu: String,
    val transliteration: String,
) {
    /** The name to say. In English mode it is the class id with spaces, such as water bottle. */
    fun spoken(classId: String): String = if (Spoken.english) classId.replace('_', ' ') else urdu
}

/** One recognition. [scores] are calibrated probabilities in class order, summing to one. */
data class Recognition(
    val scores: FloatArray,
    val topIndex: Int,
) {
    val topScore: Float get() = scores[topIndex]
}

/**
 * A classifier behind one function.
 *
 * Takes a colour frame, returns calibrated scores. Implementations own their model
 * file and metadata. The reject decision is not made here, the tier policy makes it
 * with the threshold the metadata carries.
 */
interface Recogniser {
    val metadata: ModelMetadata

    fun recognise(frame: RgbaFrame): Recognition

    fun close()
}
