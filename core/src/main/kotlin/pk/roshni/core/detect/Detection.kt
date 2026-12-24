package pk.roshni.core.detect

import kotlin.math.hypot

/** Where an item is across the frame, as the user would turn to it. */
enum class Place { LEFT, AHEAD, RIGHT }

/**
 * One box from the detector. Edges are fractions of the upright frame,
 * zero at the top left. [classIndex] indexes the detector's label list.
 */
data class Detection(
    val classIndex: Int,
    val score: Float,
    val top: Float,
    val left: Float,
    val bottom: Float,
    val right: Float,
) {
    val area: Float get() = (right - left).coerceAtLeast(0f) * (bottom - top).coerceAtLeast(0f)
    val centreX: Float get() = (left + right) / 2
    val centreY: Float get() = (top + bottom) / 2
}

/**
 * Chooses the one box worth speaking about. Pure, so the rule is
 * tested without a model.
 *
 * A box below [minScore] is ignored. So is a box covering more than [maxArea] of the
 * frame, because that is the table or the floor behind the item, found on a coffee cup
 * photo where dining table outscored the cup. Of the rest, the highest score wins after
 * weighting by closeness to the centre, because the user points the phone at what they
 * mean. Weighting is half fixed and half central, so a strong box at the edge can still
 * beat a weak one in the middle.
 */
object DetectionPicker {
    const val DEFAULT_MAX_AREA = 0.85f

    fun pick(
        detections: List<Detection>,
        minScore: Float,
        maxArea: Float = DEFAULT_MAX_AREA,
        allowed: (Detection) -> Boolean = { true },
    ): Detection? =
        detections
            .filter { it.score >= minScore && it.area in Float.MIN_VALUE..maxArea && allowed(it) }
            .maxByOrNull { it.score * weight(it) }

    /** Left and right thirds, with a wider middle so a small wobble does not flip the word. */
    fun place(detection: Detection): Place =
        when {
            detection.centreX < LEFT_EDGE -> Place.LEFT
            detection.centreX > RIGHT_EDGE -> Place.RIGHT
            else -> Place.AHEAD
        }

    private fun weight(detection: Detection): Float {
        val distance = hypot(detection.centreX - HALF, detection.centreY - HALF) / MAX_DISTANCE
        return FIXED + (1 - FIXED) * (1 - distance.coerceIn(0f, 1f))
    }

    private const val HALF = 0.5f
    private const val MAX_DISTANCE = 0.7071f
    private const val FIXED = 0.5f
    private const val LEFT_EDGE = 0.38f
    private const val RIGHT_EDGE = 0.62f
}
