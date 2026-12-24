package pk.roshni.core.detect

import kotlin.math.max
import kotlin.math.tan

/** Rough distance, said in steps, never in metres, */
enum class DistanceBand { NEAR, ONE_TWO_STEPS, THREE_FOUR_STEPS, FAR }

/**
 * A rough distance from one box, with no depth sensor.
 *
 * An object of known typical size [sizeMetres] that fills a known angle of the camera's
 * view is about size divided by twice the tangent of half that angle away. The angle is
 * the box's share of the frame times the field of view, taken on whichever side, height
 * or width, the box fills more. The field of view is a typical phone value, not measured
 * per phone, and real objects vary in size, so the answer is only good to a band.
 *
 * A box that touches both opposite edges is bigger than the view, so it is near. A class
 * with no typical size falls back to how much of the frame the box fills.
 */
object DistanceEstimator {
    /** Typical portrait field of view of a phone's main camera, top to bottom. */
    const val DEFAULT_VERTICAL_FOV = 60.0

    fun band(
        box: Detection,
        sizeMetres: Double?,
        verticalFovDegrees: Double = DEFAULT_VERTICAL_FOV,
        frameAspect: Double = PORTRAIT_ASPECT,
    ): DistanceBand {
        val height = (box.bottom - box.top).toDouble().coerceIn(0.0, 1.0)
        val width = (box.right - box.left).toDouble().coerceIn(0.0, 1.0)
        val spansHeight = box.top <= EDGE && box.bottom >= 1 - EDGE
        val spansWidth = box.left <= EDGE && box.right >= 1 - EDGE
        if (spansHeight || spansWidth) return DistanceBand.NEAR
        val metres = sizeMetres?.let { metres(height, width, it, verticalFovDegrees, frameAspect) }
        return if (metres != null) fromMetres(metres) else fromShare(max(height, width))
    }

    /** Distance in metres, or null when the box has no size. */
    fun metres(
        heightShare: Double,
        widthShare: Double,
        sizeMetres: Double,
        verticalFovDegrees: Double,
        frameAspect: Double,
    ): Double? {
        val halfV = Math.toRadians(verticalFovDegrees) / 2
        val halfH = kotlin.math.atan(tan(halfV) * frameAspect)
        val angle = max(heightShare * halfV * 2, widthShare * halfH * 2)
        if (angle <= 0.0) return null
        return sizeMetres / (2 * tan(angle / 2))
    }

    fun fromMetres(metres: Double): DistanceBand =
        when {
            metres < NEAR_M -> DistanceBand.NEAR
            metres < TWO_STEPS_M -> DistanceBand.ONE_TWO_STEPS
            metres < FOUR_STEPS_M -> DistanceBand.THREE_FOUR_STEPS
            else -> DistanceBand.FAR
        }

    private fun fromShare(share: Double): DistanceBand =
        when {
            share > NEAR_SHARE -> DistanceBand.NEAR
            share > TWO_STEPS_SHARE -> DistanceBand.ONE_TWO_STEPS
            share > FOUR_STEPS_SHARE -> DistanceBand.THREE_FOUR_STEPS
            else -> DistanceBand.FAR
        }

    /** Upright frames are 3 wide by 4 tall. */
    const val PORTRAIT_ASPECT = 3.0 / 4.0
    private const val EDGE = 0.02f
    private const val NEAR_M = 1.0
    private const val TWO_STEPS_M = 2.2
    private const val FOUR_STEPS_M = 4.0
    private const val NEAR_SHARE = 0.6
    private const val TWO_STEPS_SHARE = 0.3
    private const val FOUR_STEPS_SHARE = 0.12
}
