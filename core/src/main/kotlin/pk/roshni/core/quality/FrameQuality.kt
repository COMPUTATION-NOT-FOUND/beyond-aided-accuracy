package pk.roshni.core.quality

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * A grey image as the camera's Y plane. [pixels] holds [width] times [height]
 * unsigned bytes in row order, as the sensor delivered them. This is the only image
 * type the pure code sees.
 */
class LumaFrame(
    val width: Int,
    val height: Int,
    val pixels: ByteArray,
    /** Clockwise degrees to rotate the frame so it is upright. 0, 90, 180 or 270. */
    val rotationDegrees: Int = 0,
) {
    init {
        require(width > 0 && height > 0) { "frame must have size" }
        require(pixels.size == width * height) { "pixels must be width times height" }
        require(
            rotationDegrees in setOf(0, ROTATION_90, ROTATION_180, ROTATION_270),
        ) { "rotation must be a right angle" }
    }

    fun at(
        x: Int,
        y: Int,
    ): Int = pixels[y * width + x].toInt() and BYTE_MASK

    private companion object {
        const val BYTE_MASK = 0xFF
        const val ROTATION_90 = 90
        const val ROTATION_180 = 180
        const val ROTATION_270 = 270
    }
}

/** Why a frame was refused, in the order they are checked. */
enum class QualityProblem { TOO_DARK, GLARE, BLUR, EMPTY }

/** The numbers behind a verdict, kept so thresholds can be tuned on Spike B photos. */
data class QualityMeasures(
    val meanLuma: Double,
    val saturatedFraction: Double,
    val sharpness: Double,
    val contrast: Double,
    /** The share of the frame a real hotspot covers, 0.0 when there is none. */
    val glareFraction: Double = 0.0,
)

data class QualityVerdict(
    val problem: QualityProblem?,
    val measures: QualityMeasures,
) {
    val isUsable: Boolean get() = problem == null
}

/**
 * Cut points for the four checks. [source] says where they came from, the same
 * way tier thresholds do. The provisional numbers are placeholders until Spike B
 * photos exist to set them.
 */
data class QualityThresholds(
    val minMeanLuma: Double,
    val minSharpness: Double,
    val minContrast: Double,
    val source: String,
) {
    companion object {
        val PROVISIONAL =
            QualityThresholds(
                minMeanLuma = 40.0,
                minSharpness = 6.0,
                minContrast = 12.0,
                source = "provisional, set on synthetic frames, replace after P1-12",
            )
    }
}

/**
 * Decides whether a frame is worth recognising, and if not, why.
 *
 * Pure functions over a luma frame. Dark is a low mean. Glare is a real hotspot,
 * see [Hotspot]. Blur is low sharpness, measured as the mean absolute
 * Laplacian. Empty is low contrast, measured as the standard deviation. The checks
 * run in that order because the first problem is the one the user can fix first.
 * Frames are subsampled by [step] so the check stays cheap on a phone.
 */
class FrameQuality(
    private val thresholds: QualityThresholds = QualityThresholds.PROVISIONAL,
    private val step: Int = DEFAULT_STEP,
) {
    fun assess(frame: LumaFrame): QualityVerdict {
        val measures = measure(frame)
        val problem =
            when {
                measures.meanLuma < thresholds.minMeanLuma -> QualityProblem.TOO_DARK
                measures.glareFraction > 0.0 -> QualityProblem.GLARE
                measures.sharpness < thresholds.minSharpness -> QualityProblem.BLUR
                measures.contrast < thresholds.minContrast -> QualityProblem.EMPTY
                else -> null
            }
        return QualityVerdict(problem, measures)
    }

    fun measure(frame: LumaFrame): QualityMeasures {
        var sum = 0.0
        var sumSquares = 0.0
        var saturated = 0
        var count = 0
        var laplacian = 0.0
        var laplacianCount = 0
        val gridWidth = (frame.width + step - 1) / step
        val grid = IntArray(gridWidth * ((frame.height + step - 1) / step))
        var y = 0
        while (y < frame.height) {
            var x = 0
            while (x < frame.width) {
                val v = frame.at(x, y)
                sum += v
                grid[y / step * gridWidth + x / step] = v
                sumSquares += v.toDouble() * v
                if (v >= SATURATED) saturated += 1
                count += 1
                val hasNeighbours = x >= step && y >= step
                val inside = x + step < frame.width && y + step < frame.height
                if (hasNeighbours && inside) {
                    val around =
                        frame.at(x - step, y) + frame.at(x + step, y) + frame.at(x, y - step) + frame.at(x, y + step)
                    laplacian += abs(around - NEIGHBOURS * v).toDouble()
                    laplacianCount += 1
                }
                x += step
            }
            y += step
        }
        val mean = sum / count
        val variance = (sumSquares / count - mean * mean).coerceAtLeast(0.0)
        return QualityMeasures(
            meanLuma = mean,
            saturatedFraction = saturated.toDouble() / count,
            sharpness = if (laplacianCount == 0) 0.0 else laplacian / laplacianCount,
            contrast = sqrt(variance),
            glareFraction = Hotspot.share(grid, gridWidth, grid.size / gridWidth, mean),
        )
    }

    private companion object {
        const val DEFAULT_STEP = 4
        const val SATURATED = 250
        const val NEIGHBOURS = 4
    }
}
