package pk.roshni.core.ocr

import pk.roshni.core.image.RgbaFrame
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * The model free parts of PP-OCRv6, so they are tested without a phone. Mirrors
 * training/src/roshni_train/ocr.py, which was scored on COCO-Text on 2026-10-26. Rotated
 * boxes read 45 percent of the words against 39 for upright boxes there, so boxes follow
 * the text's slant.
 *
 * Detection takes the upright frame resized so the long side is [OcrConfig.longSide],
 * both sides a multiple of 32, blue green red, ImageNet mean and deviation. Recognition
 * takes each box straightened to height 48, scaled to -1 to 1.
 */
data class OcrConfig(
    val longSide: Int = 960,
    val thresh: Float = 0.2f,
    val boxThresh: Float = 0.4f,
    val unclip: Float = 1.4f,
    val maxBoxes: Int = 60,
)

/** A text box in upright frame pixels, corners clockwise from the top left as x, y pairs. */
class OcrBox(
    val corners: FloatArray,
    val score: Float,
) {
    val top: Float get() = min(min(corners[1], corners[3]), min(corners[5], corners[7]))
    val left: Float get() = min(min(corners[0], corners[2]), min(corners[4], corners[6]))
    val width: Float get() = hypot(corners[2] - corners[0], corners[3] - corners[1])
    val height: Float get() = hypot(corners[6] - corners[0], corners[7] - corners[1])
}

/** The detector's input, 1 x 3 x [height] x [width], and the scale back to the frame. */
class DetInput(
    val tensor: FloatArray,
    val width: Int,
    val height: Int,
    val scaleX: Float,
    val scaleY: Float,
)

object PaddleOcr {
    const val REC_HEIGHT = 48
    private const val REC_MIN_WIDTH = 320
    private const val MULTIPLE = 32
    private const val MIN_SIDE = 3
    private const val TALL = 1.5f
    private const val MAX_BYTE = 255f
    private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    /** The upright frame resized for the detector, channel planes blue, green, red. */
    fun detInput(
        frame: RgbaFrame,
        longSide: Int,
    ): DetInput {
        val w = frame.uprightWidth
        val h = frame.uprightHeight
        val scale = longSide.toFloat() / max(w, h)
        val nw = max(MULTIPLE, (w * scale / MULTIPLE).roundToInt() * MULTIPLE)
        val nh = max(MULTIPLE, (h * scale / MULTIPLE).roundToInt() * MULTIPLE)
        val plane = nw * nh
        val out = FloatArray(plane * CHANNELS)
        val rgb = FloatArray(CHANNELS)
        val sx = w.toFloat() / nw
        val sy = h.toFloat() / nh
        for (y in 0 until nh) {
            for (x in 0 until nw) {
                sample(frame, (x + HALF) * sx - HALF, (y + HALF) * sy - HALF, rgb)
                val i = y * nw + x
                // Planes are blue, green, red, as PaddleOCR decodes images, each with its own mean.
                for (c in 0 until CHANNELS) {
                    out[c * plane + i] = (rgb[CHANNELS - 1 - c] / MAX_BYTE - MEAN[c]) / STD[c]
                }
            }
        }
        return DetInput(out, nw, nh, sx, sy)
    }

    /**
     * DB boxes from the probability map. Each 4 connected region over [OcrConfig.thresh]
     * becomes the smallest rotated rectangle around it, kept when its mean probability
     * reaches [OcrConfig.boxThresh], grown by DB's unclip distance, then mapped to the frame.
     */
    fun boxes(
        prob: FloatArray,
        width: Int,
        height: Int,
        scaleX: Float,
        scaleY: Float,
        config: OcrConfig = OcrConfig(),
    ): List<OcrBox> {
        val map = ProbMap(prob, width, height, config.thresh)
        val found = mutableListOf<OcrBox>()
        for (start in prob.indices) {
            if (found.size >= config.maxBoxes) break
            if (!map.unvisited(start)) continue
            val size = map.flood(start)
            box(map, size, scaleX, scaleY, config)?.let { found += it }
        }
        return found
    }

    /** The region just flooded as a grown, scaled box, or null when it is faint or thin. */
    private fun box(
        map: ProbMap,
        size: Int,
        scaleX: Float,
        scaleY: Float,
        config: OcrConfig,
    ): OcrBox? {
        val score = map.sum / size
        val rect = MinAreaRect.of(map.queue, size, map.width)
        if (score < config.boxThresh || rect == null || min(rect.width, rect.height) < MIN_SIDE) return null
        val grown = rect.grow(rect.width * rect.height * config.unclip / (2 * (rect.width + rect.height)))
        val corners = grown.corners()
        for (i in 0 until CORNERS) {
            corners[2 * i] = (corners[2 * i] * scaleX).coerceIn(0f, map.width * scaleX)
            corners[2 * i + 1] = (corners[2 * i + 1] * scaleY).coerceIn(0f, map.height * scaleY)
        }
        return OcrBox(corners, score)
    }

    /** A probability map being split into 4 connected regions over a threshold. */
    private class ProbMap(
        val prob: FloatArray,
        val width: Int,
        val height: Int,
        val thresh: Float,
    ) {
        private val label = IntArray(width * height)
        private var regions = 0

        /** The pixels of the last flooded region, from index 0. */
        val queue = IntArray(width * height)

        /** The summed probability of the last flooded region. */
        var sum = 0f
            private set

        fun unvisited(p: Int) = label[p] == 0 && prob[p] > thresh

        /** Labels the region holding [start] and returns its pixel count. */
        fun flood(start: Int): Int {
            regions += 1
            var head = 0
            var tail = 0
            queue[tail++] = start
            label[start] = regions
            sum = 0f
            while (head < tail) {
                val p = queue[head++]
                sum += prob[p]
                val x = p % width
                val y = p / width
                if (x > 0 && unvisited(p - 1)) tail = push(p - 1, tail)
                if (x < width - 1 && unvisited(p + 1)) tail = push(p + 1, tail)
                if (y > 0 && unvisited(p - width)) tail = push(p - width, tail)
                if (y < height - 1 && unvisited(p + width)) tail = push(p + width, tail)
            }
            return tail
        }

        private fun push(
            q: Int,
            tail: Int,
        ): Int {
            label[q] = regions
            queue[tail] = q
            return tail + 1
        }
    }

    /** Reading order, rows of about one line height, then left to right. */
    fun readingOrder(boxes: List<OcrBox>): List<OcrBox> {
        val line =
            boxes
                .map {
                    it.height.coerceAtMost(
                        it.width,
                    )
                }.sorted()
                .getOrElse(boxes.size / 2) { 1f }
                .coerceAtLeast(1f)
        return boxes.sortedWith(compareBy({ (it.top / line).toInt() }, { it.left }))
    }

    /** Width of a box's crop at height 48. Tall boxes are read turned, as PaddleOCR does. */
    fun cropWidth(box: OcrBox): Int {
        val (w, h) =
            if (box.height / box.width.coerceAtLeast(1f) >=
                TALL
            ) {
                box.height to box.width
            } else {
                box.width to box.height
            }
        return max(1, ceil(REC_HEIGHT * w / h.coerceAtLeast(1f)).toInt())
    }

    /**
     * One recognition batch, N x 3 x 48 x W, W from the widest crop and at least 320.
     * Each box is sampled straight out of the frame with bilinear filtering, blue, green,
     * red, scaled to -1 to 1, and padded with zeros on the right.
     */
    fun recInput(
        frame: RgbaFrame,
        boxes: List<OcrBox>,
    ): Pair<FloatArray, Int> {
        val width = max(REC_MIN_WIDTH, boxes.maxOfOrNull { cropWidth(it) } ?: REC_MIN_WIDTH)
        val plane = REC_HEIGHT * width
        val out = FloatArray(boxes.size * CHANNELS * plane)
        val rgb = FloatArray(CHANNELS)
        for ((n, box) in boxes.withIndex()) {
            val c = box.corners
            // A tall box turns a quarter so the text runs left to right, PaddleOCR's np.rot90.
            val order =
                if (box.height / box.width.coerceAtLeast(1f) >=
                    TALL
                ) {
                    intArrayOf(1, 2, 3, 0)
                } else {
                    intArrayOf(0, 1, 2, 3)
                }
            val tlx = c[2 * order[0]]
            val tly = c[2 * order[0] + 1]
            val trx = c[2 * order[1]]
            val trY = c[2 * order[1] + 1]
            val blx = c[2 * order[3]]
            val bly = c[2 * order[3] + 1]
            val cw = min(width, cropWidth(box))
            for (v in 0 until REC_HEIGHT) {
                val fv = (v + HALF) / REC_HEIGHT
                for (u in 0 until cw) {
                    val fu = (u + HALF) / cw
                    sample(
                        frame,
                        tlx + fu * (trx - tlx) + fv * (blx - tlx) - HALF,
                        tly + fu * (trY - tly) + fv * (bly - tly) - HALF,
                        rgb,
                    )
                    for (ch in 0 until CHANNELS) {
                        out[n * CHANNELS * plane + ch * plane + v * width + u] =
                            (rgb[CHANNELS - 1 - ch] / MAX_BYTE - HALF) / HALF
                    }
                }
            }
        }
        return out to width
    }

    /**
     * Greedy CTC for one sequence of [steps] by [classes] probabilities. Index 0 is blank,
     * repeats collapse. Only the classes in [characters] can win, printable ASCII in the app,
     * so no other script ever reaches the voice, and the search is 96 classes, not 18710.
     * Confidence is the mean probability of the kept characters.
     */
    fun ctc(
        probs: FloatArray,
        offset: Int,
        steps: Int,
        classes: Int,
        characters: Map<Int, Char>,
    ): Pair<String, Float> {
        val allowed = characters.keys.toIntArray()
        val text = StringBuilder()
        var sum = 0f
        var kept = 0
        var last = 0
        for (t in 0 until steps) {
            val base = offset + t * classes
            var best = 0
            for (k in allowed) if (probs[base + k] > probs[base + best]) best = k
            if (best != 0 && best != last) {
                text.append(characters.getValue(best))
                sum += probs[base + best]
                kept += 1
            }
            last = best
        }
        return text.toString() to if (kept == 0) 0f else sum / kept
    }

    /** Bilinear red, green, blue of the upright frame at a real valued point, edges repeated. */
    private fun sample(
        frame: RgbaFrame,
        x: Float,
        y: Float,
        out: FloatArray,
    ) {
        val maxX = frame.uprightWidth - 1
        val maxY = frame.uprightHeight - 1
        val cx = x.coerceIn(0f, maxX.toFloat())
        val cy = y.coerceIn(0f, maxY.toFloat())
        val x0 = cx.toInt()
        val y0 = cy.toInt()
        val x1 = min(x0 + 1, maxX)
        val y1 = min(y0 + 1, maxY)
        val fx = cx - x0
        val fy = cy - y0
        val p = frame.pixels
        val i00 = frame.uprightIndex(x0, y0)
        val i10 = frame.uprightIndex(x1, y0)
        val i01 = frame.uprightIndex(x0, y1)
        val i11 = frame.uprightIndex(x1, y1)
        for (c in 0 until CHANNELS) {
            val top = (p[i00 + c].toInt() and BYTE) * (1 - fx) + (p[i10 + c].toInt() and BYTE) * fx
            val bottom = (p[i01 + c].toInt() and BYTE) * (1 - fx) + (p[i11 + c].toInt() and BYTE) * fx
            out[c] = top * (1 - fy) + bottom * fy
        }
    }

    private const val CHANNELS = 3
    private const val CORNERS = 4
    private const val HALF = 0.5f
    private const val BYTE = 0xFF
}
