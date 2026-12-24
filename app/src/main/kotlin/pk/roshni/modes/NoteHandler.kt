package pk.roshni.modes

import pk.roshni.core.detect.Detection
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.core.tier.Feature
import pk.roshni.core.tier.Thresholds
import pk.roshni.core.tier.Tier
import pk.roshni.core.tier.TierConfig
import pk.roshni.core.tier.TierPolicy
import pk.roshni.core.urdu.UrduWords
import pk.roshni.flow.Answer
import pk.roshni.flow.ModeHandler
import pk.roshni.recognise.Detector
import pk.roshni.recognise.Recogniser
import pk.roshni.recognise.YoloRows
import pk.roshni.ui.Mode

/**
 * Says the denomination or says it is not sure. Nothing in between.
 *
 * The threshold comes from the model's own calibration report, never from a guess.
 * Class ids look like pkr_500, or pkr_500_front and pkr_500_back when the model
 * learned the two sides apart, The number is what is spoken, in Urdu words,
 * and the side never is. A class id that does not parse is treated as not sure,
 * because speaking a wrong denomination is the one thing this mode must never do.
 *
 * Only the top class is compared with the threshold. Adding the front and back
 * scores of one value would raise the score above what calibration measured, so
 * the threshold would no longer mean what the report says.
 *
 * With a [finder], two or more boxes mean several notes. Each box goes to the same
 * classifier at the same cut, left to right. A total is only said when every note found
 * is sure and no boxes overlap heavily, because a covered note cannot be read and a wrong
 * total is worse than none. Zero or one box takes the whole frame path, as before.
 *
 * A half covered note's crop is mostly its neighbour, so the classifier can read the
 * neighbour's value with full confidence. Two touching boxes with one value are therefore
 * both treated as not sure. Two real notes of one value lying over each other only get
 * asked to spread out.
 */
class NoteHandler(
    private val recogniser: Recogniser,
    private val finder: Detector? = null,
) : ModeHandler {
    override val mode: Mode = Mode.NOTE

    /**
     * The stricter of the two calibrated cuts, Notes have no hedge, so the cut that
     * earns plain speech is the only one that may speak a value. Models calibrated before
     * the high cut existed fall back to the reject cut.
     */
    val threshold: Double = recogniser.metadata.highThreshold ?: recogniser.metadata.threshold

    private val config: TierConfig =
        TierConfig(
            thresholds = Feature.entries.associateWith { Thresholds(high = threshold, medium = threshold) },
            source = recogniser.metadata.source,
        )

    override suspend fun answer(frame: RgbaFrame): Answer {
        val found = finder?.let { f -> f.detect(frame).filter { it.score >= f.metadata.minScore } }.orEmpty()
        val boxes = mergeSplit(found, frame.uprightWidth.toFloat() / frame.uprightHeight.coerceAtLeast(1))
        if (boxes.size < 2) {
            val amount =
                boxes.singleOrNull()?.let { sureAmount(crop(frame, it)) }
                    ?: sureAmount(frame)
                    ?: return unsure(frame)
            return Answer(Phrase.NOTE_IS, mapOf("amount" to UrduWords.number(amount)), Tier.HIGH)
        }
        if (jumbled(boxes)) return SPREAD
        val ordered = boxes.sortedBy { it.left + it.right }
        return several(withoutTwins(ordered, ordered.map { sureAmount(crop(frame, it)) }))
    }

    /** The value when the top class clears the cut and parses, else null. */
    private fun sureAmount(frame: RgbaFrame): Int? {
        val result = recogniser.recognise(frame)
        val tier = TierPolicy.tierFor(Feature.NOTE, result.topScore.toDouble(), rejected = false, config)
        return denomination(recogniser.metadata.classes[result.topIndex]).takeIf { tier == Tier.HIGH }
    }

    /**
     * Why the whole picture was not sure. Each half is read on its own. Halves that
     * are sure of different values mean several notes, and the user is asked to show one at
     * a time. No value is spoken from a half, because a half is not what calibration measured.
     * Several notes of one value look like one note here and are not told apart.
     *
     * A finger over a note makes one half misread, so "several" was said for one note.
     * With a finder, which saw at most one note to get here, "several" is never said. Without
     * one, it needs two opposite halves that are each sure and disagree.
     */
    private fun unsure(frame: RgbaFrame): Answer {
        val amounts = HALVES.map { sureAmount(frame.uprightCrop(it[0], it[1], it[2], it[LAST])) }
        val phrase = halvesPhrase(amounts, finderSaw = finder != null)
        return Answer(phrase, emptyMap(), Tier.LOW)
    }

    private fun crop(
        frame: RgbaFrame,
        box: Detection,
    ): RgbaFrame {
        val padX = (box.right - box.left) * MARGIN
        val padY = (box.bottom - box.top) * MARGIN
        return frame.uprightCrop(box.left - padX, box.top - padY, box.right + padX, box.bottom + padY)
    }

    companion object {
        private val NOTE_CLASS = Regex("""pkr_(\d{1,4})(?:_(?:front|back))?""")

        /** Share of a box added on each side of a crop. Must match note_detect.py. */
        const val MARGIN = 0.05f

        /** Boxes overlapping more than this are a jumble. Must match note_detect.py. */
        const val JUMBLE = 0.3f

        /** A box with more than this share inside another is a jumble. Must match note_gate.py. */
        const val INSIDE = 0.5f

        /** Boxes overlapping more than this may share a crop. Must match note_gate.py. */
        const val TWINS = 0.05f

        /** Left, right, top and bottom half, as fractions of the upright picture. */
        private const val LAST = 3
        private val HALVES =
            listOf(
                listOf(0f, 0f, 0.5f, 1f),
                listOf(0.5f, 0f, 1f, 1f),
                listOf(0f, 0f, 1f, 0.5f),
                listOf(0f, 0.5f, 1f, 1f),
            )

        private val SPREAD = Answer(Phrase.NOTES_SPREAD, emptyMap(), Tier.LOW)

        /** Split boxes overlap by this share of the smaller side across the gap. Must match note_gate.py. */
        const val ALIGN = 0.6f

        /** The widest gap between split boxes, as a share of the smaller one. Must match note_gate.py. */
        const val GAP = 0.15f

        /** Long side over short side of a whole note, from Rs 10 (1.77) to Rs 5000 (2.33), with slack. */
        const val NOTE_MIN = 1.7f
        const val NOTE_MAX = 2.8f

        /**
         * What the halves of an unsure picture mean, left, right, top and bottom. With a finder,
         * or when no opposite pair is sure of two values, "several" is never said.
         */
        fun halvesPhrase(
            amounts: List<Int?>,
            finderSaw: Boolean,
        ): Phrase {
            val disagree = { a: Int?, b: Int? -> a != null && b != null && a != b }
            val several = disagree(amounts[0], amounts[1]) || disagree(amounts[2], amounts[LAST])
            return when {
                several && !finderSaw -> Phrase.NOTES_SEVERAL
                amounts.any { it != null } -> Phrase.NOTE_ONE_ONLY
                else -> Phrase.NOT_SURE_TRY_AGAIN
            }
        }

        /**
         * Joins boxes that are one note cut in two by a finger. Two boxes join when they
         * line up, the gap is narrow, they are not a jumble, and together they have a note's
         * shape. Two real notes side by side make a shape too long, or too square, to be one.
         * [aspect] is the upright width over the upright height, since boxes are fractions.
         */
        fun mergeSplit(
            boxes: List<Detection>,
            aspect: Float,
        ): List<Detection> {
            val out = boxes.toMutableList()
            var joined = true
            while (joined) {
                joined = false
                loop@ for (i in out.indices) {
                    for (j in i + 1 until out.size) {
                        if (oneNote(out[i], out[j], aspect)) {
                            val (a, b) = out[i] to out[j]
                            out[i] =
                                Detection(
                                    a.classIndex,
                                    maxOf(a.score, b.score),
                                    minOf(a.top, b.top),
                                    minOf(a.left, b.left),
                                    maxOf(a.bottom, b.bottom),
                                    maxOf(a.right, b.right),
                                )
                            out.removeAt(j)
                            joined = true
                            break@loop
                        }
                    }
                }
            }
            return out
        }

        private fun oneNote(
            a: Detection,
            b: Detection,
            aspect: Float,
        ): Boolean {
            if (YoloRows.overlap(a, b) > JUMBLE || inside(a, b) > INSIDE) return false
            val across = minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)
            val along = minOf(a.right, b.right) - maxOf(a.left, b.left)
            val sideBySide =
                across >= ALIGN * minOf(a.bottom - a.top, b.bottom - b.top) &&
                    -along <= GAP * minOf(a.right - a.left, b.right - b.left)
            val stacked =
                along >= ALIGN * minOf(a.right - a.left, b.right - b.left) &&
                    -across <= GAP * minOf(a.bottom - a.top, b.bottom - b.top)
            val w = (maxOf(a.right, b.right) - minOf(a.left, b.left)) * aspect
            val h = maxOf(a.bottom, b.bottom) - minOf(a.top, b.top)
            val ratio = if (minOf(w, h) > 0f) maxOf(w, h) / minOf(w, h) else 0f
            return (sideBySide || stacked) && ratio in NOTE_MIN..NOTE_MAX
        }

        /** pkr_500, pkr_500_front and pkr_500_back become 500. Anything else becomes null. */
        fun denomination(classId: String): Int? =
            NOTE_CLASS
                .matchEntire(classId)
                ?.groupValues
                ?.get(1)
                ?.toInt()
                ?.takeIf { it in 1..UrduWords.MAX_NUMBER }

        fun jumbled(boxes: List<Detection>): Boolean =
            boxes.indices.any { i ->
                (i + 1 until boxes.size).any { j ->
                    YoloRows.overlap(boxes[i], boxes[j]) > JUMBLE || inside(boxes[i], boxes[j]) > INSIDE
                }
            }

        /** The share of the smaller box that lies inside the larger. */
        fun inside(
            a: Detection,
            b: Detection,
        ): Float {
            val w = (minOf(a.right, b.right) - maxOf(a.left, b.left)).coerceAtLeast(0f)
            val h = (minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)).coerceAtLeast(0f)
            val smaller = minOf((a.right - a.left) * (a.bottom - a.top), (b.right - b.left) * (b.bottom - b.top))
            return if (smaller > 0f) w * h / smaller else 0f
        }

        /** Each amount, or null when a touching box read the same value. */
        fun withoutTwins(
            boxes: List<Detection>,
            amounts: List<Int?>,
        ): List<Int?> =
            amounts.mapIndexed { i, amount ->
                amount.takeUnless {
                    amounts.indices.any { j ->
                        j != i && amounts[j] == amount && YoloRows.overlap(boxes[i], boxes[j]) > TWINS
                    }
                }
            }

        /** What to say for notes read left to right, null for each one not sure. */
        fun several(amounts: List<Int?>): Answer {
            val known = amounts.filterNotNull()
            val words = known.joinToString(if (Spoken.english) ", " else "، ") { UrduWords.number(it) }
            return when {
                known.isEmpty() -> SPREAD
                known.size == amounts.size ->
                    Answer(
                        Phrase.NOTES_TOTAL,
                        mapOf(
                            "count" to UrduWords.number(known.size),
                            "amounts" to words,
                            "total" to UrduWords.number(known.sum()),
                        ),
                        Tier.HIGH,
                    )
                else ->
                    Answer(
                        Phrase.NOTES_SOME,
                        mapOf("amounts" to words, "count" to UrduWords.number(amounts.size - known.size)),
                        Tier.MEDIUM,
                    )
            }
        }
    }
}
