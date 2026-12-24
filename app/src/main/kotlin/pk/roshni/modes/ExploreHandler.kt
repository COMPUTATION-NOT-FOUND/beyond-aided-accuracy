package pk.roshni.modes

import pk.roshni.core.detect.Detection
import pk.roshni.core.detect.DetectionPicker
import pk.roshni.core.detect.DistanceBand
import pk.roshni.core.detect.Place
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.core.tier.Tier
import pk.roshni.flow.Answer
import pk.roshni.flow.ModeHandler
import pk.roshni.recognise.Detector
import pk.roshni.ui.Mode

/** What the user asked about. One third of the frame, or everything in it. */
enum class ExploreTarget { LEFT, AHEAD, RIGHT, ALL }

/**
 * Says what is around the user and where.
 *
 * The detector finds boxes. Only classes with a reviewed Urdu name are spoken. A box
 * at or above the detector's high score is said plainly, a box between the low and
 * high score is hedged with maybe. For one third, the best box whose centre is in that
 * third is said with its place. If none is, the product models are asked about a crop
 * of that third, so a Pakistani product the detector does not know can still be named
 * through their calibrated thresholds. For everything, up to [MAX_ITEMS] boxes are said
 * left to right, one per class and place.
 *
 * [target] is set by the screen just before each capture. [onDetections] hands every box
 * and the chosen one to the screen for the partially sighted and expert overlays.
 */
class ExploreHandler(
    private val detector: Detector,
    private val products: ProductHandler?,
) : ModeHandler {
    override val mode: Mode = Mode.EXPLORE

    @Volatile
    var target = ExploreTarget.ALL

    var onDetections: (all: List<Detection>, chosen: Detection?) -> Unit = { _, _ -> }

    private val metadata get() = detector.metadata

    override suspend fun answer(frame: RgbaFrame): Answer {
        val all = detector.detect(frame)
        val asked = target
        return if (asked == ExploreTarget.ALL) everything(frame, all) else oneThird(frame, all, asked.place())
    }

    private suspend fun everything(
        frame: RgbaFrame,
        all: List<Detection>,
    ): Answer {
        val picks =
            all
                .filter { it.score >= metadata.minScore && it.area <= DetectionPicker.DEFAULT_MAX_AREA && named(it) }
                .sortedByDescending { it.score }
                .distinctBy { it.classIndex to DetectionPicker.place(it) }
                .take(MAX_ITEMS)
                .sortedBy { DetectionPicker.place(it).ordinal }
        onDetections(all, null)
        if (picks.isEmpty()) {
            return fromProducts(frame, Place.AHEAD) ?: Answer(Phrase.EXPLORE_NOTHING, emptyMap(), Tier.LOW)
        }
        val items =
            picks.joinToString(if (Spoken.english) ENGLISH_SEPARATOR else SEPARATOR) { box ->
                val place = placeWords(DetectionPicker.place(box))
                val distance = distanceWords(metadata.distance(box))
                // English says the name first, Urdu says it last.
                val name = spokenName(box)
                val english = Spoken.english
                val words = if (english) "$name $place $distance" else "$place $distance $name"
                if (box.score >= metadata.highScore) words else "${if (english) ENGLISH_MAYBE else MAYBE} $words"
            }
        val tier = if (picks.all { it.score >= metadata.highScore }) Tier.HIGH else Tier.MEDIUM
        return Answer(Phrase.EXPLORE_ITEMS, mapOf("items" to items), tier)
    }

    private suspend fun oneThird(
        frame: RgbaFrame,
        all: List<Detection>,
        place: Place,
    ): Answer {
        val best =
            DetectionPicker.pick(all.filter { DetectionPicker.place(it) == place }, metadata.minScore) { named(it) }
        onDetections(all, best)
        return best?.let { describe(it) }
            ?: fromProducts(frame, place)
            ?: Answer(Phrase.EXPLORE_NOTHING_AT, mapOf("place" to placeWords(place)), Tier.LOW)
    }

    /** What to say about one box, where it is and what it is. Null when its class has no Urdu name. */
    fun describe(box: Detection): Answer? {
        val name = spokenName(box) ?: return null
        val plain = box.score >= metadata.highScore
        return Answer(
            if (plain) Phrase.EXPLORE_ONE else Phrase.EXPLORE_ONE_MAYBE,
            mapOf(
                "place" to placeWords(DetectionPicker.place(box)),
                "distance" to distanceWords(metadata.distance(box)),
                "name" to name,
            ),
            if (plain) Tier.HIGH else Tier.MEDIUM,
        )
    }

    /** Rough distance band of a box, for the expert overlay. */
    fun distance(box: Detection): DistanceBand = metadata.distance(box)

    /**
     * The product's Urdu name for product and date, or null. Only a box at or above
     * the high score counts, then the product models on the centre third. Never hedged,
     * because a wrong name before a date is worse than no name.
     */
    suspend fun productName(frame: RgbaFrame): String? {
        val box = DetectionPicker.pick(detector.detect(frame), metadata.highScore) { named(it) }
        if (box != null) return spokenName(box)
        val answer = fromProducts(frame, Place.AHEAD) ?: return null
        return answer.args["name"].takeIf { answer.phrase == Phrase.EXPLORE_ONE }
    }

    /** True when this box would be spoken: named, above the low cut, not background sized. */
    fun speakable(box: Detection): Boolean =
        named(box) && box.score >= metadata.minScore && box.area <= DetectionPicker.DEFAULT_MAX_AREA

    /** The detector's English label, for the expert overlay. */
    fun label(box: Detection): String = metadata.label(box)

    /** Boxes under this are not worth drawing even for testers. */
    val drawScore: Float get() = metadata.minScore / 2

    /** The product models on the crop of one third, or the whole frame for ahead when nothing was found anywhere. */
    private suspend fun fromProducts(
        frame: RgbaFrame,
        place: Place,
    ): Answer? {
        val handler = products ?: return null
        val (left, right) = THIRDS.getValue(place)
        val answer = handler.answer(frame.uprightCrop(left, 0f, right, 1f))
        val name =
            when (answer.phrase) {
                Phrase.PRODUCT_IS, Phrase.PRODUCT_MAYBE -> answer.args["name"]
                else -> null
            } ?: return null
        val plain = answer.phrase == Phrase.PRODUCT_IS
        return Answer(
            if (plain) Phrase.EXPLORE_ONE else Phrase.EXPLORE_ONE_MAYBE,
            // No box from the product models, so no distance to say.
            mapOf("place" to placeWords(place), "distance" to "", "name" to name),
            answer.tier,
        )
    }

    private fun named(box: Detection) = metadata.name(box) != null

    /** The name to say for a box in the spoken language, or null when its class has no reviewed name. */
    private fun spokenName(box: Detection): String? = metadata.name(box)?.spoken(metadata.label(box))

    companion object {
        const val MAX_ITEMS = 4
        private const val SEPARATOR = "، "
        private const val MAYBE = "شاید"
        private const val ENGLISH_SEPARATOR = ", "
        private const val ENGLISH_MAYBE = "maybe"
        private const val ONE_THIRD = 1f / 3
        private const val TWO_THIRDS = 2f / 3
        private val THIRDS =
            mapOf(
                Place.LEFT to (0f to ONE_THIRD),
                Place.AHEAD to (ONE_THIRD to TWO_THIRDS),
                Place.RIGHT to (TWO_THIRDS to 1f),
            )

        /** Rough distance in casual steps, never metres, A draft pending native sign off. */
        fun distanceWords(band: DistanceBand): String =
            when (band) {
                DistanceBand.NEAR -> if (Spoken.english) "very close" else "بالکل پاس"
                DistanceBand.ONE_TWO_STEPS -> if (Spoken.english) "one or two steps away" else "ایک دو قدم پر"
                DistanceBand.THREE_FOUR_STEPS -> if (Spoken.english) "three or four steps away" else "تین چار قدم پر"
                DistanceBand.FAR -> if (Spoken.english) "far away" else "کافی دور"
            }

        /** Urdu for each place, said before the item name. A draft pending native sign off. */
        fun placeWords(place: Place): String =
            when (place) {
                Place.LEFT -> if (Spoken.english) "on the left" else "بائیں طرف"
                Place.AHEAD -> if (Spoken.english) "ahead" else "سامنے"
                Place.RIGHT -> if (Spoken.english) "on the right" else "دائیں طرف"
            }

        private fun ExploreTarget.place(): Place =
            when (this) {
                ExploreTarget.LEFT -> Place.LEFT
                ExploreTarget.RIGHT -> Place.RIGHT
                else -> Place.AHEAD
            }
    }
}
