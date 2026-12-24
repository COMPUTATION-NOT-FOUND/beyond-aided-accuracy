package pk.roshni.modes

import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.flow.Answer
import pk.roshni.flow.ModeHandler
import pk.roshni.recognise.Recogniser
import pk.roshni.ui.Mode

/**
 * Names the item in front, hedges, or says it does not know it.
 *
 * Two recognisers, The branded model, trained on the team's clips of Pakistani
 * products, is asked first. The everyday model, trained on Dollar Street, is asked when
 * the branded one rejects or is absent. Each model's own calibrated reject threshold
 * decides acceptance. An accepted answer is spoken plainly only above the model's
 * measured high threshold, otherwise it is hedged with PRODUCT_MAYBE. Without a measured
 * high threshold every accepted answer is hedged.
 *
 * Names are looked up from the model metadata. A class with no Urdu name is never
 * spoken, it counts as a rejection, so an unreviewed class cannot reach the user. The
 * person class speaks PERSON_AHEAD, a short note that is not a collision warning,
 */
class ProductHandler(
    private val branded: Recogniser?,
    private val everyday: Recogniser?,
) : ModeHandler {
    init {
        require(branded != null || everyday != null) { "Product mode needs at least one recogniser" }
    }

    override val mode: Mode = Mode.PRODUCT

    override suspend fun answer(frame: RgbaFrame): Answer {
        for (recogniser in listOfNotNull(branded, everyday)) {
            accepted(recogniser, frame)?.let { return it }
        }
        return Answer(Phrase.PRODUCT_UNKNOWN, emptyMap(), Tier.UNKNOWN)
    }

    private fun accepted(
        recogniser: Recogniser,
        frame: RgbaFrame,
    ): Answer? {
        val metadata = recogniser.metadata
        val result = recogniser.recognise(frame)
        val classId = metadata.classes[result.topIndex]
        val score = result.topScore.toDouble()
        val name = metadata.names[classId]
        if (score < metadata.threshold || classId == UNKNOWN_CLASS || name == null) return null
        val plain = metadata.highThreshold?.let { score >= it } ?: false
        return when {
            classId == PERSON_CLASS -> Answer(Phrase.PERSON_AHEAD, emptyMap(), if (plain) Tier.HIGH else Tier.MEDIUM)
            plain -> Answer(Phrase.PRODUCT_IS, mapOf("name" to name.spoken(classId)), Tier.HIGH)
            else -> Answer(Phrase.PRODUCT_MAYBE, mapOf("name" to name.spoken(classId)), Tier.MEDIUM)
        }
    }

    companion object {
        const val PERSON_CLASS = "person"
        private const val UNKNOWN_CLASS = "unknown"
    }
}
