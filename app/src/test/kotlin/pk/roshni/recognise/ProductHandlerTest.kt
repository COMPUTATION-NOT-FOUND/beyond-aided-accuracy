package pk.roshni.recognise

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.modes.ProductHandler

/**
 * Backlog P4-05 and P9-01. Registry T-031.
 *
 * Fake recognisers with fixed answers. Protects the reject threshold from each model's
 * metadata, the hedge when no high threshold is measured, the hand over from the
 * branded model to the everyday one, the rule that an unnamed class is never spoken,
 * and the person phrase.
 */
class ProductHandlerTest {
    private val frame = RgbaFrame(2, 2, ByteArray(16))
    private val cup = ItemName("کپ", "cup")
    private val olpers = ItemName("اولپرز دودھ", "olpers doodh")

    private class Fixed(
        classes: List<String>,
        private val top: Int,
        private val score: Float,
        threshold: Double = 0.6,
        high: Double? = null,
        names: Map<String, ItemName> = emptyMap(),
    ) : Recogniser {
        var calls = 0

        override val metadata =
            ModelMetadata(classes, "d", 1.0, threshold, "test", "t.tflite", names, high)

        override fun recognise(frame: RgbaFrame): Recognition {
            calls++
            val scores = FloatArray(metadata.classes.size) { (1f - score) / (metadata.classes.size - 1) }
            scores[top] = score
            return Recognition(scores, top)
        }

        override fun close() = Unit
    }

    private fun everyday(
        top: Int,
        score: Float,
        high: Double? = null,
    ) = Fixed(listOf("cup", "person", "unnamed"), top, score, high = high, names = mapOf("cup" to cup, "person" to cup))

    @Test
    fun aboveHighSpeaksTheNamePlainly() =
        runTest {
            val answer = ProductHandler(null, everyday(0, 0.95f, high = 0.9)).answer(frame)
            assertEquals(Phrase.PRODUCT_IS, answer.phrase)
            assertEquals(mapOf("name" to "کپ"), answer.args)
            assertEquals(Tier.HIGH, answer.tier)
        }

    @Test
    fun acceptedButBelowHighIsHedged() =
        runTest {
            val answer = ProductHandler(null, everyday(0, 0.8f, high = 0.9)).answer(frame)
            assertEquals(Phrase.PRODUCT_MAYBE, answer.phrase)
            assertEquals(Tier.MEDIUM, answer.tier)
        }

    @Test
    fun withoutAMeasuredHighEveryAcceptedAnswerIsHedged() =
        runTest {
            val answer = ProductHandler(null, everyday(0, 0.99f)).answer(frame)
            assertEquals(Phrase.PRODUCT_MAYBE, answer.phrase)
        }

    @Test
    fun belowTheRejectThresholdIsUnknown() =
        runTest {
            val answer = ProductHandler(null, everyday(0, 0.5f)).answer(frame)
            assertEquals(Phrase.PRODUCT_UNKNOWN, answer.phrase)
            assertEquals(Tier.UNKNOWN, answer.tier)
            assertEquals(emptyMap<String, String>(), answer.args)
        }

    @Test
    fun aClassWithNoUrduNameIsNeverSpoken() =
        runTest {
            val answer = ProductHandler(null, everyday(2, 0.99f, high = 0.5)).answer(frame)
            assertEquals(Phrase.PRODUCT_UNKNOWN, answer.phrase)
        }

    @Test
    fun brandedAnswerWinsAndTheEverydayModelIsNotAsked() =
        runTest {
            val branded =
                Fixed(
                    listOf("olpers_milk", "unknown"),
                    0,
                    0.97f,
                    high = 0.95,
                    names =
                        mapOf(
                            "olpers_milk" to olpers,
                        ),
                )
            val fallback = everyday(0, 0.99f, high = 0.9)
            val answer = ProductHandler(branded, fallback).answer(frame)
            assertEquals(mapOf("name" to "اولپرز دودھ"), answer.args)
            assertEquals(0, fallback.calls)
        }

    @Test
    fun brandedRejectionHandsOverToTheEverydayModel() =
        runTest {
            val branded = Fixed(listOf("olpers_milk", "unknown"), 0, 0.3f, names = mapOf("olpers_milk" to olpers))
            val answer = ProductHandler(branded, everyday(0, 0.95f, high = 0.9)).answer(frame)
            assertEquals(mapOf("name" to "کپ"), answer.args)
        }

    @Test
    fun brandedUnknownClassHandsOverToo() =
        runTest {
            val branded = Fixed(listOf("olpers_milk", "unknown"), 1, 0.99f, names = mapOf("olpers_milk" to olpers))
            val answer = ProductHandler(branded, everyday(0, 0.95f, high = 0.9)).answer(frame)
            assertEquals(Phrase.PRODUCT_IS, answer.phrase)
        }

    @Test
    fun personSpeaksTheShortNoteOnly() =
        runTest {
            val answer = ProductHandler(null, everyday(1, 0.95f, high = 0.9)).answer(frame)
            assertEquals(Phrase.PERSON_AHEAD, answer.phrase)
            assertEquals(emptyMap<String, String>(), answer.args)
        }

    @Test
    fun needsAtLeastOneRecogniser() {
        assertThrows(IllegalArgumentException::class.java) { ProductHandler(null, null) }
    }
}
