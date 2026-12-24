package pk.roshni.recognise

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.modes.NoteHandler

/**
 * Backlog P3-06 and P3-07. Registry T-021.
 *
 * Fake recogniser with a fixed answer. Protects the two tier rule for currency, the
 * threshold coming from the model's own metadata, the class id parsing, and the
 * calibrated softmax.
 */
class NoteHandlerTest {
    private val frame = RgbaFrame(2, 2, ByteArray(16))

    private class FixedRecogniser(
        private val scores: FloatArray,
        threshold: Double,
        classes: List<String> = listOf("pkr_500", "pkr_5000"),
        high: Double? = null,
    ) : Recogniser {
        override val metadata =
            ModelMetadata(
                classes,
                "digest",
                temperature = 1.0,
                threshold = threshold,
                source = "test",
                file = "test.tflite",
                highThreshold = high,
            )

        override fun recognise(frame: RgbaFrame) = Recognition(scores, scores.indices.maxByOrNull { scores[it] } ?: 0)

        override fun close() = Unit
    }

    @Test
    fun confidentAnswerSpeaksTheDenominationInWords() =
        runTest {
            val answer = NoteHandler(FixedRecogniser(floatArrayOf(0.05f, 0.95f), threshold = 0.9)).answer(frame)
            assertEquals(Phrase.NOTE_IS, answer.phrase)
            assertEquals(Tier.HIGH, answer.tier)
            assertEquals("پانچ ہزار", answer.args["amount"])
        }

    @Test
    fun belowThresholdIsNotSureWithNoDenomination() =
        runTest {
            val answer = NoteHandler(FixedRecogniser(floatArrayOf(0.15f, 0.85f), threshold = 0.9)).answer(frame)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
            assertEquals(emptyMap<String, String>(), answer.args)
        }

    @Test
    fun unparseableClassIsNotSureEvenWhenConfident() =
        runTest {
            val recogniser =
                FixedRecogniser(floatArrayOf(0.01f, 0.99f), threshold = 0.5, classes = listOf("pkr_500", "unknown"))
            val answer = NoteHandler(recogniser).answer(frame)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, answer.phrase)
        }

    @Test
    fun theHighCutIsTheOneThatSpeaksAValue() =
        runTest {
            val between = FixedRecogniser(floatArrayOf(0.1f, 0.9f), threshold = 0.85, high = 0.92)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, NoteHandler(between).answer(frame).phrase)
            val above = FixedRecogniser(floatArrayOf(0.05f, 0.95f), threshold = 0.85, high = 0.92)
            assertEquals(Phrase.NOTE_IS, NoteHandler(above).answer(frame).phrase)
            assertEquals(0.85, NoteHandler(FixedRecogniser(floatArrayOf(1f, 0f), threshold = 0.85)).threshold, 1e-9)
        }

    @Test
    fun denominationParsing() {
        assertEquals(500, NoteHandler.denomination("pkr_500"))
        assertEquals(5000, NoteHandler.denomination("pkr_5000"))
        assertNull(NoteHandler.denomination("500"))
        assertNull(NoteHandler.denomination("pkr_"))
        assertNull(NoteHandler.denomination("pkr_abc"))
        assertNull(NoteHandler.denomination("pkr_0"))
        assertNull(NoteHandler.denomination("pkr_50000"))
    }

    @Test
    fun sideSuffixIsReadAndNeverSpoken() {
        assertEquals(500, NoteHandler.denomination("pkr_500_front"))
        assertEquals(5000, NoteHandler.denomination("pkr_5000_back"))
        assertNull(NoteHandler.denomination("pkr_500_side"))
        assertNull(NoteHandler.denomination("pkr_500_front_old"))
    }

    @Test
    fun sideClassesSpeakTheValueOnly() =
        runTest {
            val classes = listOf("pkr_500_back", "pkr_500_front", "pkr_1000_front")
            val recogniser = FixedRecogniser(floatArrayOf(0.96f, 0.03f, 0.01f), threshold = 0.9, classes = classes)
            val answer = NoteHandler(recogniser).answer(frame)
            assertEquals(Phrase.NOTE_IS, answer.phrase)
            assertEquals(mapOf("amount" to "پانچ سو"), answer.args)
        }

    @Test
    fun splitBetweenTwoSidesStaysBelowTheCalibratedThreshold() =
        runTest {
            val classes = listOf("pkr_500_back", "pkr_500_front")
            val recogniser = FixedRecogniser(floatArrayOf(0.5f, 0.5f), threshold = 0.9, classes = classes)
            assertEquals(Tier.LOW, NoteHandler(recogniser).answer(frame).tier)
        }

    @Test
    fun softmaxWithTemperature() {
        val plain = Calibrated.softmax(floatArrayOf(2f, 0f), temperature = 1f)
        val cooled = Calibrated.softmax(floatArrayOf(2f, 0f), temperature = 2f)
        assertEquals(1f, plain.sum(), 1e-5f)
        assertEquals(1f, cooled.sum(), 1e-5f)
        assertEquals(true, plain[0] > cooled[0])
        assertEquals(0.5f, Calibrated.softmax(floatArrayOf(3f, 3f), 1f)[0], 1e-5f)
    }
}
