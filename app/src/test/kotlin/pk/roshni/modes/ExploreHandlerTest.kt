package pk.roshni.modes

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Test
import pk.roshni.core.detect.Detection
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.recognise.Detector
import pk.roshni.recognise.DetectorMetadata
import pk.roshni.recognise.ItemName

/** Backlog P4-13, D-058. Registry T-038. A fake detector, the real rules. */
class ExploreHandlerTest {
    private val frame = RgbaFrame(4, 4, ByteArray(64))
    private val metadata =
        DetectorMetadata(
            labels = listOf("person", "chair", "cup", "???"),
            names =
                mapOf(
                    "person" to ItemName("شخص", "shakhs"),
                    "chair" to ItemName("کرسی", "kursi"),
                    "cup" to ItemName("کپ", "cup"),
                ),
            modelDigest = "",
            file = "",
            inputSize = 320,
            minScore = 0.4f,
            highScore = 0.6f,
        )

    private fun detector(vararg boxes: Detection) =
        object : Detector {
            override val metadata = this@ExploreHandlerTest.metadata

            override fun detect(frame: RgbaFrame) = boxes.toList()

            override fun close() = Unit
        }

    private fun box(
        cls: Int,
        score: Float,
        left: Float,
        right: Float,
    ) = Detection(cls, score, 0.3f, left, 0.7f, right)

    private val left = ExploreHandler.placeWords(pk.roshni.core.detect.Place.LEFT)
    private val ahead = ExploreHandler.placeWords(pk.roshni.core.detect.Place.AHEAD)
    private val right = ExploreHandler.placeWords(pk.roshni.core.detect.Place.RIGHT)

    /** Boxes in these tests are 0.4 of the frame tall and the fake metadata has no sizes, D-064. */
    private val steps = ExploreHandler.distanceWords(pk.roshni.core.detect.DistanceBand.ONE_TWO_STEPS)

    @Test
    fun allSaysItemsLeftToRightHedgingWeakOnes() =
        runTest {
            val handler =
                ExploreHandler(detector(box(2, 0.9f, 0.7f, 0.9f), box(1, 0.5f, 0.05f, 0.25f)), products = null)
            val answer = handler.answer(frame)
            assertEquals(Phrase.EXPLORE_ITEMS, answer.phrase)
            assertEquals("شاید $left $steps کرسی، $right $steps کپ", answer.args["items"])
            assertEquals(Tier.MEDIUM, answer.tier)
        }

    @Test
    fun unnamedClassesAreNeverSpoken() =
        runTest {
            val handler = ExploreHandler(detector(box(3, 0.95f, 0.4f, 0.6f)), products = null)
            assertEquals(Phrase.EXPLORE_NOTHING, handler.answer(frame).phrase)
        }

    @Test
    fun oneThirdSaysTheBestBoxThere() =
        runTest {
            val handler =
                ExploreHandler(detector(box(1, 0.8f, 0.05f, 0.25f), box(2, 0.9f, 0.7f, 0.9f)), products = null)
            handler.target = ExploreTarget.LEFT
            val answer = handler.answer(frame)
            assertEquals(Phrase.EXPLORE_ONE, answer.phrase)
            assertEquals(mapOf("place" to left, "distance" to steps, "name" to "کرسی"), answer.args)
            assertEquals(Tier.HIGH, answer.tier)
        }

    @Test
    fun anEmptyThirdSaysNothingThere() =
        runTest {
            val handler = ExploreHandler(detector(box(1, 0.8f, 0.05f, 0.25f)), products = null)
            handler.target = ExploreTarget.AHEAD
            val answer = handler.answer(frame)
            assertEquals(Phrase.EXPLORE_NOTHING_AT, answer.phrase)
            assertEquals(mapOf("place" to ahead), answer.args)
            assertEquals(Tier.LOW, answer.tier)
        }

    @Test
    fun theScreenGetsEveryBoxAndTheChosenOne() =
        runTest {
            val chair = box(1, 0.8f, 0.05f, 0.25f)
            val cup = box(2, 0.9f, 0.7f, 0.9f)
            val handler = ExploreHandler(detector(chair, cup), products = null)
            var seen: Pair<List<Detection>, Detection?>? = null
            handler.onDetections = { all, chosen -> seen = all to chosen }
            handler.target = ExploreTarget.RIGHT
            handler.answer(frame)
            assertEquals(listOf(chair, cup) to cup, seen)
        }
}
