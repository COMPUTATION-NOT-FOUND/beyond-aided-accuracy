package pk.roshni.modes

import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import pk.roshni.core.detect.Detection
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.core.urdu.UrduWords
import pk.roshni.recognise.Detector
import pk.roshni.recognise.DetectorMetadata
import pk.roshni.recognise.ModelMetadata
import pk.roshni.recognise.Recogniser
import pk.roshni.recognise.Recognition

/** D-073. Several notes in one photo, with a fake finder and a fake classifier. */
class NoteFinderTest {
    private val frame = RgbaFrame(10, 10, ByteArray(400))

    /** Answers class index then score, one pair per call, in order. */
    private class Scripted(
        vararg answers: Pair<Int, Float>,
    ) : Recogniser {
        private val queue = ArrayDeque(answers.toList())
        var calls = 0

        override val metadata =
            ModelMetadata(
                listOf("pkr_100_front", "pkr_500_back", "pkr_5000_front"),
                "digest",
                temperature = 1.0,
                threshold = 0.85,
                source = "test",
                file = "test.tflite",
                highThreshold = 0.92,
            )

        override fun recognise(frame: RgbaFrame): Recognition {
            calls += 1
            val (index, score) = queue.removeFirst()
            val scores = FloatArray(3) { (1f - score) / 2f }
            scores[index] = score
            return Recognition(scores, index)
        }

        override fun close() = Unit
    }

    private fun finder(vararg boxes: Detection) =
        object : Detector {
            override val metadata =
                DetectorMetadata(
                    labels = listOf("note"),
                    names = emptyMap(),
                    modelDigest = "digest",
                    file = "test.tflite",
                    inputSize = 320,
                    minScore = 0.4f,
                    highScore = 0.6f,
                )

            override fun detect(frame: RgbaFrame) = boxes.toList()

            override fun close() = Unit
        }

    private fun box(
        left: Float,
        right: Float,
        score: Float = 0.8f,
    ) = Detection(0, score, 0.2f, left, 0.8f, right)

    private val leftNote = box(0.05f, 0.45f)
    private val rightNote = box(0.55f, 0.95f)

    @Test
    fun halvesSureOfDifferentValuesAskForOneNoteAtATime() =
        runTest {
            // D-086. The whole frame is unsure, one half reads 100 and another 500.
            val notes = Scripted(0 to 0.5f, 0 to 0.99f, 1 to 0.99f, 0 to 0.5f, 0 to 0.5f)
            val answer = NoteHandler(notes).answer(frame)
            assertEquals(Phrase.NOTES_SEVERAL, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
            assertEquals(5, notes.calls)
        }

    @Test
    fun oneSureHalfAsksForOneNoteOnly() =
        runTest {
            val notes = Scripted(0 to 0.5f, 0 to 0.99f, 0 to 0.5f, 0 to 0.5f, 0 to 0.5f)
            assertEquals(Phrase.NOTE_ONE_ONLY, NoteHandler(notes).answer(frame).phrase)
        }

    @Test
    fun noSureHalfStaysNotSure() =
        runTest {
            val notes = Scripted(0 to 0.5f, 0 to 0.5f, 0 to 0.5f, 0 to 0.5f, 0 to 0.5f)
            assertEquals(Phrase.NOT_SURE_TRY_AGAIN, NoteHandler(notes).answer(frame).phrase)
        }

    @Test
    fun noFinderReadsTheWholeFrame() =
        runTest {
            assertEquals(Phrase.NOTE_IS, NoteHandler(Scripted(1 to 0.99f)).answer(frame).phrase)
        }

    @Test
    fun oneBoxReadsItsCropOnce() =
        runTest {
            val notes = Scripted(1 to 0.99f)
            val answer = NoteHandler(notes, finder(leftNote)).answer(frame)
            assertEquals(Phrase.NOTE_IS, answer.phrase)
            assertEquals(1, notes.calls)
        }

    @Test
    fun aWeakSecondBoxDoesNotCount() =
        runTest {
            val answer = NoteHandler(Scripted(1 to 0.99f), finder(leftNote, box(0.5f, 0.9f, 0.3f))).answer(frame)
            assertEquals(Phrase.NOTE_IS, answer.phrase)
        }

    @Test
    fun allSureSaysEachValueLeftToRightThenTheTotal() =
        runTest {
            val notes = Scripted(1 to 0.99f, 0 to 0.97f)
            val answer = NoteHandler(notes, finder(rightNote, leftNote)).answer(frame)
            assertEquals(Phrase.NOTES_TOTAL, answer.phrase)
            assertEquals(Tier.HIGH, answer.tier)
            assertEquals(UrduWords.number(2), answer.args["count"])
            assertEquals("${UrduWords.number(500)}، ${UrduWords.number(100)}", answer.args["amounts"])
            assertEquals(UrduWords.number(600), answer.args["total"])
        }

    @Test
    fun aTotalAboveNineThousandIsSaid() =
        runTest {
            val notes = Scripted(2 to 0.99f, 2 to 0.99f, 2 to 0.99f)
            val third = box(0.46f, 0.54f)
            val answer = NoteHandler(notes, finder(leftNote, third, rightNote)).answer(frame)
            assertEquals(UrduWords.number(15000), answer.args["total"])
        }

    @Test
    fun oneUnsureNoteMeansNoTotal() =
        runTest {
            val notes = Scripted(1 to 0.99f, 0 to 0.80f)
            val answer = NoteHandler(notes, finder(leftNote, rightNote)).answer(frame)
            assertEquals(Phrase.NOTES_SOME, answer.phrase)
            assertEquals(Tier.MEDIUM, answer.tier)
            assertEquals(UrduWords.number(500), answer.args["amounts"])
            assertEquals(UrduWords.number(1), answer.args["count"])
            assertFalse("total" in answer.args)
        }

    @Test
    fun noneSureAsksToSpreadThem() =
        runTest {
            val notes = Scripted(1 to 0.5f, 0 to 0.6f)
            val answer = NoteHandler(notes, finder(leftNote, rightNote)).answer(frame)
            assertEquals(Phrase.NOTES_SPREAD, answer.phrase)
            assertEquals(Tier.LOW, answer.tier)
        }

    @Test
    fun heavilyOverlappingBoxesNeverReachTheClassifier() =
        runTest {
            val notes = Scripted()
            val answer = NoteHandler(notes, finder(box(0.1f, 0.6f), box(0.2f, 0.7f))).answer(frame)
            assertEquals(Phrase.NOTES_SPREAD, answer.phrase)
            assertEquals(0, notes.calls)
        }

    @Test
    fun boxesThatOnlyTouchAreNotAJumble() {
        assertFalse(NoteHandler.jumbled(listOf(box(0.1f, 0.5f), box(0.45f, 0.9f))))
        assertTrue(NoteHandler.jumbled(listOf(box(0.1f, 0.5f), box(0.2f, 0.6f))))
    }

    @Test
    fun aSmallBoxInsideALargeOneIsAJumble() {
        val small = Detection(0, 0.8f, 0.4f, 0.2f, 0.6f, 0.4f)
        assertTrue(NoteHandler.jumbled(listOf(box(0.1f, 0.9f), small)))
    }

    @Test
    fun touchingBoxesWithOneValueAreBothUnsure() =
        runTest {
            val notes = Scripted(1 to 0.99f, 1 to 0.99f)
            val answer = NoteHandler(notes, finder(box(0.1f, 0.5f), box(0.4f, 0.9f))).answer(frame)
            assertEquals(Phrase.NOTES_SPREAD, answer.phrase)
        }

    @Test
    fun separateNotesOfOneValueStillGiveATotal() =
        runTest {
            val notes = Scripted(1 to 0.99f, 1 to 0.99f)
            val answer = NoteHandler(notes, finder(leftNote, rightNote)).answer(frame)
            assertEquals(Phrase.NOTES_TOTAL, answer.phrase)
            assertEquals(UrduWords.number(1000), answer.args["total"])
        }

    /** D-095. A landscape note, 0.8 by 0.35 of a square frame, cut in two by a finger. */
    private val fingerLeft = Detection(0, 0.8f, 0.35f, 0.1f, 0.7f, 0.48f)
    private val fingerRight = Detection(0, 0.7f, 0.36f, 0.52f, 0.7f, 0.9f)

    @Test
    fun aNoteSplitByAFingerIsOneNote() =
        runTest {
            val notes = Scripted(1 to 0.99f)
            val answer = NoteHandler(notes, finder(fingerLeft, fingerRight)).answer(frame)
            assertEquals(Phrase.NOTE_IS, answer.phrase)
            assertEquals(UrduWords.number(500), answer.args["amount"])
            assertEquals(1, notes.calls)
        }

    @Test
    fun twoLandscapeNotesSideBySideStayTwo() =
        runTest {
            val a = Detection(0, 0.8f, 0.4f, 0.05f, 0.58f, 0.45f)
            val b = Detection(0, 0.8f, 0.4f, 0.5f, 0.58f, 0.9f)
            val notes = Scripted(1 to 0.99f, 0 to 0.99f)
            assertEquals(Phrase.NOTES_TOTAL, NoteHandler(notes, finder(a, b)).answer(frame).phrase)
        }

    @Test
    fun aMergeNeedsANoteShapeAndANarrowGap() {
        assertEquals(1, NoteHandler.mergeSplit(listOf(fingerLeft, fingerRight), 1f).size)
        // A wide frame stretches the union past a note's shape.
        assertEquals(2, NoteHandler.mergeSplit(listOf(fingerLeft, fingerRight), 2f).size)
        // A portrait note cut across, top and bottom.
        val top = Detection(0, 0.8f, 0.1f, 0.3f, 0.48f, 0.65f)
        val bottom = Detection(0, 0.8f, 0.52f, 0.3f, 0.9f, 0.65f)
        assertEquals(1, NoteHandler.mergeSplit(listOf(top, bottom), 1f).size)
        assertEquals(2, NoteHandler.mergeSplit(listOf(leftNote, rightNote), 1f).size)
    }

    @Test
    fun oneBoxWithHalvesOfTwoValuesIsNeverSeveral() =
        runTest {
            // Crop and whole frame unsure, then the left half reads 100 and the right 500.
            val notes = Scripted(0 to 0.5f, 0 to 0.5f, 0 to 0.99f, 1 to 0.99f, 0 to 0.5f, 0 to 0.5f)
            val answer = NoteHandler(notes, finder(leftNote)).answer(frame)
            assertEquals(Phrase.NOTE_ONE_ONLY, answer.phrase)
            assertEquals(6, notes.calls)
        }

    @Test
    fun severalNeedsOppositeHalves() {
        assertEquals(Phrase.NOTES_SEVERAL, NoteHandler.halvesPhrase(listOf(100, 500, null, null), false))
        assertEquals(Phrase.NOTES_SEVERAL, NoteHandler.halvesPhrase(listOf(null, null, 100, 500), false))
        assertEquals(Phrase.NOTE_ONE_ONLY, NoteHandler.halvesPhrase(listOf(100, null, null, 500), false))
        assertEquals(Phrase.NOTE_ONE_ONLY, NoteHandler.halvesPhrase(listOf(100, 500, null, null), true))
        assertEquals(Phrase.NOT_SURE_TRY_AGAIN, NoteHandler.halvesPhrase(listOf(null, null, null, null), true))
    }

    @Test
    fun twinsDoNotTouchOtherAmounts() {
        val boxes = listOf(box(0.1f, 0.4f), box(0.35f, 0.6f), box(0.7f, 0.9f))
        assertEquals(listOf(null, null, 500), NoteHandler.withoutTwins(boxes, listOf(100, 100, 500)))
    }

    @Test
    fun everyAnswerFillsItsPhrase() {
        for (amounts in listOf(listOf(500, 100), listOf(500, null), listOf<Int?>(null, null))) {
            val answer = NoteHandler.several(amounts)
            assertTrue(answer.phrase.render(answer.args).isNotBlank())
        }
    }
}
