package pk.roshni.testing

import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.QualityProblem
import pk.roshni.core.tier.HapticCue
import pk.roshni.core.tier.Tier
import pk.roshni.flow.Answer
import pk.roshni.ui.Mode
import java.io.File

/** D-068. Testing mode keeps one row and one photo per capture, and counts how sure it was. */
@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class TestRecorderTest {
    @get:Rule
    val folder = TemporaryFolder()

    private val frame = RgbaFrame(4, 2, ByteArray(4 * 2 * 4) { 100 })

    private fun capture(
        recorder: TestRecorder,
        tier: Tier?,
        cue: HapticCue,
        problem: QualityProblem? = null,
    ) {
        recorder.onTrigger(Mode.PRODUCT)
        recorder.onFrame(Mode.PRODUCT, frame)
        recorder.onQuality(Mode.PRODUCT, problem)
        recorder.model("everyday: cup 0.910, plate_or_bowl 0.050")
        if (tier != null) recorder.onAnswer(Mode.PRODUCT, Answer(Phrase.PRODUCT_IS, mapOf("name" to "cup, blue"), tier))
        recorder.onOutcome(Mode.PRODUCT, Phrase.PRODUCT_IS, cue)
    }

    @Test
    fun offRecordsNothing() =
        runTest {
            val recorder = TestRecorder(folder.root, TestScope(StandardTestDispatcher(testScheduler)))
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            advanceUntilIdle()
            assertEquals(0, recorder.captures)
            assertTrue(recorder.files().isEmpty())
            assertNull(recorder.statusLine())
        }

    /** D-078. Study mode files one participant's rows, actions and screen pictures together. */
    @Test
    fun aParticipantGetsTheirOwnFolderActionLogAndTimings() =
        runTest {
            val dispatcher = StandardTestDispatcher(testScheduler)
            val scope = TestScope(dispatcher)
            var now = 1_000L
            val shots = mutableListOf<File>()
            val recorder =
                TestRecorder(folder.root, scope, clock = { now }, io = dispatcher, overlay = { shots += it })
            recorder.enabled = true
            recorder.participant = 3
            recorder.action("tap", "Capture, twice")
            recorder.onTrigger(Mode.PRODUCT)
            now += 400
            recorder.onFrame(Mode.PRODUCT, frame)
            recorder.onQuality(Mode.PRODUCT, null)
            now += 250
            recorder.onAnswer(Mode.PRODUCT, Answer(Phrase.PRODUCT_IS, mapOf("name" to "cup"), Tier.HIGH))
            recorder.onSaid(Mode.PRODUCT, Phrase.PRODUCT_IS, mapOf("name" to "cup"))
            now += 50
            recorder.onOutcome(Mode.PRODUCT, Phrase.PRODUCT_IS, HapticCue.HIGH)
            scope.advanceUntilIdle()

            val root = File(folder.root, "P03")
            val row = CaptureImage.parse(File(root, TestRecorder.CSV).readText())[1]
            val cells = listOf("participant", "press_to_frame_ms", "recognise_ms", "press_to_answer_ms")
            assertEquals(listOf("P03", "400", "250", "700"), cells.map { row[TestRecorder.HEADER.indexOf(it)] })
            assertTrue(row[TestRecorder.HEADER.indexOf("said_text")].contains("cup"))
            val actions = CaptureImage.parse(File(root, TestRecorder.ACTIONS).readText())
            assertEquals(TestRecorder.ACTION_HEADER, actions[0])
            assertEquals(listOf("tap", "Capture, twice"), actions[1].takeLast(2))
            assertEquals(1, shots.size)
            assertTrue(shots.single().path.contains("P03"))

            recorder.participant = 4
            assertEquals(0, recorder.captures)
            recorder.participant = 3
            assertEquals(1, recorder.captures)
        }

    @Test
    fun onKeepsARowAPhotoAndTheCounts() =
        runTest {
            val dispatcher = StandardTestDispatcher(testScheduler)
            val scope = TestScope(dispatcher)
            val recorder =
                TestRecorder(folder.root, scope, io = dispatcher).apply {
                    enabled = true
                    participant = 1
                }
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            capture(recorder, Tier.MEDIUM, HapticCue.MEDIUM)
            capture(recorder, Tier.LOW, HapticCue.LOW)
            capture(recorder, null, HapticCue.LOW, QualityProblem.BLUR)
            scope.advanceUntilIdle()

            assertEquals(listOf(4, 1, 1, 1, 1), with(recorder) { listOf(captures, sure, maybe, notSure, retake) })
            val lines = recorder.files().first().readLines()
            assertEquals(TestRecorder.HEADER.joinToString(","), lines[0])
            assertEquals(5, lines.size)
            assertTrue(
                lines[1].contains("SURE") && lines[1].contains("\"name=cup, blue\"") && lines[1].contains("cup 0.910"),
            )
            assertTrue(lines[4].contains("BLUR") && lines[4].contains("RETAKE"))
            assertEquals(4, recorder.files().count { it.extension == "jpg" })
            assertTrue(recorder.statusLine()!!.startsWith("TESTING · capture 4"))
            val again = TestRecorder(folder.root, scope, io = dispatcher).apply { participant = 1 }
            assertEquals(listOf(4, 1, 1, 1, 1), with(again) { listOf(captures, sure, maybe, notSure, retake) })
            recorder.clear()
            assertTrue(recorder.files().isEmpty())
            assertEquals(0, recorder.captures)
        }

    /** D-091. Participant 0 is the team trying the app. Nothing is kept. */
    @Test
    fun noParticipantKeepsNothing() =
        runTest {
            val dispatcher = StandardTestDispatcher(testScheduler)
            val scope = TestScope(dispatcher)
            val recorder = TestRecorder(folder.root, scope, io = dispatcher).apply { enabled = true }
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            recorder.action("tap", "Capture")
            scope.advanceUntilIdle()
            assertEquals(0, recorder.captures)
            assertTrue(recorder.files().isEmpty())
            assertEquals("TESTING · no participant · nothing is saved", recorder.statusLine())
        }

    /** D-088 and D-090. A cancel keeps its row, and every row has the extra columns. */
    @Test
    fun aCancelKeepsItsRowAndRowsCarryTheNewColumns() =
        runTest {
            val dispatcher = StandardTestDispatcher(testScheduler)
            val scope = TestScope(dispatcher)
            val recorder =
                TestRecorder(folder.root, scope, io = dispatcher).apply {
                    enabled = true
                    participant = 2
                }
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            recorder.onTrigger(Mode.PRODUCT)
            recorder.onFrame(Mode.PRODUCT, frame)
            recorder.cancelled()
            recorder.cancelled()
            scope.advanceUntilIdle()

            assertEquals(2, recorder.captures)
            assertEquals(1, recorder.cancelled)
            val rows = CaptureImage.parse(File(folder.root, "P02/${TestRecorder.CSV}").readText())
            val at = { name: String -> TestRecorder.HEADER.indexOf(name) }
            assertEquals(TestRecorder.HEADER.size, rows[1].size)
            assertEquals("HIGH", rows[1][at("cue")])
            assertEquals("4", rows[1][at("frame_w")])
            assertEquals("100.0000", rows[1][at("mean_luma")])
            assertEquals("", rows[1][at("correct")])
            assertEquals("CANCELLED", rows[2][at("kind")])
            assertEquals("CANCELLED", rows[2][at("phrase")])
            val again = TestRecorder(folder.root, scope, io = dispatcher).apply { participant = 2 }
            assertEquals(1, again.cancelled)
        }

    /** D-092. The folder is removed during a session. The next capture makes it again. */
    @Test
    fun aRemovedFolderComesBack() =
        runTest {
            val dispatcher = StandardTestDispatcher(testScheduler)
            val scope = TestScope(dispatcher)
            var now = 1_000L
            val recorder =
                TestRecorder(folder.root, scope, clock = { now }, io = dispatcher).apply {
                    enabled = true
                    participant = 5
                }
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            scope.advanceUntilIdle()
            assertTrue(folder.root.deleteRecursively())
            now += 5_000L
            capture(recorder, Tier.HIGH, HapticCue.HIGH)
            scope.advanceUntilIdle()

            assertEquals(1, recorder.captures)
            val lines = File(folder.root, "P05/${TestRecorder.CSV}").readLines()
            assertEquals(2, lines.size)
            assertEquals(1, File(folder.root, "P05/images").list()?.size)
        }
}
