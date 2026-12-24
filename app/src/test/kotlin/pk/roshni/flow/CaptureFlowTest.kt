package pk.roshni.flow

import android.content.Context
import android.os.Vibrator
import androidx.test.core.app.ApplicationProvider
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.currentTime
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import pk.roshni.camera.FrameSource
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.FrameQuality
import pk.roshni.core.quality.QualityProblem
import pk.roshni.core.tier.Tier
import pk.roshni.haptic.Haptics
import pk.roshni.speech.Speaker
import pk.roshni.ui.Mode

/**
 * Backlog P2-06 to P2-08. Registry T-012.
 *
 * The whole path with a fake camera, a recording speaker and the real quality
 * checks and haptics. Protects the order guidance before recognition, the cue
 * for each outcome, and that no handler means feature unavailable.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class CaptureFlowTest {
    private val context: Context = ApplicationProvider.getApplicationContext()
    private val vibrator = shadowOf(context.getSystemService(Vibrator::class.java))

    private class RecordingSpeaker : Speaker {
        override val isReady = true
        val spoken = mutableListOf<Pair<Phrase, Map<String, String>>>()

        override fun speak(
            phrase: Phrase,
            args: Map<String, String>,
        ) {
            spoken += phrase to args
        }

        override fun stop() = Unit

        override fun shutdown() = Unit
    }

    private class FixedSource(
        private val frame: RgbaFrame?,
    ) : FrameSource {
        override var frameListener: ((RgbaFrame) -> Unit)? = null

        override suspend fun capture(): RgbaFrame? = frame
    }

    private class FixedHandler(
        override val mode: Mode,
        private val answer: Answer,
    ) : ModeHandler {
        var frames = 0

        override suspend fun answer(frame: RgbaFrame): Answer {
            frames += 1
            return answer
        }
    }

    private class Events : CaptureFlow.Listener {
        val log = mutableListOf<String>()

        override fun onTrigger(mode: Mode) {
            log += "trigger $mode"
        }

        override fun onCapture(
            mode: Mode,
            delivered: Boolean,
        ) {
            log += "capture $delivered"
        }

        override fun onQuality(
            mode: Mode,
            problem: QualityProblem?,
        ) {
            log += "quality $problem"
        }

        override fun onAnswer(
            mode: Mode,
            answer: Answer,
        ) {
            log += "answer ${answer.tier}"
        }
    }

    private val size = 64

    private fun frame(fill: (Int, Int) -> Int): RgbaFrame {
        val pixels = ByteArray(size * size * 4)
        for (i in 0 until size * size) {
            val v = fill(i % size, i / size).toByte()
            pixels[i * 4] = v
            pixels[i * 4 + 1] = v
            pixels[i * 4 + 2] = v
            pixels[i * 4 + 3] = 255.toByte()
        }
        return RgbaFrame(size, size, pixels)
    }

    private val sharp = frame { x, y -> if ((x / 4 + y / 4) % 2 == 0) 20 else 200 }
    private val dark = frame { _, _ -> 5 }

    private val noteAnswer = Answer(Phrase.NOTE_IS, mapOf("amount" to "پانچ سو"), Tier.HIGH)

    private fun flow(
        source: FrameSource,
        handlers: List<ModeHandler>,
        speaker: RecordingSpeaker,
        events: Events = Events(),
        haptics: Haptics = Haptics(context),
    ) = CaptureFlow(source, FrameQuality(step = 1), speaker, haptics, handlers, events)

    @Test
    fun availableModesFollowHandlersInScreenOrder() {
        val speaker = RecordingSpeaker()
        val handlers = listOf(FixedHandler(Mode.EXPIRY, noteAnswer), FixedHandler(Mode.NOTE, noteAnswer))
        assertEquals(listOf(Mode.NOTE, Mode.EXPIRY), flow(FixedSource(sharp), handlers, speaker).availableModes)
    }

    /** Misses with the turn the pack prompt until frame [hitAt], then answers. */
    private class TurningPack(
        private val hitAt: Int,
    ) : ModeHandler {
        override val mode = Mode.EXPIRY
        var frames = 0
        val miss = Answer(Phrase.NO_DATE, emptyMap(), Tier.LOW, searchPrompt = Phrase.TURN_PACK)

        override suspend fun answer(frame: RgbaFrame): Answer {
            frames += 1
            return if (frames >=
                hitAt
            ) {
                Answer(Phrase.DATE_READS, mapOf("date" to "d", "relative" to "r"), Tier.HIGH)
            } else {
                miss
            }
        }
    }

    private class SlowMind(
        private val settlesAt: Int,
    ) : ModeHandler {
        override val mode = Mode.EXPIRY
        var frames = 0
        var presses = 0

        override fun startPress() {
            presses += 1
        }

        override suspend fun answer(frame: RgbaFrame): Answer {
            frames += 1
            return Answer(
                Phrase.DATE_READS,
                mapOf("date" to "$frames", "relative" to "r"),
                if (frames >= settlesAt) Tier.HIGH else Tier.MEDIUM,
                wantsMore = frames < settlesAt,
            )
        }
    }

    @Test
    fun aHandlerThatWantsMoreSeesMoreFramesAndOnlyTheLastAnswerIsSpoken() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = SlowMind(settlesAt = 3)
            flow(FixedSource(sharp), listOf(handler), speaker).run(Mode.EXPIRY)

            assertEquals(3, handler.frames)
            assertEquals(1, handler.presses)
            assertEquals(listOf(Phrase.DATE_READS), speaker.spoken.map { it.first })
            assertEquals("3", speaker.spoken.single().second["date"])
        }

    @Test
    fun gatheringGivesUpAndTheLastAnswerStands() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = SlowMind(settlesAt = 100)
            flow(FixedSource(sharp), listOf(handler), speaker).run(Mode.EXPIRY)

            assertEquals(9, handler.frames)
            assertEquals(listOf(Phrase.DATE_READS), speaker.spoken.map { it.first })
        }

    @Test
    fun aMissedDateAsksToTurnThePackThenSpeaksTheDateWhenItAppears() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = TurningPack(hitAt = 4)
            flow(FixedSource(sharp), listOf(handler), speaker).run(Mode.EXPIRY)

            assertEquals(4, handler.frames)
            assertEquals(listOf(Phrase.TURN_PACK, Phrase.DATE_READS), speaker.spoken.map { it.first })
            assertEquals(
                Haptics.Pattern.HIGH.timings
                    .toList(),
                vibrator.pattern.toList(),
            )
        }

    @Test
    fun theSearchGivesUpAndSpeaksTheMiss() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = TurningPack(hitAt = Int.MAX_VALUE)
            flow(FixedSource(sharp), listOf(handler), speaker).run(Mode.EXPIRY)

            assertEquals(17, handler.frames)
            assertEquals(listOf(Phrase.TURN_PACK, Phrase.NO_DATE), speaker.spoken.map { it.first })
        }

    @Test
    fun theSearchSkipsUnusableFrames() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = TurningPack(hitAt = 2)
            val frames = ArrayDeque(listOf(sharp, dark, dark, sharp))
            val source =
                object : FrameSource {
                    override var frameListener: ((RgbaFrame) -> Unit)? = null

                    override suspend fun capture(): RgbaFrame? = frames.removeFirstOrNull() ?: sharp
                }
            flow(source, listOf(handler), speaker).run(Mode.EXPIRY)

            assertEquals(2, handler.frames)
            assertEquals(Phrase.DATE_READS, speaker.spoken.last().first)
        }

    @Test
    fun goodFrameReachesHandlerAndSpeaksWithItsCue() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.NOTE, noteAnswer)
            val events = Events()
            flow(FixedSource(sharp), listOf(handler), speaker, events).run(Mode.NOTE)

            assertEquals(1, handler.frames)
            assertEquals(listOf(Phrase.NOTE_IS to mapOf("amount" to "پانچ سو")), speaker.spoken)
            assertEquals(
                Haptics.Pattern.HIGH.timings
                    .toList(),
                vibrator.pattern.toList(),
            )
            assertEquals(listOf("trigger NOTE", "capture true", "quality null", "answer HIGH"), events.log)
        }

    @Test
    fun badFrameSpeaksGuidanceAndNeverReachesHandler() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.NOTE, noteAnswer)
            val events = Events()
            flow(FixedSource(dark), listOf(handler), speaker, events).run(Mode.NOTE)

            assertEquals(0, handler.frames)
            assertEquals(listOf(Phrase.GUIDE_TOO_DARK to emptyMap<String, String>()), speaker.spoken)
            assertEquals(
                Haptics.Pattern.LOW.timings
                    .toList(),
                vibrator.pattern.toList(),
            )
            assertEquals(listOf("trigger NOTE", "capture true", "quality TOO_DARK"), events.log)
        }

    @Test
    fun noFrameSpeaksNotSure() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.NOTE, noteAnswer)
            flow(FixedSource(null), listOf(handler), speaker).run(Mode.NOTE)

            assertEquals(0, handler.frames)
            assertEquals(listOf(Phrase.NOT_SURE_TRY_AGAIN to emptyMap<String, String>()), speaker.spoken)
        }

    @Test
    fun modeWithoutHandlerSaysUnavailableWithoutCapturing() =
        runTest {
            val speaker = RecordingSpeaker()
            var captured = false
            val source =
                object : FrameSource {
                    override var frameListener: ((RgbaFrame) -> Unit)? = null

                    override suspend fun capture(): RgbaFrame? {
                        captured = true
                        return sharp
                    }
                }
            flow(source, emptyList(), speaker).run(Mode.FIND)

            assertFalse(captured)
            assertEquals(listOf(Phrase.FEATURE_UNAVAILABLE to emptyMap<String, String>()), speaker.spoken)
        }

    @Test
    fun unknownAnswerUsesLowCue() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.PRODUCT, Answer(Phrase.PRODUCT_UNKNOWN, emptyMap(), Tier.UNKNOWN))
            flow(FixedSource(sharp), listOf(handler), speaker).run(Mode.PRODUCT)

            assertEquals(
                Haptics.Pattern.LOW.timings
                    .toList(),
                vibrator.pattern.toList(),
            )
            assertNull(speaker.spoken.single().second["name"])
        }

    /** Dark until the torch is on. Records every torch change. */
    private inner class DarkRoom(
        private val hasTorch: Boolean = true,
    ) : FrameSource {
        override var frameListener: ((RgbaFrame) -> Unit)? = null
        val changes = mutableListOf<Boolean>()
        private var on = false

        override suspend fun capture(): RgbaFrame = if (on) sharp else dark

        override fun torch(on: Boolean): Boolean {
            if (!hasTorch) return false
            this.on = on
            changes += on
            return true
        }
    }

    @Test
    fun aDarkReadLightsTheTorchReadsThenTurnsItOff() =
        runTest {
            val speaker = RecordingSpeaker()
            val room = DarkRoom()
            val handler = FixedHandler(Mode.READ, Answer(Phrase.NOTE_IS, emptyMap(), Tier.HIGH))
            flow(room, listOf(handler), speaker).run(Mode.READ)

            assertEquals(1, handler.frames)
            assertEquals(listOf(true, false), room.changes)
            assertEquals(Phrase.NOTE_IS, speaker.spoken.single().first)
        }

    @Test
    fun aDarkNoteOrAPhoneWithoutTorchStillHearsItIsDark() =
        runTest {
            val noteRoom = DarkRoom()
            flow(noteRoom, listOf(FixedHandler(Mode.NOTE, noteAnswer)), RecordingSpeaker()).run(Mode.NOTE)
            assertTrue(noteRoom.changes.isEmpty())

            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.READ, noteAnswer)
            flow(DarkRoom(hasTorch = false), listOf(handler), speaker).run(Mode.READ)
            assertEquals(0, handler.frames)
            assertEquals(AimingController.guidanceFor(QualityProblem.TOO_DARK), speaker.spoken.single().first)
        }

    @Test
    fun aLongSearchBeatsEveryBeatPeriodThenPlaysTheCue() =
        runTest {
            val played = mutableListOf<String>()
            val haptics = Haptics(context).apply { onPlay = { played += it } }
            // 16 missed frames 500 ms apart keep the flow working for 8 s of test time.
            flow(FixedSource(sharp), listOf(TurningPack(hitAt = 99)), RecordingSpeaker(), haptics = haptics)
                .run(Mode.EXPIRY)

            // Test time also runs on while the recogniser works on its own thread, so this is a floor.
            val beats = (16 * 500L) / Haptics.BEAT_PERIOD_MS
            assertEquals("CAPTURE", played.first())
            assertEquals("LOW", played.last())
            val middle = played.drop(1).dropLast(1)
            assertTrue(middle.all { it == "BEAT" })
            assertTrue(middle.size >= beats)
        }

    @Test
    fun aQuickAnswerHasNoBeatAndNeverCancelsBeforeTheCue() =
        runTest {
            val played = mutableListOf<String>()
            val haptics = Haptics(context).apply { onPlay = { played += it } }
            flow(FixedSource(sharp), listOf(FixedHandler(Mode.NOTE, noteAnswer)), RecordingSpeaker(), haptics = haptics)
                .run(Mode.NOTE)

            assertEquals(listOf("CAPTURE", "HIGH"), played)
            assertFalse(vibrator.isCancelled)
        }

    @Test
    @OptIn(ExperimentalCoroutinesApi::class)
    fun theHeartbeatStopsEvenWhenTheHandlerFails() =
        runTest {
            val played = mutableListOf<String>()
            val haptics = Haptics(context).apply { onPlay = { played += it } }
            val handler =
                object : ModeHandler {
                    override val mode = Mode.NOTE

                    override suspend fun answer(frame: RgbaFrame): Answer = error("recogniser failed")
                }
            val failure =
                runCatching {
                    flow(FixedSource(sharp), listOf(handler), RecordingSpeaker(), haptics = haptics).run(Mode.NOTE)
                }
            // D-077. A failing recogniser is caught, so the app stays open and asks for another try.
            assertTrue(failure.isSuccess)
            assertEquals("LOW", played.last())
            val afterFailure = played.size
            testScheduler.advanceTimeBy(10 * Haptics.BEAT_PERIOD_MS)
            assertEquals(afterFailure, played.size)
            assertEquals("CAPTURE", played.first())
        }

    @Test
    @OptIn(ExperimentalCoroutinesApi::class)
    fun aQuickAnswerWaitsForTheCaptureTickToFinish() =
        runTest {
            val started = currentTime
            flow(FixedSource(dark), listOf(FixedHandler(Mode.NOTE, noteAnswer)), RecordingSpeaker()).run(Mode.NOTE)
            assertTrue(currentTime - started >= 299)
        }

    /** D-096. A compact blown spot in the middle of a textured surface. */
    private val shine =
        frame { x, y ->
            val (dx, dy) = x - size / 2 to y - size / 2
            when {
                dx * dx + dy * dy <= 64 -> 255
                (x / 4 + y / 4) % 2 == 0 -> 60
                else -> 160
            }
        }

    @Test
    fun glareWithAGoodAnswerSpeaksTheAnswer() =
        runTest {
            val speaker = RecordingSpeaker()
            val handler = FixedHandler(Mode.NOTE, noteAnswer)
            flow(FixedSource(shine), listOf(handler), speaker).run(Mode.NOTE)
            assertEquals(1, handler.frames)
            assertEquals(listOf(Phrase.NOTE_IS), speaker.spoken.map { it.first })
        }

    @Test
    fun glareWithAFailedAnswerSpeaksTheShineGuide() =
        runTest {
            val speaker = RecordingSpeaker()
            val unsure = Answer(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), Tier.LOW)
            flow(FixedSource(shine), listOf(FixedHandler(Mode.NOTE, unsure)), speaker).run(Mode.NOTE)
            assertEquals(listOf(Phrase.GUIDE_GLARE), speaker.spoken.map { it.first })
        }

    @Test
    fun glareWarningOffSpeaksTheFailedAnswer() =
        runTest {
            val speaker = RecordingSpeaker()
            val unsure = Answer(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), Tier.LOW)
            val capture = flow(FixedSource(shine), listOf(FixedHandler(Mode.NOTE, unsure)), speaker)
            capture.glareWarning = false
            capture.run(Mode.NOTE)
            assertEquals(listOf(Phrase.NOT_SURE_TRY_AGAIN), speaker.spoken.map { it.first })
        }
}
