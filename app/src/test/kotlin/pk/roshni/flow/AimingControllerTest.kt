package pk.roshni.flow

import android.content.Context
import android.os.Vibrator
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import pk.roshni.camera.FrameSource
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.FrameQuality
import pk.roshni.haptic.Haptics
import pk.roshni.speech.Speaker

/**
 * Backlog P8-03. Registry T-025.
 *
 * A fake frame stream, the real quality checks, real haptics through the shadow
 * vibrator, and a recording speaker. Ticks on usable frames, one guidance phrase
 * on the change, nothing while paused, listener dropped on stop.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class AimingControllerTest {
    private val context: Context = ApplicationProvider.getApplicationContext()
    private val vibrator = shadowOf(context.getSystemService(Vibrator::class.java))

    private class Stream : FrameSource {
        override var frameListener: ((RgbaFrame) -> Unit)? = null

        override suspend fun capture(): RgbaFrame? = null

        fun push(frame: RgbaFrame) = frameListener?.invoke(frame)
    }

    private class RecordingSpeaker : Speaker {
        override val isReady = true
        override var isSpeaking = false
        val spoken = mutableListOf<Phrase>()

        override fun speak(
            phrase: Phrase,
            args: Map<String, String>,
        ) {
            spoken += phrase
        }

        override fun stop() = Unit

        override fun shutdown() = Unit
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

    private fun setUp(ticks: Boolean = true): Triple<Stream, RecordingSpeaker, AimingController> {
        val stream = Stream()
        val speaker = RecordingSpeaker()
        var now = 0L
        val controller =
            AimingController(stream, FrameQuality(step = 1), speaker, Haptics(context), ticks = ticks) {
                now.also {
                    now +=
                        200
                }
            }
        return Triple(stream, speaker, controller)
    }

    @Test
    fun ticksOnUsableFramesAndSpeaksOnceWhenTheyGoDark() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        assertEquals(
            Haptics.Pattern.AIM.timings
                .toList(),
            vibrator.pattern.toList(),
        )
        repeat(3) { stream.push(dark) }
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK), speaker.spoken)
        repeat(3) { stream.push(dark) }
        assertEquals(1, speaker.spoken.size)
    }

    @Test
    fun ticksAreOffUnlessAskedForButGuidanceStays() {
        val stream = Stream()
        val speaker = RecordingSpeaker()
        var now = 0L
        val controller =
            AimingController(stream, FrameQuality(step = 1), speaker, Haptics(context)) {
                now.also { now += 200 }
            }
        controller.start()
        repeat(6) { stream.push(sharp) }
        assertNull(vibrator.pattern)
        repeat(3) { stream.push(dark) }
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK), speaker.spoken)
    }

    @Test
    fun guidanceWaitsUntilSpeechEnds() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        speaker.isSpeaking = true
        repeat(4) { stream.push(dark) }
        assertEquals(0, speaker.spoken.size)
        speaker.isSpeaking = false
        // D-084. Three quiet seconds follow the speech, 14 frames at 200 ms each.
        repeat(14) { stream.push(dark) }
        assertEquals(0, speaker.spoken.size)
        repeat(2) { stream.push(dark) }
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK), speaker.spoken)
    }

    @Test
    fun aCaptureIsFollowedByARestAndASteadyProblemIsNotSaidAgain() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        controller.pause()
        controller.resume(afterCapture = true)
        repeat(80) { stream.push(dark) }
        assertEquals(0, speaker.spoken.size)
        repeat(3) { stream.push(sharp) }
        repeat(3) { stream.push(dark) }
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK), speaker.spoken)
    }

    @Test
    fun theSameLineIsNotSaidAgainForTwentySeconds() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        repeat(3) { stream.push(dark) }
        assertEquals(1, speaker.spoken.size)
        repeat(5) {
            repeat(3) { stream.push(sharp) }
            repeat(3) { stream.push(dark) }
        }
        assertEquals(1, speaker.spoken.size)
        repeat(100) { stream.push(sharp) }
        repeat(3) { stream.push(dark) }
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK, Phrase.GUIDE_TOO_DARK), speaker.spoken)
    }

    @Test
    fun theFrameCheckDoesNotTickRightAfterACapture() {
        val (stream, _, controller) = setUp(ticks = false)
        controller.subjectCheck = true
        controller.start()
        controller.pause()
        controller.resume(afterCapture = true)
        repeat(40) { stream.push(sharp) }
        assertNull(vibrator.pattern)
    }

    @Test
    fun nothingHappensWhilePaused() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        controller.pause()
        repeat(4) { stream.push(sharp) }
        repeat(4) { stream.push(dark) }
        assertNull(vibrator.pattern)
        assertEquals(0, speaker.spoken.size)
    }

    @Test
    fun resumeStartsSettlingAgain() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        controller.pause()
        controller.resume()
        // D-084. Three quiet seconds, then one frame that does not settle yet.
        repeat(15) { stream.push(dark) }
        assertEquals(0, speaker.spoken.size)
        stream.push(dark)
        assertEquals(listOf(Phrase.GUIDE_TOO_DARK), speaker.spoken)
    }

    @Test
    fun stopDropsTheListener() {
        val (stream, _, controller) = setUp()
        controller.start()
        controller.stop()
        assertNull(stream.frameListener)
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
    fun aPassingShineIsNotGuidance() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        repeat(4) {
            repeat(5) { stream.push(shine) }
            stream.push(sharp)
        }
        assertEquals(0, speaker.spoken.size)
    }

    @Test
    fun aShineThatStaysIsGuidance() {
        val (stream, speaker, controller) = setUp()
        controller.start()
        repeat(2) { stream.push(sharp) }
        repeat(6) { stream.push(shine) }
        assertEquals(0, speaker.spoken.size)
        repeat(10) { stream.push(shine) }
        assertEquals(listOf(Phrase.GUIDE_GLARE), speaker.spoken)
    }

    @Test
    fun theShineWarningOffSaysNothingAboutShine() {
        val (stream, speaker, controller) = setUp()
        controller.glareWarning = false
        controller.start()
        repeat(40) { stream.push(shine) }
        assertEquals(0, speaker.spoken.size)
    }
}
