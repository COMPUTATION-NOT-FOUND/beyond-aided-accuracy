package pk.roshni.haptic

import android.content.Context
import android.os.Vibrator
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import pk.roshni.core.tier.HapticCue

/**
 * Backlog P2-04. Registry T-009.
 *
 * Protects the pattern definitions and that each cue plays its own pattern.
 * Whether a person can tell them apart is the device check in E-09.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class HapticsTest {
    private val context: Context = ApplicationProvider.getApplicationContext()
    private val shadow = shadowOf(context.getSystemService(Vibrator::class.java))
    private val haptics = Haptics(context)

    @Test
    fun everyPatternHasMatchingTimingAndAmplitudeLengths() {
        for (pattern in Haptics.Pattern.entries) {
            assertEquals(pattern.name, pattern.timings.size, pattern.amplitudes.size)
            assertTrue(pattern.name, pattern.timings.all { it >= 0 })
            assertTrue(pattern.name, pattern.amplitudes.all { it in 0..255 })
        }
    }

    @Test
    fun patternsDifferFromEachOther() {
        val shapes = Haptics.Pattern.entries.map { it.timings.toList() to it.amplitudes.toList() }
        assertEquals(shapes.size, shapes.toSet().size)
    }

    @Test
    fun aimIsTheShortestAndFaintestThenCapture() {
        val total = Haptics.Pattern.entries.associateWith { it.timings.sum() }
        val ordered = total.entries.sortedBy { it.value }.map { it.key }
        assertEquals(listOf(Haptics.Pattern.AIM, Haptics.Pattern.BEAT, Haptics.Pattern.CAPTURE), ordered.take(3))
        assertEquals(
            true,
            Haptics.Pattern.AIM.amplitudes
                .max() <
                Haptics.Pattern.LOW.amplitudes
                    .max(),
        )
    }

    @Test
    fun modeSignatureHasOneTickPerPosition() {
        haptics.modeSignature(3)
        val timings = shadow.pattern.toList()
        assertEquals(6, timings.size)
        assertEquals(listOf(0L, 150L, 250L, 150L, 250L, 150L), timings)
        haptics.modeSignature(1)
        assertEquals(listOf(0L, 150L), shadow.pattern.toList())
    }

    @Test
    fun modeSignatureOfOneDiffersFromCapture() {
        haptics.modeSignature(1)
        val signature = shadow.pattern.toList()
        haptics.capture()
        assertEquals(false, signature == shadow.pattern.toList())
    }

    @Test
    fun notSureIsTheOnlyDoublePulseAmongTheCues() {
        val pulses = Haptics.Pattern.entries.associateWith { p -> p.amplitudes.count { it > 0 } }
        assertEquals(2, pulses.getValue(Haptics.Pattern.LOW))
        assertTrue(pulses.filterKeys { it != Haptics.Pattern.LOW }.values.all { it == 1 })
    }

    @Test
    fun sureIsLongerThanThePressTick() {
        assertTrue(
            Haptics.Pattern.HIGH.timings
                .sum() >= 3 *
                Haptics.Pattern.CAPTURE.timings
                    .sum(),
        )
    }

    @Test
    fun aimTickPlaysTheAimPattern() {
        haptics.aimTick()
        assertEquals(
            Haptics.Pattern.AIM.timings
                .toList(),
            shadow.pattern.toList(),
        )
    }

    @Test
    fun cuesPlayTheirPattern() {
        haptics.cue(HapticCue.HIGH)
        assertEquals(
            Haptics.Pattern.HIGH.timings
                .toList(),
            shadow.pattern.toList(),
        )
        haptics.cue(HapticCue.MEDIUM)
        assertEquals(
            Haptics.Pattern.LOW.timings
                .toList(),
            shadow.pattern.toList(),
        )
        haptics.cue(HapticCue.LOW)
        assertEquals(
            Haptics.Pattern.LOW.timings
                .toList(),
            shadow.pattern.toList(),
        )
        haptics.capture()
        assertEquals(
            Haptics.Pattern.CAPTURE.timings
                .toList(),
            shadow.pattern.toList(),
        )
    }

    @Test
    fun everyPulseIsLongEnoughForABudgetMotor() {
        for (pattern in Haptics.Pattern.entries) {
            pattern.timings.indices.filter { pattern.amplitudes[it] > 0 }.forEach {
                assertTrue(pattern.name, pattern.timings[it] >= Haptics.MIN_PULSE_MS)
            }
        }
    }

    @Test
    fun withoutAmplitudeControlEveryPulseIsFullStrength() {
        val played = Haptics.strengths(intArrayOf(0, 110, 0, 140), amplitudeControl = false)
        assertEquals(listOf(0, 255, 0, 255), played.toList())
        assertEquals(listOf(0, 110), Haptics.strengths(intArrayOf(0, 110), amplitudeControl = true).toList())
    }

    @Test
    fun theBeatIsOneShortFirmPulseThatNeverRepeats() {
        haptics.beat()
        assertEquals(
            Haptics.Pattern.BEAT.timings
                .toList(),
            shadow.pattern.toList(),
        )
        assertEquals(-1, shadow.repeat)
        assertEquals(
            255,
            Haptics.Pattern.BEAT.amplitudes
                .max(),
        )
        assertTrue(
            Haptics.Pattern.BEAT.timings
                .sum() <
                Haptics.Pattern.CAPTURE.timings
                    .sum(),
        )
        assertTrue(
            Haptics.BEAT_PERIOD_MS >= 5 *
                Haptics.Pattern.BEAT.timings
                    .sum(),
        )
    }

    @Test
    fun evenSegmentsAreAlwaysOffSoTimingsOnlyKeepsTheRhythm() {
        for (pattern in Haptics.Pattern.entries) {
            pattern.amplitudes.indices.filter { it % 2 == 0 }.forEach {
                assertEquals(pattern.name, 0, pattern.amplitudes[it])
            }
        }
    }

    @Test
    fun autoRouteUsesAlarmUnderOldBatterySaverAndFullOnReportedMakers() {
        assertEquals(
            Haptics.Route.ALARM,
            Haptics.autoRoute(29, powerSave = true, amplitudeControl = true, maker = "Samsung"),
        )
        assertEquals(
            Haptics.Route.WAVEFORM,
            Haptics.autoRoute(31, powerSave = true, amplitudeControl = true, maker = "Samsung"),
        )
        assertEquals(
            Haptics.Route.FULL,
            Haptics.autoRoute(33, powerSave = false, amplitudeControl = true, maker = "vivo"),
        )
        assertEquals(
            Haptics.Route.FULL,
            Haptics.autoRoute(29, powerSave = false, amplitudeControl = true, maker = "INFINIX"),
        )
        assertEquals(
            Haptics.Route.WAVEFORM,
            Haptics.autoRoute(29, powerSave = false, amplitudeControl = false, maker = "itel"),
        )
        assertEquals(
            Haptics.Route.WAVEFORM,
            Haptics.autoRoute(36, powerSave = false, amplitudeControl = true, maker = "Google"),
        )
    }

    @Test
    fun theAlarmRouteIsSentWithAlarmUsage() {
        haptics.chosenRoute = Haptics.Route.ALARM
        haptics.capture()
        val attributes = shadow.vibrationAttributesFromLastVibration as android.os.VibrationAttributes
        assertEquals(android.os.VibrationAttributes.USAGE_ALARM, attributes.usage)
        assertEquals(Haptics.Route.ALARM, haptics.route)
    }

    @Test
    fun theVibrationTestPlaysEvenWhenVibrationIsOff() {
        val played = mutableListOf<String>()
        haptics.onPlay = { played += it }
        haptics.enabled = false
        haptics.test(Haptics.Route.TIMINGS)
        assertEquals(
            Haptics.Pattern.HIGH.timings
                .toList(),
            shadow.pattern.toList(),
        )
        assertEquals(listOf("TEST_TIMINGS"), played)
    }

    @Test
    fun vibrationsAreSentAsAccessibilityFeedback() {
        haptics.capture()
        val attributes = shadow.vibrationAttributesFromLastVibration as android.os.VibrationAttributes
        assertEquals(android.os.VibrationAttributes.USAGE_ACCESSIBILITY, attributes.usage)
    }

    @Test
    fun audioOnlyConditionPlaysNothing() {
        haptics.enabled = false
        haptics.capture()
        haptics.cue(HapticCue.HIGH)
        haptics.modeSignature(2)
        assertEquals(null, shadow.pattern)
    }

    @Test
    fun everyPlayedPatternIsReportedByName() {
        val played = mutableListOf<String>()
        haptics.onPlay = { played += it }
        haptics.capture()
        haptics.cue(HapticCue.MEDIUM)
        haptics.modeSignature(1)
        assertEquals(listOf("CAPTURE", "LOW", Haptics.SIGNATURE), played)
    }

    @Test
    fun cancelStopsVibration() {
        haptics.cue(HapticCue.LOW)
        haptics.cancel()
        assertEquals(true, shadow.isCancelled)
    }
}
