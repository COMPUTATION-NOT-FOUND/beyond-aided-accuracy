package pk.roshni.haptic

import android.content.Context
import android.media.AudioAttributes
import android.os.Build
import android.os.PowerManager
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import pk.roshni.core.tier.HapticCue

/**
 * The vibration patterns,
 *
 * Four patterns on the answer path, few enough to learn in one session. Press
 * received, working, sure and not sure. A hedged answer plays not sure, because the
 * spoken words already carry the hedge. Mode counts are felt only when stepping.
 *
 * Patterns are timing arrays so they can be tested and documented as numbers. Every pulse
 * lasts at least MIN_PULSE_MS, because the small spinning motors in budget phones barely
 * start in 20 to 40 ms and a pulse under 90 ms is hard to feel in the hand, Phones
 * that cannot vary strength play every pulse at full strength, so patterns differ by count
 * and length, never by strength alone.
 *
 * Some phones never vibrated: an Infinix Note 8 on Android 10 and a vivo Y17s on
 * Android 13, 2026-10-31. Every vibration goes out by one of four [Route]s. The phone's
 * own test in Settings saves the one the user felt. Until then [autoRoute] picks one.
 */
class Haptics(
    context: Context,
) {
    private val vibrator: Vibrator = context.getSystemService(Vibrator::class.java)
    private val power: PowerManager? = context.getSystemService(PowerManager::class.java)

    /** False in the audio only condition of the study, so nothing vibrates at all. */
    @Volatile
    var enabled = true

    /** The route the user picked in the vibration test. Null lets [autoRoute] choose. */
    @Volatile
    var chosenRoute: Route? = null

    /** Told the name of every pattern actually played, for the study log. */
    var onPlay: (String) -> Unit = {}

    /**
     * Called with the pattern name when [enabled] is off and a vibration is held back. The
     * study's audio only condition speaks the capture status here instead, final plan 5.1.
     */
    var onHeldBack: (String) -> Unit = {}

    /** The route the next vibration will use. */
    val route: Route
        get() =
            chosenRoute ?: autoRoute(
                Build.VERSION.SDK_INT,
                power?.isPowerSaveMode == true,
                vibrator.hasAmplitudeControl(),
                Build.MANUFACTURER,
            )

    /** One firm tick the moment a mode is activated, so the user knows the press landed. */
    fun capture() = play(Pattern.CAPTURE)

    /**
     * One heartbeat while the answer is worked out. CaptureFlow plays one every
     * [BEAT_PERIOD_MS] after the capture tick. Each beat is its own short vibration, so
     * nothing has to be cancelled before the answer's cue, and no phone can leave a
     * repeating hum running.
     */
    fun beat() = play(Pattern.BEAT)

    fun cue(cue: HapticCue) =
        play(
            when (cue) {
                HapticCue.HIGH -> Pattern.HIGH
                HapticCue.MEDIUM, HapticCue.LOW -> Pattern.LOW
            },
        )

    /**
     * One tick per position, so the second mode is two ticks. Each tick is
     * shorter than the capture buzz, and the count and the gaps tell them apart.
     */
    fun modeSignature(position: Int) {
        require(position >= 1) { "position starts at one" }
        val timings = LongArray(position * 2)
        val amplitudes = IntArray(position * 2)
        for (i in 0 until position) {
            timings[i * 2] = if (i == 0) 0 else SIGNATURE_GAP_MS
            timings[i * 2 + 1] = SIGNATURE_TICK_MS
            amplitudes[i * 2 + 1] = SOFT
        }
        vibrate(timings, amplitudes, SIGNATURE)
    }

    /** The aiming tick, the shortest of all. Off unless AimingController is told to tick, */
    fun aimTick() = play(Pattern.AIM)

    /**
     * The vibration test. Plays the sure buzz by [route], even when vibration is
     * switched off, because the user asked to feel it.
     */
    fun test(route: Route) {
        if (!vibrator.hasVibrator()) return
        onPlay("TEST_${route.name}")
        send(effect(Pattern.HIGH.timings, Pattern.HIGH.amplitudes, route), route)
    }

    fun cancel() = vibrator.cancel()

    private fun play(pattern: Pattern) = vibrate(pattern.timings, pattern.amplitudes, pattern.name)

    private fun vibrate(
        timings: LongArray,
        amplitudes: IntArray,
        name: String,
    ) {
        if (!enabled) {
            onHeldBack(name)
            return
        }
        if (!vibrator.hasVibrator()) return
        onPlay(name)
        val route = route
        send(effect(timings, amplitudes, route), route)
    }

    private fun effect(
        timings: LongArray,
        amplitudes: IntArray,
        route: Route,
    ): VibrationEffect =
        when (route) {
            Route.WAVEFORM ->
                VibrationEffect.createWaveform(
                    timings,
                    strengths(amplitudes, vibrator.hasAmplitudeControl()),
                    NO_REPEAT,
                )
            Route.FULL -> VibrationEffect.createWaveform(timings, strengths(amplitudes, false), NO_REPEAT)
            // Off and on segments only, the oldest form every vibrator driver plays.
            Route.TIMINGS, Route.ALARM -> VibrationEffect.createWaveform(timings, NO_REPEAT)
        }

    /** Before Android 13 the usage goes as audio attributes, deprecated since. */
    @Suppress("DEPRECATION")
    private fun send(
        effect: VibrationEffect,
        route: Route,
    ) {
        val alarm = route == Route.ALARM
        // Some vendor vibrator services throw. A lost buzz must not close the app.
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                val usage = if (alarm) VibrationAttributes.USAGE_ALARM else VibrationAttributes.USAGE_ACCESSIBILITY
                vibrator.vibrate(effect, VibrationAttributes.createForUsage(usage))
            } else {
                val usage = if (alarm) AudioAttributes.USAGE_ALARM else AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY
                vibrator.vibrate(effect, AudioAttributes.Builder().setUsage(usage).build())
            }
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            android.util.Log.w("Haptics", "vibrate failed", error)
        }
    }

    /**
     * How a vibration is sent. [WAVEFORM] is the normal way, with strengths, as
     * accessibility feedback. [FULL] plays every pulse at full strength, for weak motors
     * that do not start at a soft strength. [TIMINGS] sends on and off times only, for
     * drivers that drop waveforms with strengths. [ALARM] sends timings only as an alarm,
     * which battery saver on Android 11 and older lets through.
     */
    enum class Route { WAVEFORM, FULL, TIMINGS, ALARM }

    /**
     * Off and on segments in milliseconds, with an amplitude for each segment. Even
     * segments are always off, so [Route.TIMINGS] plays the same rhythm without strengths.
     * Capture is one firm buzz of 200 ms. High, sure, is one long firm buzz of 900 ms. Low,
     * not sure, is two pulses of 250 ms. Aim is one short blip. Beat is the working
     * heartbeat, 120 ms once a second, firm so it feels the same on phones that cannot vary
     * strength. Sure and not sure differ by count and by length, Mode signatures are
     * built in modeSignature.
     */
    enum class Pattern(
        val timings: LongArray,
        val amplitudes: IntArray,
    ) {
        CAPTURE(longArrayOf(0, CAPTURE_MS), intArrayOf(0, FIRM)),
        HIGH(longArrayOf(0, HIGH_MS), intArrayOf(0, FIRM)),
        LOW(longArrayOf(0, PULSE_MS, GAP_MS, PULSE_MS), intArrayOf(0, FIRM, 0, FIRM)),
        AIM(longArrayOf(0, AIM_MS), intArrayOf(0, FAINT)),
        BEAT(longArrayOf(0, BEAT_MS), intArrayOf(0, FIRM)),
    }

    companion object {
        const val MIN_PULSE_MS = 90L
        const val FULL = 255
        const val SIGNATURE = "SIGNATURE"

        /** One heartbeat every second, the first a second after the capture buzz began. */
        const val BEAT_PERIOD_MS = 1000L

        /** Makers whose budget phones were reported silent, */
        private val WEAK_MOTOR_MAKERS = setOf("tecno", "infinix", "itel", "vivo")

        /**
         * The route when the user has not picked one. Battery saver before Android 12
         * drops every vibration that is not a ringtone, alarm or call, accessibility
         * included, so only the alarm route gets through. The makers that were reported
         * silent get full strength. Everyone else gets the normal waveform.
         */
        fun autoRoute(
            sdk: Int,
            powerSave: Boolean,
            amplitudeControl: Boolean,
            maker: String,
        ): Route =
            when {
                powerSave && sdk < Build.VERSION_CODES.S -> Route.ALARM
                amplitudeControl && maker.lowercase() in WEAK_MOTOR_MAKERS -> Route.FULL
                else -> Route.WAVEFORM
            }

        /** Strengths as played. Without amplitude control every pulse is full strength. */
        fun strengths(
            amplitudes: IntArray,
            amplitudeControl: Boolean,
        ): IntArray =
            if (amplitudeControl) {
                amplitudes
            } else {
                IntArray(amplitudes.size) { if (amplitudes[it] > 0) FULL else 0 }
            }

        private const val NO_REPEAT = -1
        private const val FIRM = 255

        // Raised from 140 and 110, which a weak motor may not start at.
        private const val SOFT = 200
        private const val FAINT = 180

        // All lengths raised. The old ones, 60 to 400 ms, were too short to tell apart.
        private const val CAPTURE_MS = 200L
        private const val AIM_MS = 90L
        private const val BEAT_MS = 120L
        private const val SIGNATURE_TICK_MS = 150L
        private const val SIGNATURE_GAP_MS = 250L
        private const val HIGH_MS = 900L
        private const val PULSE_MS = 250L
        private const val GAP_MS = 200L
    }
}
