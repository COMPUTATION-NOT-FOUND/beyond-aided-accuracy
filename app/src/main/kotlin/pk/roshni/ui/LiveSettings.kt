package pk.roshni.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import pk.roshni.core.phrase.Language
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.haptic.Haptics

/**
 * The settings the screens draw from, kept in Compose state and saved to
 * [preferences] on every change. Vibration is left alone during a study, because the
 * study condition decides it,
 */
class LiveSettings(
    private val preferences: Preferences,
    private val haptics: Haptics,
    private val inStudy: Boolean,
    private val applySpeed: (Float) -> Unit,
    private val onTesting: (Boolean) -> Unit = {},
    private val hooks: TestingHooks = TestingHooks(),
) {
    var profile by mutableStateOf(preferences.profile)
        private set
    var speed by mutableStateOf(preferences.speed)
        private set
    var vibration by mutableStateOf(preferences.vibration)
        private set
    var highContrast by mutableStateOf(preferences.highContrast)
        private set
    val profileChosen: Boolean get() = preferences.profileChosen

    /** The spoken language, Urdu or English. */
    var language by mutableStateOf(preferences.language)
        private set

    /** Testing mode, kept across restarts until switched off. */
    var testing by mutableStateOf(preferences.testing)
        private set

    /** The vibration route last played by the vibration test, or the automatic one. */
    var vibrationRoute by mutableStateOf(preferences.vibrationRoute)
        private set

    /** Whose folder testing data goes to. 0 is nobody, the team trying the app, and nothing is kept, */
    var participant by mutableStateOf(preferences.participant)
        private set

    /** One soft tick when something comes into the frame. On unless switched off, */
    var aimCheck by mutableStateOf(preferences.aimCheck)
        private set

    /** Shine warnings for a real hotspot. On unless switched off. */
    var glareWarning by mutableStateOf(preferences.glareWarning)
        private set

    init {
        Spoken.language = language
        haptics.chosenRoute = vibrationRoute
        hooks.onParticipant(participant)
        hooks.onAimCheck(aimCheck)
        hooks.onGlare(glareWarning)
        onTesting(testing)
        // Without a pick here, the rate set in the phone's text to speech settings applies.
        if (preferences.speedChosen) applySpeed(speed.rate)
        if (!inStudy) haptics.enabled = vibration
    }

    /** The first launch answer, or a pick in Settings. */
    fun choose(value: Profile) {
        profile = value
        preferences.profile = value
        preferences.profileChosen = true
    }

    /** Applies a settings control. False when [control] is not a setting. */
    fun change(control: Control): Boolean {
        when (control) {
            Control.CycleProfile -> choose(Profile.entries[(profile.ordinal + 1) % Profile.entries.size])
            Control.CycleLanguage -> {
                language = Language.entries[(language.ordinal + 1) % Language.entries.size]
                preferences.language = language
                Spoken.language = language
            }
            Control.CycleSpeed -> {
                speed = VoiceSpeed.entries[(speed.ordinal + 1) % VoiceSpeed.entries.size]
                preferences.speed = speed
                applySpeed(speed.rate)
            }
            Control.ToggleVibration -> {
                vibration = !vibration
                preferences.vibration = vibration
                if (!inStudy) haptics.enabled = vibration
            }
            Control.TestVibration -> {
                // Each tap moves to the next way and plays it. The last one played is kept.
                val next = Haptics.Route.entries[(haptics.route.ordinal + 1) % Haptics.Route.entries.size]
                vibrationRoute = next
                preferences.vibrationRoute = next
                haptics.chosenRoute = next
                haptics.test(next)
            }
            Control.ToggleContrast -> {
                highContrast = !highContrast
                preferences.highContrast = highContrast
            }
            Control.ToggleTesting -> {
                testing = !testing
                preferences.testing = testing
                onTesting(testing)
            }
            Control.CycleParticipant, Control.PreviousParticipant -> {
                // One step on, or one step back, round the same ring.
                val step = if (control == Control.CycleParticipant) 1 else Preferences.MAX_PARTICIPANT
                participant = (participant + step) % (Preferences.MAX_PARTICIPANT + 1)
                preferences.participant = participant
                hooks.onParticipant(participant)
            }
            Control.ToggleAimCheck -> {
                aimCheck = !aimCheck
                preferences.aimCheck = aimCheck
                hooks.onAimCheck(aimCheck)
            }
            Control.ToggleGlare -> {
                glareWarning = !glareWarning
                preferences.glareWarning = glareWarning
                hooks.onGlare(glareWarning)
            }
            else -> return false
        }
        return true
    }

    /** What to say for a settings control: its current value. Null when [control] is not a setting. */
    fun spoken(control: Control): Pair<Phrase, Map<String, String>>? =
        when (control) {
            Control.CycleProfile -> profile.label to emptyMap()
            Control.CycleLanguage, Control.CycleSpeed -> spokenVoice(control)
            Control.TestVibration -> Phrase.VIBRATION_TEST to mapOf("number" to "${haptics.route.ordinal + 1}")
            Control.CycleParticipant, Control.PreviousParticipant ->
                Phrase.TESTING_PARTICIPANT to
                    mapOf("number" to "$participant")
            else -> spokenSwitch(control)?.let { it to emptyMap() }
        }

    /** The on or off words for a switch row. Null when [control] is not a switch. */
    private fun spokenSwitch(control: Control): Phrase? =
        when (control) {
            Control.ToggleVibration -> if (vibration) Phrase.VIBRATION_ON else Phrase.VIBRATION_OFF
            Control.ToggleContrast -> if (highContrast) Phrase.CONTRAST_ON else Phrase.CONTRAST_OFF
            Control.ToggleTesting -> if (testing) Phrase.TESTING_ON else Phrase.TESTING_OFF
            Control.ToggleAimCheck -> if (aimCheck) Phrase.AIM_CHECK_ON else Phrase.AIM_CHECK_OFF
            Control.ToggleGlare -> if (glareWarning) Phrase.GLARE_ON else Phrase.GLARE_OFF
            else -> null
        }

    /** The words for the language row and the speed row, in the spoken language. */
    private fun spokenVoice(control: Control): Pair<Phrase, Map<String, String>> =
        when {
            control == Control.CycleSpeed ->
                Phrase.VOICE_SPEED to mapOf("speed" to if (Spoken.english) speed.english else speed.urdu)
            language == Language.ENGLISH -> Phrase.LANGUAGE_ENGLISH to emptyMap()
            else -> Phrase.LANGUAGE_URDU to emptyMap()
        }
}
