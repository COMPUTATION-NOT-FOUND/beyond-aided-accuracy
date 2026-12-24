package pk.roshni.ui

import android.content.SharedPreferences
import androidx.core.content.edit
import pk.roshni.core.phrase.Language
import pk.roshni.core.phrase.Phrase
import pk.roshni.haptic.Haptics

/**
 * Who uses the app, chosen once on the first launch and changeable in Settings,
 * Every profile gets the same screens. Only taps and the extra debug view differ.
 */
enum class Profile(
    val label: Phrase,
) {
    /** A tap says a button's name first and acts on the second tap, unless TalkBack is on. */
    BLIND(Phrase.STYLE_BLIND),

    /** A tap acts at once. */
    PARTIAL(Phrase.STYLE_PARTIAL),

    /** A tap acts at once, and Around me adds labels, scores, unnamed boxes and a log. */
    EXPERT(Phrase.STYLE_EXPERT),
}

private const val SLOW_RATE = 0.8f
private const val FAST_RATE = 1.3f

/** Speech rate as TextToSpeech takes it, and the Urdu word said for it. */
enum class VoiceSpeed(
    val rate: Float,
    val urdu: String,
    val english: String,
) {
    SLOW(SLOW_RATE, "آہستہ", "slow"),
    NORMAL(1f, "عام", "normal"),
    FAST(FAST_RATE, "تیز", "fast"),
}

/**
 * The few settings Roshni keeps, in the app's own preferences on the phone.
 * Nothing here identifies anyone. Unknown stored values fall back to the defaults.
 */
class Preferences(
    private val store: SharedPreferences,
) {
    var profile: Profile
        get() = read(KEY_PROFILE, Profile.BLIND)
        set(value) = store.edit { putString(KEY_PROFILE, value.name) }

    /** False until the first launch's profile question is answered. */
    var profileChosen: Boolean
        get() = store.getBoolean(KEY_PROFILE_CHOSEN, false)
        set(value) = store.edit { putBoolean(KEY_PROFILE_CHOSEN, value) }

    var speed: VoiceSpeed
        get() = read(KEY_SPEED, VoiceSpeed.NORMAL)
        set(value) = store.edit { putString(KEY_SPEED, value.name) }

    /** The spoken language. Urdu until English is picked in Settings. */
    var language: Language
        get() = read(KEY_LANGUAGE, Language.URDU)
        set(value) = store.edit { putString(KEY_LANGUAGE, value.name) }

    /** False until a speed is picked in Settings. Until then the phone's own speech rate applies. */
    val speedChosen: Boolean get() = store.contains(KEY_SPEED)

    var vibration: Boolean
        get() = store.getBoolean(KEY_VIBRATION, true)
        set(value) = store.edit { putBoolean(KEY_VIBRATION, value) }

    /** Black and bright yellow. Off gives the soft dark palette, kinder to eyes with some sight. */
    var highContrast: Boolean
        get() = store.getBoolean(KEY_CONTRAST, true)
        set(value) = store.edit { putBoolean(KEY_CONTRAST, value) }

    /** Testing mode keeps every capture's photo and model outputs until exported. */
    var testing: Boolean
        get() = store.getBoolean(KEY_TESTING, false)
        set(value) = store.edit { putBoolean(KEY_TESTING, value) }

    /** The participant number testing data is filed under. 0 is nobody. Never a name. */
    var participant: Int
        get() = store.getInt(KEY_PARTICIPANT, 0).coerceIn(0, MAX_PARTICIPANT)
        set(value) = store.edit { putInt(KEY_PARTICIPANT, value) }

    /** The frame check tick while aiming. On by default, */
    var aimCheck: Boolean
        get() = store.getBoolean(KEY_AIM_CHECK, true)
        set(value) = store.edit { putBoolean(KEY_AIM_CHECK, value) }

    /** Shine warnings, only for a real hotspot. On by default. */
    var glareWarning: Boolean
        get() = store.getBoolean(KEY_GLARE, true)
        set(value) = store.edit { putBoolean(KEY_GLARE, value) }

    /** The vibration route the user felt in the vibration test. Null until tested. */
    var vibrationRoute: Haptics.Route?
        get() = Haptics.Route.entries.firstOrNull { it.name == store.getString(KEY_VIBRATION_ROUTE, null) }
        set(value) = store.edit { putString(KEY_VIBRATION_ROUTE, value?.name) }

    private inline fun <reified T : Enum<T>> read(
        key: String,
        default: T,
    ): T = enumValues<T>().firstOrNull { it.name == store.getString(key, null) } ?: default

    companion object {
        const val FILE = "roshni_settings"

        /** The study plans for 8 to 12 people. A few spare numbers for pilots. */
        const val MAX_PARTICIPANT = 15
        private const val KEY_PARTICIPANT = "participant"
        private const val KEY_AIM_CHECK = "aim_check"
        private const val KEY_GLARE = "glare_warning"
        private const val KEY_PROFILE = "explore_style"
        private const val KEY_PROFILE_CHOSEN = "profile_chosen"
        private const val KEY_SPEED = "voice_speed"
        private const val KEY_LANGUAGE = "language"
        private const val KEY_VIBRATION = "vibration"
        private const val KEY_CONTRAST = "high_contrast"
        private const val KEY_TESTING = "testing"
        private const val KEY_VIBRATION_ROUTE = "vibration_route"
    }
}
