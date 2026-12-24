package pk.roshni.core.phrase

/** The language the app speaks in. */
enum class Language(
    val english: String,
) {
    URDU("Urdu"),
    ENGLISH("English"),
}

/**
 * The one switch for the spoken language. Urdu unless the user picks English in
 * Settings. Phrases, numbers, dates and item names read it when they are put into words.
 */
object Spoken {
    @Volatile
    var language: Language = Language.URDU

    val english: Boolean get() = language == Language.ENGLISH
}
