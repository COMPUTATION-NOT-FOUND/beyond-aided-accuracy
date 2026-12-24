package pk.roshni.ui

import pk.roshni.core.phrase.Phrase

/**
 * The things the app can do. Each is one large target on the one screen.
 * [help] is spoken on a long press,
 */
enum class Mode(
    val label: Phrase,
    val help: Phrase,
) {
    EXPLORE(Phrase.MODE_EXPLORE, Phrase.HELP_EXPLORE),
    NOTE(Phrase.MODE_NOTE, Phrase.HELP_NOTE),
    PRODUCT(Phrase.MODE_PRODUCT, Phrase.HELP_PRODUCT),
    EXPIRY(Phrase.MODE_EXPIRY, Phrase.HELP_EXPIRY),
    READ(Phrase.MODE_READ, Phrase.HELP_READ),
    FIND(Phrase.MODE_FIND, Phrase.HELP_FIND),
}
