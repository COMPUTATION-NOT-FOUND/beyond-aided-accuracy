package pk.roshni.ui

import pk.roshni.core.phrase.Phrase

/**
 * The last thing Roshni said, as Urdu text and an English gloss, for people who
 * can see the screen. [phrase] lets the screen tell an unsure answer from a sure one.
 * Never stored.
 */
data class Caption(
    val urdu: String,
    val english: String,
    val phrase: Phrase? = null,
) {
    companion object {
        fun of(
            phrase: Phrase,
            args: Map<String, String>,
        ): Caption =
            Caption(
                urdu = phrase.render(args),
                english = args.entries.fold(phrase.gloss) { text, (slot, value) -> text.replace("{$slot}", value) },
                phrase = phrase,
            )
    }
}
