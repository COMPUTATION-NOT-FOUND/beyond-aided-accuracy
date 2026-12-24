package pk.roshni.speech

import pk.roshni.core.phrase.Phrase

/**
 * The one way the app speaks.
 *
 * Takes a [Phrase] from the catalogue and its slot values, never a free string.
 * A new utterance cancels whatever is still being spoken, because the user asked a
 * new question and the old answer is stale. Roshni does not wait for TalkBack to
 * finish its own announcement. TalkBack announces the target before the double tap,
 * so by the time Roshni has an answer TalkBack is quiet. Recorded as
 */
interface Speaker {
    /** True once the engine has a usable Urdu voice. Until then speak does nothing. */
    val isReady: Boolean

    /** True while an utterance is playing. Aiming guidance waits for it, so it never cuts an answer short. */
    val isSpeaking: Boolean get() = false

    fun speak(
        phrase: Phrase,
        args: Map<String, String> = emptyMap(),
    )

    fun stop()

    fun shutdown()
}
