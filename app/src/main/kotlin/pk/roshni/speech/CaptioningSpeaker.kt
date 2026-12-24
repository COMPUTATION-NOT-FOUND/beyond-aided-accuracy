package pk.roshni.speech

import pk.roshni.core.phrase.Phrase

/**
 * Passes every utterance on to [inner] and reports it to [onSpeak], so the screen
 * can show what was said for low vision users and sighted helpers. Nothing is stored.
 */
class CaptioningSpeaker(
    private val inner: Speaker,
    private val onSpeak: (Phrase, Map<String, String>) -> Unit,
) : Speaker by inner {
    override fun speak(
        phrase: Phrase,
        args: Map<String, String>,
    ) {
        onSpeak(phrase, args)
        inner.speak(phrase, args)
    }
}
