package pk.roshni.flow

import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.tier.Tier
import pk.roshni.ui.Mode

/**
 * What one mode says once it has a usable frame. Speech is a catalogue phrase with
 * its slot values, never free text, and the tier decides the haptic cue.
 */
data class Answer(
    val phrase: Phrase,
    val args: Map<String, String>,
    val tier: Tier,
    /**
     * When set, the answer is a miss that more frames may fix. CaptureFlow speaks
     * this prompt, keeps reading frames for a few seconds, and speaks this answer only if
     * nothing better turns up.
     */
    val searchPrompt: Phrase? = null,
    /** Slot values for [searchPrompt], such as the product name, */
    val searchArgs: Map<String, String> = emptyMap(),
    /**
     * True when one more frame could make this answer better. CaptureFlow then reads a few
     * more frames without a word and speaks the last answer it gets.
     */
    val wantsMore: Boolean = false,
)

/**
 * One mode's recogniser behind one function. A handler exists only when its
 * recogniser ships, so the list of handlers is the list of modes on screen.
 */
interface ModeHandler {
    val mode: Mode

    /** Called once per press, before the first frame, so a press never inherits a cut off one. */
    fun startPress() = Unit

    suspend fun answer(frame: RgbaFrame): Answer
}
