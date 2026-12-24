package pk.roshni.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import pk.roshni.flow.Answer
import pk.roshni.modes.PageReader

/** The keys of a page held in memory. Next and repeat speak from memory, never the camera. */
class PageControls(
    private val page: PageReader?,
    private val say: (Answer) -> Unit,
) {
    /** True while the listener is inside a page of more than one part. */
    var reading by mutableStateOf(false)
        private set

    /** The last part closes the page, so the keys go back to normal. */
    fun act(control: Control) {
        val answer = if (control == Control.NextPart) page?.next() else page?.repeat()
        if (answer != null) say(answer)
        update()
    }

    fun update() {
        reading = page?.isOpen == true
    }

    fun close() {
        page?.close()
        reading = false
    }
}
