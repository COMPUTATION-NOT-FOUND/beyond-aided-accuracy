package pk.roshni.core.read

/**
 * Where the listener is in a document. It lives in memory only, and only while they stay
 * on that document. Nothing is read again to repeat or move on, so these answers are instant.
 *
 * When the document has a summary, the listener starts on it and next goes to part one.
 */
class ReadSession(
    document: ReadDocument,
) {
    private var parts = document.parts
    private var summary = document.summary
    private var place = if (summary != null) SUMMARY else 0
    private var moved = false

    init {
        require(parts.isNotEmpty()) { "A session needs something to say" }
    }

    /** True while the listener is on the summary, before part one. */
    val onSummary: Boolean get() = place == SUMMARY

    /** The part the listener is on, which is also what repeat says. */
    val current: String get() = if (onSummary) summary.orEmpty() else parts[place]

    /** Parts still to come. On the summary that is every part. */
    val remaining: Int get() = parts.size - 1 - place

    /** The part number, 0 on the summary. */
    val number: Int get() = place + 1

    fun next(): String? {
        if (remaining == 0) return null
        place += 1
        moved = true
        return current
    }

    /**
     * A better read of the same page. The listener keeps their place. A summary that comes
     * with a later frame is used only while they have not moved yet.
     */
    fun refine(document: ReadDocument) {
        if (document.parts.isEmpty()) return
        parts = document.parts
        summary = document.summary
        place =
            when {
                !moved && summary != null -> SUMMARY
                place == SUMMARY && summary == null -> 0
                else -> place.coerceAtMost(parts.lastIndex)
            }
    }

    private companion object {
        const val SUMMARY = -1
    }
}
