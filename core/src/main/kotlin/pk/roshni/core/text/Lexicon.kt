package pk.roshni.core.text

/**
 * English words with how often each is used, The app loads it from words.txt, a
 * public frequency list (hermitdave FrequencyWords, CC BY-SA 4.0) plus pack words.
 */
class Lexicon(
    private val counts: Map<String, Long>,
) {
    operator fun contains(word: String): Boolean = word in counts

    fun count(word: String): Long = counts[word] ?: 0L

    val size: Int get() = counts.size

    companion object {
        val EMPTY = Lexicon(emptyMap())

        /** Reads lines of "word count". Lines starting with # and broken lines are skipped. */
        fun parse(lines: Sequence<String>): Lexicon {
            val counts = HashMap<String, Long>()
            for (line in lines) {
                if (line.isBlank() || line.startsWith("#")) continue
                val parts = line.trim().split(' ')
                val count = parts.getOrNull(1)?.toLongOrNull() ?: continue
                counts[parts[0].lowercase()] = count
            }
            return Lexicon(counts)
        }
    }
}
