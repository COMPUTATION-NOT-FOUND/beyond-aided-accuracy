package pk.roshni.core.read

import pk.roshni.core.expiry.DateCandidate
import pk.roshni.core.expiry.DateLabel
import pk.roshni.core.expiry.ExpiryReading

/**
 * Lets several frames decide a date.
 *
 * The clips show 2028 read as 2026 on single frames, so one frame can not be trusted with
 * a year. Every frame votes for each date it found. A label read on any frame stays with
 * that date. Within a label the most votes win, and a tie has no winner, since the app
 * must not guess a date.
 */
class DateVote {
    private class Tally(
        var date: DateCandidate,
    ) {
        var votes = 0
    }

    private val tallies = LinkedHashMap<Triple<Int, Int, Int?>, Tally>()

    fun add(reading: ExpiryReading) {
        for (date in reading.candidates.distinctBy(::key)) {
            val tally = tallies.getOrPut(key(date)) { Tally(date) }
            tally.votes += 1
            if (tally.date.label == DateLabel.NONE) tally.date = date
        }
    }

    /** The voted dates in the shape the date parser gives. */
    val reading: ExpiryReading
        get() = ExpiryReading(DateLabel.entries.flatMap(::leaders).map { it.date }, winner()?.date)

    /** True when a date has won and at least two frames read it. */
    val agreed: Boolean get() = (winner()?.votes ?: 0) >= MIN_AGREEING

    private fun winner(): Tally? {
        val order = listOf(DateLabel.EXPIRY, DateLabel.NONE, DateLabel.MANUFACTURE)
        return order.map(::leaders).firstOrNull { it.isNotEmpty() }?.singleOrNull()
    }

    private fun leaders(label: DateLabel): List<Tally> {
        val same = tallies.values.filter { it.date.label == label }
        val most = same.maxOfOrNull { it.votes }
        return same.filter { it.votes == most }
    }

    private fun key(date: DateCandidate) = Triple(date.year, date.month, date.day)

    private companion object {
        const val MIN_AGREEING = 2
    }
}
