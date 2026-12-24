package pk.roshni.modes

import pk.roshni.core.expiry.DateCandidate
import pk.roshni.core.expiry.DateLabel
import pk.roshni.core.expiry.ExpiryDateParser
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.read.DateVote
import pk.roshni.core.read.PrintedRows
import pk.roshni.core.tier.Tier
import pk.roshni.core.urdu.UrduWords
import pk.roshni.flow.Answer
import pk.roshni.flow.ModeHandler
import pk.roshni.text.TextSource
import pk.roshni.text.placedLines
import pk.roshni.ui.Mode
import java.time.LocalDate

/**
 * Reads the printed date back and says how far away it is.
 *
 * Never a verdict. The tier is a rule, not a score. A date labelled as expiry that two
 * frames agree on is HIGH. A date one frame read, one unlabelled date, or the non
 * manufacture date of a pair, is MEDIUM. Two readings of the same print are spoken as
 * both, MEDIUM. Nothing found is NO_DATE, LOW, with the turn the pack prompt, so
 * CaptureFlow asks the user to rotate the pack and keeps looking first, Text
 * recognition failing is NOT_SURE, LOW.
 *
 * One frame can not be trusted with a year, the clips of 2026-11-06 read 2028 as
 * 2026. Once a date is found the press looks at a few more frames and [DateVote] decides.
 * The pieces of a stamp are joined from where they sit on the pack first.
 *
 * product and date. When a [namer] is given, the product is named first. The date
 * is then spoken after the name, and a miss asks the user to turn that product by name.
 * The namer runs on every frame of the search, so a product swapped mid search is renamed.
 * When an expiry date and a clear manufacture date are both printed, both are said.
 */
class ExpiryHandler(
    private val text: TextSource,
    private val today: () -> LocalDate = LocalDate::now,
    private val namer: (suspend (RgbaFrame) -> String?)? = null,
) : ModeHandler {
    override val mode: Mode = Mode.EXPIRY

    private var vote = DateVote()
    private var frames = 0
    private var named: String? = null

    override fun startPress() {
        vote = DateVote()
        frames = 0
        named = null
    }

    override suspend fun answer(frame: RgbaFrame): Answer {
        val blocks = text.read(frame)
        if (blocks == null && frames == 0) return Answer(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), Tier.LOW)
        val rows = PrintedRows.group(placedLines(blocks.orEmpty()))
        val reading = ExpiryDateParser(today()).parse(PrintedRows.stampText(rows))
        val name = namer?.invoke(frame) ?: named
        named = name
        if (reading.isEmpty && frames == 0) return miss(name)
        vote.add(reading)
        frames += 1
        val voted = vote.reading
        val best = voted.best
        val answer =
            if (best !=
                null
            ) {
                single(best, name, made(voted.candidates, best))
            } else {
                twoReadings(voted.candidates)
            }
        return answer.copy(wantsMore = !vote.agreed && frames < MOST_FRAMES)
    }

    private fun miss(name: String?): Answer =
        if (name != null) {
            Answer(Phrase.NO_DATE, emptyMap(), Tier.LOW, Phrase.PRODUCT_TURN, mapOf("name" to name))
        } else {
            Answer(Phrase.NO_DATE, emptyMap(), Tier.LOW, searchPrompt = Phrase.TURN_PACK)
        }

    private fun single(
        date: DateCandidate,
        name: String?,
        made: DateCandidate?,
    ): Answer {
        val tier = if (date.label == DateLabel.EXPIRY && vote.agreed) Tier.HIGH else Tier.MEDIUM
        val args = mapOf("date" to spokenDate(date), "relative" to UrduWords.relative(date.lastDay(), today()))
        val withMade = made?.let { args + ("made" to spokenDate(it)) }
        return when {
            withMade != null && name != null -> Answer(Phrase.PRODUCT_DATES_BOTH, withMade + ("name" to name), tier)
            withMade != null -> Answer(Phrase.DATES_BOTH, withMade, tier)
            name != null -> Answer(Phrase.PRODUCT_DATE, args + ("name" to name), tier)
            else -> Answer(Phrase.DATE_READS, args, tier)
        }
    }

    /** A manufacture date beside an expiry date, only when it is labelled and not a guess. */
    private fun made(
        candidates: List<DateCandidate>,
        best: DateCandidate,
    ): DateCandidate? =
        if (best.label != DateLabel.EXPIRY) {
            null
        } else {
            candidates.firstOrNull { it.label == DateLabel.MANUFACTURE && !it.ambiguous && it != best }
        }

    /** The two latest readings, so an old manufacture date does not crowd out the one that matters. */
    private fun twoReadings(candidates: List<DateCandidate>): Answer {
        val latest = candidates.sortedByDescending { it.lastDay() }.take(2)
        return Answer(
            Phrase.DATE_TWO_READINGS,
            mapOf("first" to spokenDate(latest[0]), "second" to spokenDate(latest[1])),
            Tier.MEDIUM,
        )
    }

    private companion object {
        const val MOST_FRAMES = 4
    }
}

/** A date in Urdu words. Month and year only when the print has no day. Shared with ReadHandler. */
internal fun spokenDate(date: DateCandidate): String =
    if (date.day == null) UrduWords.monthYear(date.month, date.year) else UrduWords.date(date.lastDay())
