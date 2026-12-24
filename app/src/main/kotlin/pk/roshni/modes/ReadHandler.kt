package pk.roshni.modes

import pk.roshni.core.expiry.DateCandidate
import pk.roshni.core.expiry.ExpiryDateParser
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.read.DateVote
import pk.roshni.core.read.DocumentChunker
import pk.roshni.core.read.PrintedRow
import pk.roshni.core.read.PrintedRows
import pk.roshni.core.read.ReadSession
import pk.roshni.core.read.ReadingFusion
import pk.roshni.core.tier.Tier
import pk.roshni.core.urdu.UrduWords
import pk.roshni.flow.Answer
import pk.roshni.flow.ModeHandler
import pk.roshni.text.TextBlock
import pk.roshni.text.TextSource
import pk.roshni.text.placedLines
import pk.roshni.ui.Mode
import java.time.LocalDate

/** A page held in memory, walked one part at a time. Nothing here reads the camera again. */
interface PageReader {
    /** True while the listener is inside a page of more than one part. */
    val isOpen: Boolean

    /** The last thing said, word for word. */
    fun repeat(): Answer?

    /** The next part, or the finished message, which closes the page. */
    fun next(): Answer

    fun close()
}

/**
 * Reads printed Latin text aloud, a part at a time.
 *
 * One press looks at a few frames, since a hand held pack garbles on one frame what it
 * reads well on the next. [ReadingFusion] joins the rows and [DateVote] decides the date.
 * [DocumentChunker] then cuts the page, so the listener hears the heading and how many
 * parts are left, not everything at once. Repeat and next come from memory, without a new
 * read. A later press on the same page adds to what is known and keeps the listener's place.
 * A press on a different page starts again. That is asked once, on the first frame of a
 * press, since the frames of one press are one page however much the hand moves. Nothing is
 * stored, rules for the text slot still apply.
 *
 * Dates first. A date is spoken before the words, and its row is not said again as
 * text. Only a date that won the vote, never one of two readings.
 *
 * Only trusted words are spoken. Lines under [minConfidence] are dropped and so are words
 * [pk.roshni.core.text.LatinWords] calls noise. A row that is mostly noise goes whole,
 * usually Urdu script or a pattern. A tester heard junk spoken as text on 2026-10-25.
 */
@Suppress("TooManyFunctions") // Small steps of one reading pass, kept together.
class ReadHandler(
    private val text: TextSource,
    private val maxWords: Int = DocumentChunker.PART_WORDS,
    private val today: () -> LocalDate = LocalDate::now,
    private val minConfidence: Float = MIN_CONFIDENCE,
    private val correct: (String) -> List<String> = ::listOf,
) : ModeHandler,
    PageReader {
    override val mode: Mode = Mode.READ

    private var fusion = ReadingFusion()
    private var vote = DateVote()
    private var session: ReadSession? = null
    private var said: Answer? = null
    private var framesThisPress = 0

    /**
     * The page is fused on a worker thread while repeat, next and close come from
     * the main thread. Everything that touches the page takes this lock. The slow text
     * read stays outside it.
     */
    private val lock = Any()

    override val isOpen: Boolean
        get() = synchronized(lock) { session?.let { it.remaining > 0 || it.number > 1 } == true }

    override fun startPress() {
        synchronized(lock) { framesThisPress = 0 }
    }

    override suspend fun answer(frame: RgbaFrame): Answer {
        val blocks = text.read(frame)
        return synchronized(lock) { fuse(blocks) }
    }

    private fun fuse(blocks: List<TextBlock>?): Answer {
        if (framesThisPress == 0) {
            if (blocks == null) return NOT_SURE
            if (blocks.none { it.text.isNotBlank() }) return Answer(Phrase.NO_TEXT, emptyMap(), Tier.LOW)
        }
        val rows = PrintedRows.group(placedLines(blocks.orEmpty()))
        val trusted = rows.mapNotNull(::trustedPart)
        if (framesThisPress == 0 && trusted.isNotEmpty() && !fusion.sameDocument(trusted)) close()
        framesThisPress += 1
        fusion.add(trusted)
        val parser = ExpiryDateParser(today())
        vote.add(parser.parse(PrintedRows.stampText(rows)))
        val answer = spoken(parser)
        said = answer
        val nothingYet = fusion.frameCount == 0 && vote.reading.isEmpty
        return answer.copy(wantsMore = !settled() && !nothingYet && framesThisPress < MOST_FRAMES)
    }

    override fun repeat(): Answer? = synchronized(lock) { said }

    override fun next(): Answer =
        synchronized(lock) {
            val text = session?.next()
            if (text == null) {
                close()
                Answer(Phrase.READ_FINISHED, emptyMap(), Tier.HIGH)
            } else {
                partAnswer(text).also { said = it }
            }
        }

    override fun close() {
        synchronized(lock) {
            fusion = ReadingFusion()
            vote = DateVote()
            session = null
            said = null
            framesThisPress = 0
        }
    }

    private fun trustedPart(row: PrintedRow): PrintedRow? {
        val lines = row.lines.filter { it.confidence >= minConfidence }
        return if (lines.isEmpty()) null else PrintedRow(lines)
    }

    /** Enough has been seen when two frames agree on the date, or on most of the page. */
    private fun settled(): Boolean =
        if (vote.reading.isEmpty) {
            fusion.frameCount >= MIN_FRAMES && fusion.supported() >= ENOUGH_SUPPORT
        } else {
            vote.agreed
        }

    private fun spoken(parser: ExpiryDateParser): Answer {
        val date = vote.reading.best
        val rows = fusion.rows().filterNot { date != null && holdsDate(parser, it, date) }
        val document = DocumentChunker.chunk(rows, maxWords, correct)
        if (document.parts.isNotEmpty()) {
            session?.refine(document) ?: run { session = ReadSession(document) }
        }
        val tier = if (settled()) Tier.HIGH else Tier.MEDIUM
        val place = session
        return when {
            place == null && date != null -> Answer(Phrase.DATE_READS, dateArgs(date), tier)
            place == null -> NOT_SURE
            place.number > 1 -> partAnswer(place.current)
            else -> firstAnswer(place, date, tier)
        }
    }

    private fun firstAnswer(
        place: ReadSession,
        date: DateCandidate?,
        tier: Tier,
    ): Answer {
        val args = mapOf("text" to place.current)
        val more = mapOf("count" to UrduWords.number(place.remaining))
        return when {
            place.onSummary && date != null ->
                Answer(Phrase.DATE_THEN_SUMMARY, args + more + ("date" to spokenDate(date)), tier)
            place.onSummary -> Answer(Phrase.SUMMARY_READS, args + more, tier)
            date != null && place.remaining > 0 ->
                Answer(Phrase.DATE_THEN_TEXT_MORE, args + more + ("date" to spokenDate(date)), tier)
            date != null -> Answer(Phrase.DATE_THEN_TEXT, args + ("date" to spokenDate(date)), tier)
            place.remaining > 0 -> Answer(Phrase.TEXT_READS_MORE, args + more, tier)
            else -> Answer(Phrase.TEXT_READS, args, tier)
        }
    }

    /**
     * A later part is only its words. The part number said before them, "hissa
     * paanch", was heard as part of the label and confused testers.
     */
    private fun partAnswer(text: String): Answer = Answer(Phrase.PART_READS, mapOf("text" to text), Tier.HIGH)

    private fun dateArgs(date: DateCandidate) =
        mapOf("date" to spokenDate(date), "relative" to UrduWords.relative(date.lastDay(), today()))

    private companion object {
        const val MIN_CONFIDENCE = 0.6f
        const val MOST_FRAMES = 4
        const val MIN_FRAMES = 2
        const val ENOUGH_SUPPORT = 0.6f
        val NOT_SURE = Answer(Phrase.NOT_SURE_TRY_AGAIN, emptyMap(), Tier.LOW)

        /** The row the date came from, or a misread of it. A manufacture date beside it stays as text. */
        fun holdsDate(
            parser: ExpiryDateParser,
            row: PrintedRow,
            date: DateCandidate,
        ): Boolean = parser.parse(row.text).candidates.any { it.label == date.label || it.lastDay() == date.lastDay() }
    }
}
