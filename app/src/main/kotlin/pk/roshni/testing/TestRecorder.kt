package pk.roshni.testing

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import pk.roshni.core.image.RgbaFrame
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.phrase.Spoken
import pk.roshni.core.quality.FrameQuality
import pk.roshni.core.quality.QualityProblem
import pk.roshni.core.tier.HapticCue
import pk.roshni.flow.Answer
import pk.roshni.flow.CaptureFlow
import pk.roshni.ui.Mode
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicInteger

/**
 * Testing mode. While [enabled], every capture keeps its photo and a CSV row with
 * what each model saw, its scores, what Roshni said, how sure it was and how long it took.
 * Counts of sure, maybe and not sure answers are kept for the screen, so the observer can
 * write the capture number on the paper sheet. Each row also carries the condition, audio
 * only when vibration is off, and the battery, memory and airplane mode readings.
 *
 * Study mode. A [participant] number files everything under its own folder, P01 and
 * so on. Each row also has the time from press to photo, the time the models took and the
 * words Roshni said. Every tap, key, screen and spoken phrase goes to an action log, and a
 * picture of the screen is kept for each capture. This is the backup for sessions where
 * audio or video recording is refused.
 *
 * Each row also has the vibration cue, the photo size, the four quality numbers
 * and the spoken language. Photos that end in a retake are kept too, and a cancelled
 * capture keeps its row, The last two columns, correct and observer_note, are left
 * empty for the observer, because the app cannot know the right answer.
 *
 * With no participant set nothing is kept at all. If the folder is removed
 * it is made again with the next row.
 *
 * Off by default and never on for a normal user. Photos may show a participant's home or
 * papers. They are kept in the app's private folder and, copied to Download as the
 * session goes, so testing mode goes on only after consent. Consent must say photos are
 * kept, final plan section 4.
 */
@Suppress("TooManyFunctions") // One function per listener event, plus the files.
class TestRecorder(
    private val dir: File,
    private val scope: CoroutineScope,
    private val clock: () -> Long = System::currentTimeMillis,
    private val io: CoroutineDispatcher = Dispatchers.IO,
    private val vibrationOn: () -> Boolean = { true },
    private val device: () -> Map<String, Long> = { emptyMap() },
    private val phone: () -> String = { "" },
    private val overlay: (File) -> Unit = {},
    private val onStored: () -> Unit = {},
) : CaptureFlow.Listener {
    @Volatile
    var enabled = false

    /**
     * Whose folder the data goes to. Counts follow the folder. 0 is nobody,
     * the team trying the app, and nothing is kept for it.
     */
    @Volatile
    var participant = 0
        set(value) {
            field = value
            restore()
        }

    /** True when captures and actions are being kept: testing is on and a participant is set. */
    val recording: Boolean get() = enabled && participant != 0

    var cancelled by mutableIntStateOf(0)
        private set

    var captures by mutableIntStateOf(0)
        private set
    var sure by mutableIntStateOf(0)
        private set
    var maybe by mutableIntStateOf(0)
        private set
    var notSure by mutableIntStateOf(0)
        private set
    var retake by mutableIntStateOf(0)
        private set

    /** Counts carry on from captures not yet exported, so numbers on paper stay unique after a restart. */
    fun restore() {
        val kinds =
            try {
                val rows =
                    File(
                        base(participant),
                        CSV,
                    ).takeIf { it.exists() }?.let { CaptureImage.parse(it.readText()) }
                val kind = HEADER.indexOf("kind")
                rows.orEmpty().drop(1).map { row -> Kind.entries.firstOrNull { it.name == row.getOrNull(kind) } }
            } catch (
                @Suppress("TooGenericExceptionCaught") error: Exception,
            ) {
                // A damaged file must not stop the app from opening.
                android.util.Log.w(TAG, "restore failed", error)
                emptyList()
            }
        captures = kinds.size
        sure = kinds.count { it == Kind.SURE }
        maybe = kinds.count { it == Kind.MAYBE }
        notSure = kinds.count { it == Kind.NOT_SURE }
        retake = kinds.count { it == Kind.RETAKE }
        cancelled = kinds.count { it == Kind.CANCELLED }
    }

    @Volatile
    private var session = stamp()
    private val lock = Any()
    private val order = AtomicInteger(0)

    /** Capture rows handed to the writer and not yet on disk. */
    private val pending = AtomicInteger(0)
    private var current: Record? = null

    private fun stamp(): String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date(clock()))

    private fun base(who: Int): File = if (who == 0) dir else File(dir, tag(who))

    /**
     * The data folder was removed while the app ran. Counts start again from what
     * is on disk, and a new session name keeps new file names apart from the removed ones.
     * The folders come back by themselves with the next row.
     */
    private fun recover() {
        if (captures == 0 || pending.get() != 0) return
        if (File(base(participant), CSV).exists()) return
        restore()
        session = stamp()
    }

    /** One line for the camera window while testing. */
    fun statusLine(): String? =
        when {
            !enabled -> null
            participant == 0 -> "TESTING · no participant · nothing is saved"
            else ->
                "TESTING · capture $captures · sure $sure · maybe $maybe · not sure $notSure · " +
                    "retake $retake · cancelled $cancelled · ${tag(participant)}"
        }

    /** Called by the recording wrappers with one model's view of the current frame. */
    fun model(text: String) {
        if (!recording) return
        synchronized(lock) { current?.models?.add(text) }
    }

    /**
     * One row in the action log: a tap, a key, a screen, a spoken phrase or an error.
     * The order column keeps rows in the order they happened when times are equal.
     */
    fun action(
        event: String,
        detail: String,
    ) {
        if (!recording) return
        val who = participant
        val row =
            listOf(
                clock().toString(),
                order.incrementAndGet().toString(),
                tag(who),
                session,
                captures.toString(),
                event,
                flat(detail),
            )
        scope.launch(io) {
            guarded("action") {
                synchronized(CSV_LOCK) {
                    val file = File(base(who).apply { mkdirs() }, ACTIONS)
                    if (!file.exists()) file.writeText(ACTION_HEADER.joinToString(",") + "\n")
                    file.appendText(row.joinToString(",") { CaptureImage.quote(it) } + "\n")
                }
            }
        }
    }

    override fun onTrigger(mode: Mode) {
        if (!recording) return
        guarded("recover") { recover() }
        synchronized(lock) { current = Record(mode, clock(), vibrationOn(), device(), participant) }
    }

    override fun onFrame(
        mode: Mode,
        frame: RgbaFrame,
    ) {
        if (!recording) return
        synchronized(lock) {
            current?.let {
                if (it.frameAt == null) it.frameAt = clock()
                it.frame = frame
            }
        }
    }

    override fun onQuality(
        mode: Mode,
        problem: QualityProblem?,
    ) {
        if (!recording) return
        synchronized(lock) { current?.problem = problem }
    }

    override fun onAnswer(
        mode: Mode,
        answer: Answer,
    ) {
        if (!recording) return
        synchronized(lock) {
            current?.let {
                if (it.answerAt == null) it.answerAt = clock()
                it.tier = answer.tier.name
                it.args = answer.args
            }
        }
    }

    override fun onSaid(
        mode: Mode,
        phrase: Phrase,
        args: Map<String, String>,
    ) {
        if (!recording) return
        val text = runCatching { phrase.render(args) }.getOrDefault(phrase.name)
        synchronized(lock) { current?.saidText = flat(text) }
    }

    /** A capture that failed keeps its stack trace, so the cause can be found after the session. */
    override fun onError(
        mode: Mode,
        error: Exception,
    ) {
        if (!recording) return
        val who = participant
        action("error", "${mode.name} ${error.javaClass.simpleName}: ${error.message.orEmpty()}")
        scope.launch(io) { guarded("error file") { trace(File(base(who), "errors"), "error", error, clock()) } }
    }

    override fun onOutcome(
        mode: Mode,
        phrase: Phrase,
        cue: HapticCue,
    ) {
        if (!recording) return
        val record = synchronized(lock) { current.also { current = null } } ?: return
        store(record, phrase, record.kind(cue), cue)
    }

    /**
     * The capture in hand was cancelled by the user. It keeps its row, its photo if
     * one was taken and what the models had said so far, and counts as cancelled.
     */
    fun cancelled() {
        if (!recording) return
        val record = synchronized(lock) { current.also { current = null } } ?: return
        record.saidText = runCatching { Phrase.CANCELLED.render(emptyMap()) }.getOrDefault(Phrase.CANCELLED.name)
        store(record, Phrase.CANCELLED, Kind.CANCELLED, null)
    }

    private fun store(
        record: Record,
        phrase: Phrase,
        kind: Kind,
        cue: HapticCue?,
    ) {
        captures += 1
        when (kind) {
            Kind.SURE -> sure += 1
            Kind.MAYBE -> maybe += 1
            Kind.NOT_SURE -> notSure += 1
            Kind.RETAKE -> retake += 1
            Kind.CANCELLED -> cancelled += 1
        }
        val row = Row(captures, session, phrase, kind, cue?.name.orEmpty(), clock() - record.pressedAt)
        guarded("overlay") { overlay(File(base(record.participant), row.shot)) }
        pending.incrementAndGet()
        scope.launch(io) {
            try {
                guarded("capture row") { write(record, row) }
            } finally {
                pending.decrementAndGet()
            }
            // The shared folder is brought up to date after each capture.
            guarded("stored") { onStored() }
        }
    }

    /** What is fixed about a capture the moment it ends. */
    private class Row(
        val number: Int,
        val session: String,
        val phrase: Phrase,
        val kind: Kind,
        val cue: String,
        val answeredMs: Long,
    ) {
        private val name = "${session}_${"%04d".format(number)}.jpg"
        val shot = "overlays/$name"
        val image = "images/$name"
    }

    private fun write(
        record: Record,
        made: Row,
    ) {
        val number = made.number
        val session = made.session
        val phrase = made.phrase
        val kind = made.kind
        val answeredMs = made.answeredMs
        val shot = made.shot
        val root = base(record.participant)
        File(root, "images").mkdirs()
        val image = record.frame?.let { frame -> made.image.also { CaptureImage.save(frame, File(root, it)) } }
        // The numbers the quality gate worked from, so cut points can be tuned later.
        val measures = record.frame?.let { runCatching { FrameQuality().measure(it.luma()) }.getOrNull() }
        val csv = File(root, CSV)
        val row =
            listOf(
                session,
                number.toString(),
                record.pressedAt.toString(),
                record.mode.name,
                if (record.vibration) "AUDIO_HAPTIC" else "AUDIO_ONLY",
                answeredMs.toString(),
                record.problem?.name.orEmpty(),
                record.tier.orEmpty(),
                kind.name,
                phrase.name,
                record.args.entries.joinToString("; ") { "${it.key}=${it.value}" },
                record.models.joinToString(" | "),
                image.orEmpty(),
                record.device["BATTERY_PCT"]?.toString().orEmpty(),
                record.device["MEMORY_MB"]?.toString().orEmpty(),
                record.device["AIRPLANE_MODE"]?.toString().orEmpty(),
                tag(record.participant),
                record.frameAt?.let { (it - record.pressedAt).toString() }.orEmpty(),
                record.recogniseMs()?.toString().orEmpty(),
                record.saidText,
                shot,
                made.cue,
                record.frame
                    ?.width
                    ?.toString()
                    .orEmpty(),
                record.frame
                    ?.height
                    ?.toString()
                    .orEmpty(),
                measures?.meanLuma.cell(),
                measures?.saturatedFraction.cell(),
                measures?.sharpness.cell(),
                measures?.contrast.cell(),
                Spoken.language.name,
                // The app cannot know the right answer. The observer fills these two.
                "",
                "",
            )
        synchronized(CSV_LOCK) {
            // The phone and its vibration facts, so a felt nothing note can be explained.
            phone().takeIf { it.isNotEmpty() }?.let { File(root, PHONE).writeText(it) }
            if (!csv.exists()) csv.writeText(HEADER.joinToString(",") + "\n")
            csv.appendText(row.joinToString(",") { CaptureImage.quote(it) } + "\n")
        }
    }

    /** Files waiting to be exported, each folder's capture CSV first. */
    fun files(): List<File> =
        dir
            .walkTopDown()
            .filter { it.isFile }
            .sortedWith(compareBy({ it.name != CSV }, { it.path }))
            .toList()

    /** After a successful export. Counts on screen start again. */
    fun clear() {
        dir.deleteRecursively()
        captures = 0
        sure = 0
        maybe = 0
        notSure = 0
        retake = 0
        cancelled = 0
    }

    /** Logging is a helper. Its own failure, a full disk for one, must never reach the user. */
    private inline fun guarded(
        what: String,
        block: () -> Unit,
    ) {
        try {
            block()
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            android.util.Log.w(TAG, "$what failed", error)
        }
    }

    private class Record(
        val mode: Mode,
        val pressedAt: Long,
        val vibration: Boolean,
        val device: Map<String, Long>,
        val participant: Int,
    ) {
        var frame: RgbaFrame? = null
        var frameAt: Long? = null
        var answerAt: Long? = null
        var problem: QualityProblem? = null
        var tier: String? = null
        var args: Map<String, String> = emptyMap()
        var saidText = ""
        val models = mutableListOf<String>()

        /** From the photo arriving to the first answer from the models. */
        fun recogniseMs(): Long? {
            val from = frameAt ?: return null
            val to = answerAt ?: return null
            return to - from
        }

        /** A bad photo is a retake. Otherwise the cue says sure, and a hedged tier says maybe. */
        fun kind(cue: HapticCue): Kind =
            when {
                problem != null || frame == null -> Kind.RETAKE
                cue == HapticCue.HIGH -> Kind.SURE
                cue == HapticCue.MEDIUM || tier == "MEDIUM" -> Kind.MAYBE
                else -> Kind.NOT_SURE
            }
    }

    /** What the capture counts as on screen and in the CSV. */
    enum class Kind { SURE, MAYBE, NOT_SURE, RETAKE, CANCELLED }

    companion object {
        const val CSV = "captures.csv"
        const val ACTIONS = "actions.csv"
        const val PHONE = "device.txt"
        private const val TAG = "TestRecorder"

        /** New columns go at the end, so older analysis that reads by position still works. */
        val HEADER =
            listOf(
                "session",
                "capture",
                "pressed_at",
                "mode",
                "condition",
                "press_to_answer_ms",
                "quality_problem",
                "tier",
                "kind",
                "phrase",
                "said",
                "models",
                "image",
                "battery_pct",
                "memory_mb",
                "airplane_mode",
                "participant",
                "press_to_frame_ms",
                "recognise_ms",
                "said_text",
                "overlay",
                "cue",
                "frame_w",
                "frame_h",
                "mean_luma",
                "saturated_fraction",
                "sharpness",
                "contrast",
                "language",
                "correct",
                "observer_note",
            )
        val ACTION_HEADER = listOf("time_ms", "order", "participant", "session", "capture", "event", "detail")
        private val CSV_LOCK = Any()

        /** P03 for participant 3, and an empty cell for nobody. */
        fun tag(who: Int): String = if (who == 0) "" else "P%02d".format(who)

        private fun flat(text: String): String = text.replace('\n', ' ').replace('\r', ' ')

        private fun Double?.cell(): String = this?.let { "%.4f".format(Locale.US, it) }.orEmpty()

        /** Writes [error]'s stack trace to a new file in [folder]. Used for caught errors and crashes. */
        fun trace(
            folder: File,
            name: String,
            error: Throwable,
            now: Long = System.currentTimeMillis(),
        ) {
            folder.mkdirs()
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date(now))
            val text = StringWriter().also { error.printStackTrace(PrintWriter(it)) }.toString()
            File(folder, "${name}_$stamp.txt").writeText(text)
        }
    }
}
