package pk.roshni.log

import android.content.Intent
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import pk.roshni.ui.Mode

/** What happened. Stored as the enum name. */
enum class EventKind {
    STUDY_START,
    TRIAL_START,
    TRIAL_END,
    MODE_STEP,
    MODE_TAP,
    HELP,
    SPEECH_START,
    SPEECH_END,
    VIBRATION,
    CRASH,

    /** A device reading, detail BATTERY_PCT, MEMORY_MB or AIRPLANE_MODE, value the number. Metric 16. */
    DEVICE,
}

/** The feedback condition of the experiment, final plan section 5.1. A is audio only, B adds vibration. */
enum class Condition { AUDIO_ONLY, AUDIO_HAPTIC }

/**
 * Backlog One row per study event, next to the trigger rows of
 *
 * Same rule as TriggerRow. Every column is a time, a number or an enum name, never
 * free text and never an image. [detail] holds a Phrase, pattern or Throwable class
 * name. Every row carries the participant, condition and trial, so the export needs
 * no join to know which trial an event belongs to.
 */
@Entity(tableName = "events")
data class EventRow(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    @ColumnInfo(name = "session_id") val sessionId: String,
    /** EventKind enum name. */
    val kind: String,
    val at: Long,
    /** Mode enum name. */
    val mode: String? = null,
    /** Enum or class name only. */
    val detail: String? = null,
    val participant: Int? = null,
    /** Condition enum name. */
    val condition: String,
    val trial: Int? = null,
    /** A number for DEVICE rows, version 3. */
    val value: Long? = null,
)

@Dao
interface EventDao {
    @Insert
    suspend fun insert(row: EventRow): Long

    @Query("SELECT * FROM events ORDER BY id")
    suspend fun all(): List<EventRow>

    @Query("DELETE FROM events")
    suspend fun deleteAll()
}

/**
 * Backlog Records study events and keeps the trial count.
 *
 * The observer sets the participant and condition when starting the app over the
 * cable, see study/README.md, and marks each trial start and end with a long press on
 * the camera window. The participant never touches either. Outside a study the participant
 * is null and the condition is audio plus haptics, the normal app.
 *
 * [device] reads battery, memory and network. It is logged at the start of a block and
 * at both edges of every trial, so metric 16 needs no observer.
 */
class StudyLogger(
    private val dao: EventDao,
    private val scope: CoroutineScope,
    private val sessionId: String,
    val participant: Int? = null,
    val condition: Condition = Condition.AUDIO_HAPTIC,
    private val clock: () -> Long = System::currentTimeMillis,
    private val device: () -> Map<String, Long> = { emptyMap() },
) {
    val inStudy: Boolean get() = participant != null

    @Volatile
    var trial = 0
        private set

    @Volatile
    var trialRunning = false
        private set

    init {
        if (inStudy) {
            record(EventKind.STUDY_START)
            recordDevice()
        }
    }

    fun record(
        kind: EventKind,
        mode: Mode? = null,
        detail: String? = null,
    ) {
        val row = row(kind, mode, detail)
        scope.launch { dao.insert(row) }
    }

    /** Starts the next trial, or ends the one running. */
    fun markTrial() {
        if (trialRunning) {
            record(EventKind.TRIAL_END)
            recordDevice()
            trialRunning = false
        } else {
            trial += 1
            trialRunning = true
            record(EventKind.TRIAL_START)
            recordDevice()
        }
    }

    fun recordNumber(
        kind: EventKind,
        detail: String,
        value: Long,
    ) {
        val row = row(kind, null, detail).copy(value = value)
        scope.launch { dao.insert(row) }
    }

    private fun recordDevice() {
        for ((name, value) in device()) recordNumber(EventKind.DEVICE, name, value)
    }

    /** For the crash handler. Writes before the process dies, waiting at most a second. */
    fun recordCrash(error: Throwable) {
        val row = row(EventKind.CRASH, null, error.javaClass.simpleName)
        runBlocking { withTimeoutOrNull(CRASH_WAIT_MS) { dao.insert(row) } }
    }

    /** One line for the observer, drawn on the camera window. */
    fun statusLine(): String? =
        participant?.let {
            val state = if (trialRunning) "running" else "stopped"
            "P$it · ${condition.name} · trial $trial $state · hold here to mark"
        }

    private fun row(
        kind: EventKind,
        mode: Mode?,
        detail: String?,
    ) = EventRow(
        sessionId = sessionId,
        kind = kind.name,
        at = clock(),
        mode = mode?.name,
        detail = detail,
        participant = participant,
        condition = condition.name,
        trial = if (trialRunning || kind == EventKind.TRIAL_END) trial else null,
    )

    companion object {
        const val EXTRA_PARTICIPANT = "participant"
        const val EXTRA_CONDITION = "condition"
        private const val CRASH_WAIT_MS = 1_000L

        /** Reads the observer's launch extras. A missing or unknown condition means the normal app. */
        fun fromIntent(
            intent: Intent?,
            dao: EventDao,
            scope: CoroutineScope,
            sessionId: String,
            device: () -> Map<String, Long> = { emptyMap() },
        ): StudyLogger {
            val participant = intent?.getIntExtra(EXTRA_PARTICIPANT, -1)?.takeIf { it > 0 }
            val condition =
                intent?.getStringExtra(EXTRA_CONDITION)?.let { name ->
                    Condition.entries.firstOrNull { it.name == name }
                } ?: Condition.AUDIO_HAPTIC
            return StudyLogger(dao, scope, sessionId, participant, condition, device = device)
        }
    }
}
