package pk.roshni.log

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.async
import kotlinx.coroutines.launch
import pk.roshni.core.quality.QualityProblem
import pk.roshni.flow.Answer
import pk.roshni.flow.CaptureFlow
import pk.roshni.ui.Mode
import java.util.UUID

/**
 * Writes one row per trigger as the flow reports events. Only names and times cross
 * into the database. The answer's slot values, which may hold a date or a product
 * name, are never touched.
 */
class SessionLogger(
    private val dao: TriggerDao,
    private val scope: CoroutineScope,
    private val clock: () -> Long = System::currentTimeMillis,
) : CaptureFlow.Listener {
    val sessionId: String = UUID.randomUUID().toString()
    private var current: TriggerRow? = null
    private var currentId: Deferred<Long>? = null

    override fun onTrigger(mode: Mode) {
        val row = TriggerRow(sessionId = sessionId, mode = mode.name, triggeredAt = clock())
        current = row
        currentId = scope.async { dao.insert(row) }
    }

    override fun onCapture(
        mode: Mode,
        delivered: Boolean,
    ) = amend { it.copy(capturedAt = clock(), frameDelivered = delivered) }

    override fun onQuality(
        mode: Mode,
        problem: QualityProblem?,
    ) = amend { it.copy(qualityAt = clock(), qualityProblem = problem?.name) }

    override fun onAnswer(
        mode: Mode,
        answer: Answer,
    ) = amend { it.copy(answeredAt = clock(), tier = answer.tier.name, phrase = answer.phrase.name) }

    /** Later stages wait for the insert, so a fast sequence of events cannot lose an update. */
    private fun amend(change: (TriggerRow) -> TriggerRow) {
        val row = current ?: return
        val id = currentId ?: return
        val updated = change(row)
        current = updated
        scope.launch { dao.update(updated.copy(id = id.await())) }
    }
}
