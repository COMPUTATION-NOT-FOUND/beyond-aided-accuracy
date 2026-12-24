package pk.roshni.log

/**
 * Final plan section 4, data collection. The two log tables as CSV, the same columns
 * scripts/study_export.py writes over adb, so the analysis reads either. Every value
 * is a name, a number or a time, so nothing needs quoting beyond the empty cell.
 */
object StudyCsv {
    val EVENT_HEADER =
        listOf("id", "session_id", "kind", "at", "mode", "detail", "participant", "condition", "trial", "value")
    val TRIGGER_HEADER =
        listOf(
            "id",
            "session_id",
            "mode",
            "triggered_at",
            "captured_at",
            "frame_delivered",
            "quality_problem",
            "quality_at",
            "tier",
            "phrase",
            "answered_at",
        )

    fun events(rows: List<EventRow>): String =
        table(EVENT_HEADER, rows) {
            listOf(
                it.id,
                it.sessionId,
                it.kind,
                it.at,
                it.mode,
                it.detail,
                it.participant,
                it.condition,
                it.trial,
                it.value,
            )
        }

    fun triggers(rows: List<TriggerRow>): String =
        table(TRIGGER_HEADER, rows) {
            listOf(
                it.id,
                it.sessionId,
                it.mode,
                it.triggeredAt,
                it.capturedAt,
                it.frameDelivered?.let { delivered -> if (delivered) 1 else 0 },
                it.qualityProblem,
                it.qualityAt,
                it.tier,
                it.phrase,
                it.answeredAt,
            )
        }

    private fun <T> table(
        header: List<String>,
        rows: List<T>,
        cells: (T) -> List<Any?>,
    ): String =
        buildString {
            append(header.joinToString(",")).append('\n')
            for (row in rows) append(cells(row).joinToString(",") { it?.toString().orEmpty() }).append('\n')
        }
}
