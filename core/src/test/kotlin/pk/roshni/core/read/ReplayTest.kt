package pk.roshni.core.read

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import pk.roshni.core.expiry.DateCandidate
import pk.roshni.core.expiry.ExpiryDateParser
import java.io.File
import java.time.LocalDate

/**
 * Real OCR lines from the phone clips of 2026-11-06, replayed through the read layer.
 * Rows of the files are frame, confidence, left, top, right, bottom, text.
 *
 * The small file is in the repo. The full run needs the data drive and is skipped without
 * it. It writes what it measures to build/replay-report.txt for the report.
 */
class ReplayTest {
    private val parser = ExpiryDateParser(LocalDate.of(2026, 11, 6))

    private fun parse(lines: Sequence<String>): Map<String, List<PlacedLine>> =
        lines
            .filter { it.isNotBlank() }
            .map { it.split('\t', limit = 7) }
            .groupBy({ it[0] }) {
                PlacedLine(it[6], it[1].toFloat(), it[2].toFloat(), it[3].toFloat(), it[4].toFloat(), it[5].toFloat())
            }.toSortedMap()

    private fun read(lines: List<PlacedLine>) =
        parser.parse(PrintedRows.stampText(PrintedRows.group(lines.filter { it.confidence >= APP_CUT })))

    private fun show(date: DateCandidate?) = date?.let { "${it.year}-${it.month}-${it.day}" } ?: "none"

    @Test
    fun `the frames of a real stamp vote for the true best before date`() {
        val stream = checkNotNull(javaClass.getResourceAsStream("/replay/stamp.tsv"))
        val frames = stream.bufferedReader().useLines { parse(it) }
        val vote = DateVote()
        frames.values.forEach { vote.add(read(it)) }
        assertEquals("2028-3-13", show(vote.reading.best))
        assertTrue(vote.agreed)
    }

    @Test
    fun `full replay measures one frame against a vote`() {
        val file = File(FULL)
        assumeTrue(file.exists())
        val report = StringBuilder()
        val clips = file.useLines { parse(it) }.entries.groupBy { it.key.substringBeforeLast('_') }
        for ((clip, entries) in clips) {
            val single = entries.map { show(read(it.value).best) }
            report.appendLine("$clip frames ${entries.size}")
            report.appendLine("  one frame: " + single.filter { it != "none" }.groupingBy { it }.eachCount())
            val voted = mutableMapOf<String, Int>()
            var windows = 0
            var agreed = 0
            var resets = 0
            var pairs = 0
            var oneRows = 0
            var fusedRows = 0
            var fused = 0
            for (start in 0..entries.size - WINDOW) {
                val window = entries.subList(start, start + WINDOW)
                if (read(window.first().value).isEmpty) continue
                windows += 1
                val vote = DateVote()
                window.forEach { vote.add(read(it.value)) }
                if (vote.agreed) agreed += 1
                voted.merge(show(vote.reading.best), 1, Int::plus)
            }
            for (start in 0..entries.size - WINDOW - 1) {
                val fusion = ReadingFusion()
                entries.subList(start, start + WINDOW).forEach { fusion.add(rows(it.value)) }
                val after = rows(entries[start + WINDOW].value)
                if (fusion.frameCount == 0) continue
                oneRows += rows(entries[start].value).size
                fusedRows += fusion.rows().size
                fused += 1
                if (after.isEmpty()) continue
                pairs += 1
                if (!fusion.sameDocument(after)) resets += 1
            }
            report.appendLine("  vote of $WINDOW: windows $windows agreed $agreed $voted")
            report.appendLine("  next press called a new page: $resets of $pairs")
            report.appendLine("  rows: one frame $oneRows, fused $fusedRows, over $fused windows")
        }
        File("build/replay-report.txt").writeText(report.toString())
    }

    private fun rows(lines: List<PlacedLine>) = PrintedRows.group(lines.filter { it.confidence >= APP_CUT })

    private companion object {
        const val APP_CUT = 0.8f
        const val WINDOW = 4
        const val FULL = "D:/RoshniData/dataset/home/ocr_replay.tsv"
    }
}
