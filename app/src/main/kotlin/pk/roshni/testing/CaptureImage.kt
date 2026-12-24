package pk.roshni.testing

import android.graphics.Bitmap
import android.graphics.Color
import pk.roshni.core.image.RgbaFrame
import java.io.File

/** Testing mode's photo and CSV helpers. */
object CaptureImage {
    private const val LONG_SIDE = 800
    private const val JPEG_QUALITY = 85
    private const val BYTE_MASK = 0xFF

    /** A CSV cell, quoted when it holds a comma, a quote or a line break. */
    fun quote(cell: String): String =
        if (cell.any { it == ',' || it == '"' || it == '\n' }) {
            "\"" + cell.replace("\"", "\"\"") + "\""
        } else {
            cell
        }

    /** Reads CSV text back into rows of cells. Quoted cells may hold commas, quotes and line breaks. */
    fun parse(text: String): List<List<String>> {
        val rows = mutableListOf<List<String>>()
        var row = mutableListOf<String>()
        val cell = StringBuilder()
        var quoted = false
        var i = 0
        while (i < text.length) {
            val c = text[i]
            when {
                quoted && c == '"' && text.getOrNull(i + 1) == '"' -> {
                    cell.append('"')
                    i += 1
                }
                c == '"' -> quoted = !quoted
                quoted -> cell.append(c)
                c == ',' -> {
                    row.add(cell.toString())
                    cell.setLength(0)
                }
                c == '\n' -> {
                    row.add(cell.toString())
                    cell.setLength(0)
                    rows.add(row)
                    row = mutableListOf()
                }
                c != '\r' -> cell.append(c)
            }
            i += 1
        }
        if (cell.isNotEmpty() || row.isNotEmpty()) rows.add(row + cell.toString())
        return rows
    }

    /** The upright frame, shrunk by a whole step so its long side is at most 800 pixels. */
    fun save(
        frame: RgbaFrame,
        file: File,
    ) {
        val w = frame.uprightWidth
        val h = frame.uprightHeight
        val step = maxOf(1, (maxOf(w, h) + LONG_SIDE - 1) / LONG_SIDE)
        val outW = w / step
        val outH = h / step
        val p = frame.pixels
        val colors = IntArray(outW * outH)
        for (y in 0 until outH) {
            for (x in 0 until outW) {
                val i = frame.uprightIndex(x * step, y * step)
                val red = p[i].toInt() and BYTE_MASK
                val green = p[i + 1].toInt() and BYTE_MASK
                val blue = p[i + 2].toInt() and BYTE_MASK
                colors[y * outW + x] = Color.rgb(red, green, blue)
            }
        }
        val bitmap = Bitmap.createBitmap(colors, outW, outH, Bitmap.Config.ARGB_8888)
        file.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, it) }
        bitmap.recycle()
    }
}
