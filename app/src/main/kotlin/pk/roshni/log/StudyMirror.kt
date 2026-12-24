package pk.roshni.log

import android.content.ContentValues
import android.content.Context
import android.content.SharedPreferences
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import androidx.annotation.RequiresApi
import androidx.core.net.toUri
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

/**
 * Keeps a copy of the testing data where the researcher can reach it, as the
 * session goes. The app's private folder [root] stays the master copy. This class copies
 * each file in it to one shared folder, with a folder per participant:
 *
 *     Roshni study / Participant 1 / captures.csv, actions.csv, images, overlays
 *     Roshni study / Participant 2 / ...
 *     Roshni study / No participant / ...
 *     Roshni study / log / events.csv, triggers.csv
 *
 * Nothing is ever deleted from either side, so going back to a participant adds to the
 * same folder. A file is copied once. A file that grew, a CSV, is written again in place.
 * [index] remembers what was copied, so nothing is matched by name.
 */
class StudyMirror(
    private val root: File,
    private val store: Store,
    private val index: SharedPreferences,
    private val io: CoroutineDispatcher = Dispatchers.IO,
) {
    /** Where the copies go. A handle is whatever the store needs to find a copy again. */
    interface Store {
        /** Makes a new copy of [source] named [name] in [folder]. Returns its handle. */
        fun create(
            folder: String,
            name: String,
            mime: String,
            source: File,
        ): String

        /** Writes [source] over the copy at [handle]. False when that copy is gone. */
        fun rewrite(
            handle: String,
            source: File,
        ): Boolean

        fun exists(handle: String): Boolean
    }

    private val lock = Mutex()

    /**
     * Copies what is new or has grown. With [verify] it also looks for copies that were
     * deleted from the shared folder and makes them again. Returns how many capture photos
     * the master copy holds. Throws after trying every file when any of them failed.
     */
    suspend fun sync(verify: Boolean = false): Int =
        withContext(io) {
            lock.withLock {
                // One copy found missing means the shared folder may have been removed.
                // The pass then looks at every copy, so the whole folder is made again.
                if (pass(verify)) pass(verify = true)
                root.walkTopDown().count { it.isFile && it.extension == "jpg" && it.parentFile?.name == "images" }
            }
        }

    /** One pass over the master copy. True when a copy was found missing. */
    private fun pass(verify: Boolean): Boolean {
        val files = root.walkTopDown().filter { it.isFile }.toList()
        val edit = index.edit()
        var failed = 0
        var missing = false
        try {
            for (file in files) {
                try {
                    if (copy(file, verify, edit)) missing = true
                } catch (
                    @Suppress("TooGenericExceptionCaught") error: Exception,
                ) {
                    failed += 1
                    Log.w(TAG, "not copied ${file.name}", error)
                }
            }
        } finally {
            edit.apply()
        }
        if (failed > 0) throw IOException("$failed files not copied")
        return missing && !verify
    }

    /** Copies one file if needed. True when its earlier copy was gone. */
    private fun copy(
        file: File,
        verify: Boolean,
        edit: SharedPreferences.Editor,
    ): Boolean {
        val relative = file.relativeTo(root).invariantSeparatorsPath
        val size = file.length()
        val entry = index.getString(relative, null)
        val handle = entry?.substringBeforeLast(SPLIT)
        var missing = false
        if (handle != null) {
            val known = entry.substringAfterLast(SPLIT).toLongOrNull()
            if (known == size && (!verify || store.exists(handle))) return false
            // A master file that shrank was made again after the private folder was
            // removed. It gets a new copy and the old one is kept as it was.
            val shrank = known != null && size < known
            if (!shrank && store.rewrite(handle, file)) {
                edit.putString(relative, "$handle$SPLIT$size")
                return false
            }
            missing = !shrank
        }
        val (folder, name) = target(relative)
        val made = store.create(folder, name, mime(file), file)
        edit.putString(relative, "$made$SPLIT$size")
        return missing
    }

    companion object {
        private const val TAG = "StudyMirror"
        private const val SPLIT = '|'
        private val PARTICIPANT = Regex("""P(\d\d)""")
        private val SHARED = setOf("crashes", "log")
        const val NOBODY = "No participant"

        /**
         * The shared sub folder and file name for a path inside the private folder. P03
         * becomes Participant 3, crashes and log stay as they are, and the rest is the
         * data of nobody. Pure.
         */
        fun target(relative: String): Pair<String, String> {
            val parts = relative.split('/')
            val first = parts.first()
            val number =
                PARTICIPANT
                    .matchEntire(first)
                    ?.groupValues
                    ?.get(1)
                    ?.toInt()
            val folders =
                when {
                    parts.size == 1 -> listOf(NOBODY)
                    number != null -> listOf("Participant $number") + parts.subList(1, parts.size - 1)
                    first in SHARED -> parts.dropLast(1)
                    else -> listOf(NOBODY) + parts.dropLast(1)
                }
            return folders.joinToString("/") to parts.last()
        }

        fun mime(file: File): String =
            when (file.extension) {
                "jpg" -> "image/jpeg"
                "csv" -> "text/csv"
                else -> "text/plain"
            }

        /** The shared folder's name. The side by side build gets its own. */
        fun folderName(packageName: String): String =
            if (packageName.endsWith(".y26")) "Roshni study y26" else "Roshni study"

        /** Download on Android 10 and later, the app's own external folder before that. */
        fun storeFor(
            context: Context,
            folder: String,
        ): Store =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                DownloadsStore(context, folder)
            } else {
                FolderStore(File(context.getExternalFilesDir(null), folder))
            }
    }
}

/** Copies into Download through MediaStore, which needs no permission for the app's own files. */
@RequiresApi(Build.VERSION_CODES.Q)
class DownloadsStore(
    private val context: Context,
    private val folder: String,
) : StudyMirror.Store {
    private val resolver get() = context.contentResolver

    override fun create(
        folder: String,
        name: String,
        mime: String,
        source: File,
    ): String {
        val values =
            ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, name)
                put(MediaStore.Downloads.MIME_TYPE, mime)
                put(
                    MediaStore.Downloads.RELATIVE_PATH,
                    "${Environment.DIRECTORY_DOWNLOADS}/${this@DownloadsStore.folder}/$folder",
                )
            }
        val uri =
            checkNotNull(resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)) {
                "could not create $name"
            }
        if (!write(uri, source, "w")) {
            resolver.delete(uri, null, null)
            throw IOException("could not write $name")
        }
        return uri.toString()
    }

    override fun rewrite(
        handle: String,
        source: File,
    ): Boolean = write(handle.toUri(), source, "wt")

    override fun exists(handle: String): Boolean =
        try {
            resolver.query(handle.toUri(), arrayOf(MediaStore.Downloads._ID), null, null, null).use {
                it != null && it.count > 0
            }
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.w("StudyMirror", "lookup failed", error)
            false
        }

    private fun write(
        uri: Uri,
        source: File,
        mode: String,
    ): Boolean =
        try {
            val out = resolver.openOutputStream(uri, mode)
            if (out == null) {
                false
            } else {
                out.use { target -> source.inputStream().use { it.copyTo(target) } }
                true
            }
        } catch (
            @Suppress("TooGenericExceptionCaught") error: Exception,
        ) {
            Log.w("StudyMirror", "write failed", error)
            false
        }
}

/** Copies into a plain folder. Used before Android 10, and by tests. */
class FolderStore(
    private val base: File,
) : StudyMirror.Store {
    override fun create(
        folder: String,
        name: String,
        mime: String,
        source: File,
    ): String {
        val dir = File(base, folder).apply { mkdirs() }
        // An older copy with the same name is kept. The new one gets a number, as Download does.
        val stem = name.substringBeforeLast('.')
        val dot = name.substringAfterLast('.', "").let { if (it.isEmpty()) "" else ".$it" }
        val target =
            generateSequence(1) { it + 1 }
                .map { if (it == 1) File(dir, name) else File(dir, "$stem ($it)$dot") }
                .first { !it.exists() }
        source.copyTo(target)
        return target.absolutePath
    }

    override fun rewrite(
        handle: String,
        source: File,
    ): Boolean {
        val target = File(handle)
        if (!target.isFile) return false
        source.copyTo(target, overwrite = true)
        return true
    }

    override fun exists(handle: String): Boolean = File(handle).isFile
}
