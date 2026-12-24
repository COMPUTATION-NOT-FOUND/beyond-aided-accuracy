package pk.roshni.log

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.io.IOException

/** D-087. The shared copy of the testing data, with a plain folder standing in for Download. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class StudyMirrorTest {
    @get:Rule
    val temp = TemporaryFolder()

    private val context: Context = ApplicationProvider.getApplicationContext()

    private fun put(
        root: File,
        path: String,
        text: String,
    ) = File(root, path).apply {
        parentFile?.mkdirs()
        writeText(text)
    }

    private fun mirror(
        root: File,
        store: StudyMirror.Store,
        name: String,
    ): StudyMirror {
        val index = context.getSharedPreferences(name, Context.MODE_PRIVATE)
        index.edit().clear().commit()
        return StudyMirror(root, store, index, Dispatchers.Unconfined)
    }

    @Test
    fun pathsMapToAFolderPerParticipant() {
        assertEquals("Participant 3/images" to "a.jpg", StudyMirror.target("P03/images/a.jpg"))
        assertEquals("Participant 12" to "captures.csv", StudyMirror.target("P12/captures.csv"))
        assertEquals("No participant" to "captures.csv", StudyMirror.target("captures.csv"))
        assertEquals("No participant/images" to "a.jpg", StudyMirror.target("images/a.jpg"))
        assertEquals("crashes" to "c.txt", StudyMirror.target("crashes/c.txt"))
        assertEquals("log" to "events.csv", StudyMirror.target("log/events.csv"))
        assertEquals("Roshni study y26", StudyMirror.folderName("pk.roshni.y26"))
        assertEquals("Roshni study", StudyMirror.folderName("pk.roshni"))
    }

    @Test
    fun copiesOnceRewritesWhatGrewAndKeepsEarlierParticipants() =
        runBlocking {
            val root = temp.newFolder("private")
            val out = temp.newFolder("shared")
            val mirror = mirror(root, FolderStore(out), "mirror_a")
            val csv = put(root, "P01/captures.csv", "one\n")
            put(root, "P01/images/s_0001.jpg", "photo")
            put(root, "P01/overlays/s_0001.jpg", "screen")
            assertEquals(1, mirror.sync())
            assertEquals("one\n", File(out, "Participant 1/captures.csv").readText())
            assertEquals("photo", File(out, "Participant 1/images/s_0001.jpg").readText())

            // A second participant, then back to the first. Both folders stay.
            put(root, "P02/captures.csv", "other\n")
            put(root, "P02/images/s_0001.jpg", "photo")
            csv.appendText("two\n")
            put(root, "P01/images/s_0002.jpg", "photo")
            assertEquals(3, mirror.sync())
            assertEquals("one\ntwo\n", File(out, "Participant 1/captures.csv").readText())
            assertEquals("other\n", File(out, "Participant 2/captures.csv").readText())
            assertEquals(2, File(out, "Participant 1/images").list()?.size)
        }

    @Test
    fun aFileIsNotCopiedTwiceAndVerifyBringsBackADeletedCopy() =
        runBlocking {
            val root = temp.newFolder("private")
            val out = temp.newFolder("shared")
            var made = 0
            val inner = FolderStore(out)
            val counting =
                object : StudyMirror.Store by inner {
                    override fun create(
                        folder: String,
                        name: String,
                        mime: String,
                        source: File,
                    ): String {
                        made += 1
                        return inner.create(folder, name, mime, source)
                    }
                }
            val mirror = mirror(root, counting, "mirror_b")
            put(root, "P01/images/s_0001.jpg", "photo")
            mirror.sync()
            mirror.sync()
            assertEquals(1, made)

            val copy = File(out, "Participant 1/images/s_0001.jpg")
            assertTrue(copy.delete())
            mirror.sync()
            assertFalse(copy.exists())
            mirror.sync(verify = true)
            assertTrue(copy.exists())
        }

    @Test
    fun oneBadFileDoesNotStopTheRestAndIsTriedAgain() =
        runBlocking {
            val root = temp.newFolder("private")
            val out = temp.newFolder("shared")
            var broken = true
            val inner = FolderStore(out)
            val flaky =
                object : StudyMirror.Store by inner {
                    override fun create(
                        folder: String,
                        name: String,
                        mime: String,
                        source: File,
                    ): String {
                        if (broken && name == "bad.jpg") throw IOException("no space")
                        return inner.create(folder, name, mime, source)
                    }
                }
            val mirror = mirror(root, flaky, "mirror_c")
            put(root, "P01/images/bad.jpg", "photo")
            put(root, "P01/images/good.jpg", "photo")
            try {
                mirror.sync()
                fail("expected a failure")
            } catch (expected: IOException) {
                assertTrue(expected.message.orEmpty().contains("1"))
                assertTrue(File(out, "Participant 1/images/good.jpg").exists())
            }
            broken = false
            assertEquals(2, mirror.sync())
            assertTrue(File(out, "Participant 1/images/bad.jpg").exists())
        }

    /** D-092. The shared folder is removed. The next plain sync makes all of it again. */
    @Test
    fun aRemovedSharedFolderIsRebuiltAtTheNextSync() =
        runBlocking {
            val root = temp.newFolder("private")
            val out = temp.newFolder("shared")
            val mirror = mirror(root, FolderStore(out), "mirror_d")
            val csv = put(root, "P01/captures.csv", "one\n")
            put(root, "P01/images/s_0001.jpg", "photo")
            mirror.sync()
            assertTrue(out.deleteRecursively())
            csv.appendText("two\n")
            mirror.sync()
            assertEquals("one\ntwo\n", File(out, "Participant 1/captures.csv").readText())
            assertTrue(File(out, "Participant 1/images/s_0001.jpg").exists())
        }

    /** D-092. The private folder was removed and a smaller file took its place. The old copy is kept. */
    @Test
    fun aShrunkMasterGetsANewCopyAndTheOldOneStays() =
        runBlocking {
            val root = temp.newFolder("private")
            val out = temp.newFolder("shared")
            val mirror = mirror(root, FolderStore(out), "mirror_e")
            put(root, "P01/captures.csv", "one\ntwo\n")
            mirror.sync()
            put(root, "P01/captures.csv", "new\n")
            mirror.sync()
            assertEquals("one\ntwo\n", File(out, "Participant 1/captures.csv").readText())
            assertEquals("new\n", File(out, "Participant 1/captures (2).csv").readText())
        }
}
