package pk.roshni.log

import android.content.Context
import android.content.Intent
import androidx.room.Room
import androidx.test.core.app.ApplicationProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import pk.roshni.ui.Mode
import kotlin.reflect.full.memberProperties

/**
 * Backlog E-12. Registry T-037.
 *
 * Event rows hold names and numbers only, trials are numbered by the observer's marks,
 * and the launch extras decide participant and condition.
 */
@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class StudyLogTest {
    private val context: Context = ApplicationProvider.getApplicationContext()
    private lateinit var db: RoshniDatabase
    private val dispatcher = StandardTestDispatcher()

    @Before
    fun open() {
        Dispatchers.setMain(dispatcher)
        db =
            Room
                .inMemoryDatabaseBuilder(context, RoshniDatabase::class.java)
                .setQueryCoroutineContext(dispatcher)
                .allowMainThreadQueries()
                .build()
    }

    @After
    fun close() {
        db.close()
        Dispatchers.resetMain()
    }

    @Test
    fun rowHoldsOnlyNamesAndNumbers() {
        val allowed = setOf("sessionId", "kind", "mode", "detail", "condition")
        for (property in EventRow::class.memberProperties) {
            if (property.returnType.toString().startsWith("kotlin.String")) {
                assertTrue("${property.name} is a String column that is not a name column", property.name in allowed)
            }
        }
    }

    @Test
    fun trialsAreNumberedByTheObserversMarks() =
        runTest(dispatcher) {
            var now = 0L
            val study = StudyLogger(db.events(), TestScope(dispatcher), "s", 3, Condition.AUDIO_ONLY, clock = { now++ })
            study.record(EventKind.MODE_STEP, Mode.NOTE)
            study.markTrial()
            study.record(EventKind.MODE_TAP, Mode.EXPIRY)
            study.markTrial()
            study.markTrial()
            advanceUntilIdle()

            val rows = db.events().all()
            assertEquals(
                listOf("STUDY_START", "MODE_STEP", "TRIAL_START", "MODE_TAP", "TRIAL_END", "TRIAL_START"),
                rows.map { it.kind },
            )
            assertEquals(listOf(null, null, 1, 1, 1, 2), rows.map { it.trial })
            assertTrue(rows.all { it.participant == 3 && it.condition == "AUDIO_ONLY" })
            assertEquals("EXPIRY", rows[3].mode)
            assertEquals("P3 · AUDIO_ONLY · trial 2 running · hold here to mark", study.statusLine())
        }

    @Test
    fun deviceReadingsAreLoggedAtTheStartAndBothTrialEdges() =
        runTest(dispatcher) {
            val device = { mapOf("BATTERY_PCT" to 80L) }
            val study = StudyLogger(db.events(), TestScope(dispatcher), "s", 4, Condition.AUDIO_HAPTIC, { 0L }, device)
            study.markTrial()
            study.markTrial()
            advanceUntilIdle()

            val rows = db.events().all()
            assertEquals(
                listOf("STUDY_START", "DEVICE", "TRIAL_START", "DEVICE", "TRIAL_END", "DEVICE"),
                rows.map { it.kind },
            )
            assertEquals(listOf(null, null, 1, 1, 1, 1), rows.map { it.trial })
            assertTrue(rows.filter { it.kind == "DEVICE" }.all { it.detail == "BATTERY_PCT" && it.value == 80L })
        }

    @Test
    fun csvKeepsEveryColumnAndLeavesNullsEmpty() {
        val row = EventRow(7, "s", "CUE", 100, null, "BASELINE", 2, "AUDIO_ONLY", null, 1)
        val lines = StudyCsv.events(listOf(row)).trim().lines()
        assertEquals(StudyCsv.EVENT_HEADER.joinToString(","), lines[0])
        assertEquals("7,s,CUE,100,,BASELINE,2,AUDIO_ONLY,,1", lines[1])
        val trigger = TriggerRow(1, "s", "NOTE", 10, 20, true, null, 30, "HIGH", "NOTE_IS", 40)
        assertEquals("1,s,NOTE,10,20,1,,30,HIGH,NOTE_IS,40", StudyCsv.triggers(listOf(trigger)).trim().lines()[1])
    }

    @Test
    fun outsideAStudyNothingAnnouncesItself() =
        runTest(dispatcher) {
            val study = StudyLogger(db.events(), TestScope(dispatcher), "s")
            advanceUntilIdle()
            assertFalse(study.inStudy)
            assertNull(study.statusLine())
            assertEquals(0, db.events().all().size)
        }

    @Test
    fun launchExtrasSetParticipantAndCondition() {
        val intent =
            Intent()
                .putExtra(StudyLogger.EXTRA_PARTICIPANT, 7)
                .putExtra(StudyLogger.EXTRA_CONDITION, "AUDIO_ONLY")
        val study = StudyLogger.fromIntent(intent, db.events(), TestScope(dispatcher), "s")
        assertEquals(7, study.participant)
        assertEquals(Condition.AUDIO_ONLY, study.condition)
    }

    @Test
    fun anUnknownConditionMeansTheNormalApp() {
        val intent = Intent().putExtra(StudyLogger.EXTRA_CONDITION, "loud")
        val study = StudyLogger.fromIntent(intent, db.events(), TestScope(dispatcher), "s")
        assertNull(study.participant)
        assertEquals(Condition.AUDIO_HAPTIC, study.condition)
    }
}
