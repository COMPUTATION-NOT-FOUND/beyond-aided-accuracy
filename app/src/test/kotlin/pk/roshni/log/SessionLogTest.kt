package pk.roshni.log

import android.content.Context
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
import org.robolectric.shadows.ShadowLog
import pk.roshni.core.phrase.Phrase
import pk.roshni.core.quality.QualityProblem
import pk.roshni.core.tier.Tier
import pk.roshni.flow.Answer
import pk.roshni.ui.Mode
import kotlin.reflect.full.memberProperties

/**
 * Backlog P6-01 and P6-03. Registry T-013.
 *
 * The schema holds names and numbers only, a full trigger writes one row, and
 * nothing that was recognised reaches the database or logcat.
 */
@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class SessionLogTest {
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
    fun rowHoldsOnlyNamesFlagsAndTimes() {
        val allowed = setOf("id", "sessionId", "mode", "qualityProblem", "tier", "phrase")
        for (property in TriggerRow::class.memberProperties) {
            val type = property.returnType.toString()
            if (type.startsWith("kotlin.String")) {
                assertTrue(
                    "${property.name} is a String column that is not a known name column",
                    property.name in allowed,
                )
            }
        }
    }

    @Test
    fun aFullTriggerWritesOneRowWithEveryStage() =
        runTest(dispatcher) {
            var now = 1_000L
            val logger = SessionLogger(db.triggers(), TestScope(dispatcher)) { now }

            logger.onTrigger(Mode.NOTE)
            advanceUntilIdle()
            now = 1_120
            logger.onCapture(Mode.NOTE, delivered = true)
            advanceUntilIdle()
            now = 1_150
            logger.onQuality(Mode.NOTE, null)
            advanceUntilIdle()
            now = 1_400
            logger.onAnswer(Mode.NOTE, Answer(Phrase.NOTE_IS, mapOf("amount" to "پانچ سو"), Tier.HIGH))
            advanceUntilIdle()

            val rows = db.triggers().all()
            assertEquals(1, rows.size)
            val row = rows.single()
            assertEquals(logger.sessionId, row.sessionId)
            assertEquals("NOTE", row.mode)
            assertEquals(1_000L, row.triggeredAt)
            assertEquals(1_120L, row.capturedAt)
            assertEquals(true, row.frameDelivered)
            assertNull(row.qualityProblem)
            assertEquals(1_150L, row.qualityAt)
            assertEquals("HIGH", row.tier)
            assertEquals("NOTE_IS", row.phrase)
            assertEquals(1_400L, row.answeredAt)
        }

    @Test
    fun guidanceTriggerStopsAtQuality() =
        runTest(dispatcher) {
            val logger = SessionLogger(db.triggers(), TestScope(dispatcher)) { 5L }
            logger.onTrigger(Mode.EXPIRY)
            advanceUntilIdle()
            logger.onCapture(Mode.EXPIRY, delivered = true)
            advanceUntilIdle()
            logger.onQuality(Mode.EXPIRY, QualityProblem.GLARE)
            advanceUntilIdle()

            val row = db.triggers().all().single()
            assertEquals("GLARE", row.qualityProblem)
            assertNull(row.tier)
            assertNull(row.answeredAt)
        }

    @Test
    fun recognisedValuesNeverReachTheDatabaseOrLogcat() =
        runTest(dispatcher) {
            ShadowLog.clear()
            val secret = "پانچ سو"
            val logger = SessionLogger(db.triggers(), TestScope(dispatcher)) { 1L }
            logger.onTrigger(Mode.NOTE)
            advanceUntilIdle()
            logger.onAnswer(Mode.NOTE, Answer(Phrase.NOTE_IS, mapOf("amount" to secret), Tier.HIGH))
            advanceUntilIdle()

            val row = db.triggers().all().single()
            val stored = TriggerRow::class.memberProperties.map { it.get(row)?.toString().orEmpty() }
            assertFalse(stored.any { it.contains(secret) })
            assertFalse(ShadowLog.getLogs().any { it.msg.contains(secret) })
        }

    @Test
    fun sessionIdIsRandomPerLogger() {
        val a = SessionLogger(db.triggers(), TestScope(dispatcher))
        val b = SessionLogger(db.triggers(), TestScope(dispatcher))
        assertFalse(a.sessionId == b.sessionId)
    }
}
