package pk.roshni.log

import android.content.Context
import androidx.room.AutoMigration
import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.Update

/**
 * One row per trigger, on the phone, never backed up.
 *
 * Every column is a timestamp, a flag, an enum name or an integer id. There is no
 * free text column and no image reference, by design. Threat model B3, threats T5
 * and T6. The redaction test in SessionLogTest fails if a String column that is not
 * an enum name is ever added.
 */
@Entity(tableName = "triggers")
data class TriggerRow(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    /** Random per app start, so rows from one run group together without identifying anyone. */
    @ColumnInfo(name = "session_id") val sessionId: String,
    /** Mode enum name. */
    val mode: String,
    @ColumnInfo(name = "triggered_at") val triggeredAt: Long,
    @ColumnInfo(name = "captured_at") val capturedAt: Long? = null,
    @ColumnInfo(name = "frame_delivered") val frameDelivered: Boolean? = null,
    /** QualityProblem enum name, or null when the frame was usable. */
    @ColumnInfo(name = "quality_problem") val qualityProblem: String? = null,
    @ColumnInfo(name = "quality_at") val qualityAt: Long? = null,
    /** Tier enum name. */
    val tier: String? = null,
    /** Phrase enum name. Never the rendered text. */
    val phrase: String? = null,
    @ColumnInfo(name = "answered_at") val answeredAt: Long? = null,
)

@Dao
interface TriggerDao {
    @Insert
    suspend fun insert(row: TriggerRow): Long

    @Update
    suspend fun update(row: TriggerRow)

    @Query("SELECT * FROM triggers WHERE id = :id")
    suspend fun byId(id: Long): TriggerRow?

    @Query("SELECT * FROM triggers ORDER BY id")
    suspend fun all(): List<TriggerRow>

    @Query("DELETE FROM triggers")
    suspend fun deleteAll()
}

/**
 * Version 2 adds the study events table of Version 3 adds the events value column
 * for the final plan's conditions, cue checks and device readings. Nothing earlier changes.
 */
@Database(
    entities = [TriggerRow::class, EventRow::class],
    version = 3,
    exportSchema = true,
    autoMigrations = [AutoMigration(from = 1, to = 2), AutoMigration(from = 2, to = 3)],
)
abstract class RoshniDatabase : RoomDatabase() {
    abstract fun triggers(): TriggerDao

    abstract fun events(): EventDao

    companion object {
        const val NAME = "roshni.db"

        fun open(context: Context): RoshniDatabase =
            Room.databaseBuilder(context.applicationContext, RoshniDatabase::class.java, NAME).build()
    }
}
