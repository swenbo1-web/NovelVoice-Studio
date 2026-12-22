package com.novelvoice.reader.data

import android.content.Context
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import kotlinx.coroutines.flow.Flow

@Dao
interface BookDao {
    @Query("SELECT * FROM books ORDER BY updatedAt DESC")
    fun observeBooks(): Flow<List<BookEntity>>

    @Query("SELECT * FROM books ORDER BY updatedAt DESC")
    suspend fun getAllBooks(): List<BookEntity>

    @Query("SELECT * FROM books WHERE bookId = :bookId LIMIT 1")
    suspend fun getBook(bookId: String): BookEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertBook(book: BookEntity)

    @Query("UPDATE books SET lastChapterId = :chapterId, lastPositionMs = :posMs, lastSegId = :segId, updatedAt = :updatedAt WHERE bookId = :bookId")
    suspend fun updateProgress(
        bookId: String,
        chapterId: Int,
        posMs: Long,
        segId: Long,
        updatedAt: Long = System.currentTimeMillis(),
    )

    @Query("UPDATE books SET totalChapters = :total WHERE bookId = :bookId")
    suspend fun updateTotalChapters(bookId: String, total: Int)

    @Query("UPDATE books SET category = :category WHERE bookId = :bookId")
    suspend fun updateCategory(bookId: String, category: String)

    @Query("DELETE FROM books WHERE bookId = :bookId")
    suspend fun deleteBook(bookId: String)
}

@Dao
interface ChapterDao {
    @Query("SELECT * FROM chapters WHERE bookId = :bookId ORDER BY chapterId ASC")
    fun observeChapters(bookId: String): Flow<List<ChapterEntity>>

    @Query("SELECT * FROM chapters WHERE bookId = :bookId ORDER BY chapterId ASC")
    suspend fun getChapters(bookId: String): List<ChapterEntity>

    @Query("SELECT * FROM chapters WHERE bookId = :bookId AND chapterId = :chapterId LIMIT 1")
    suspend fun getChapter(bookId: String, chapterId: Int): ChapterEntity?

    @Query("SELECT COUNT(*) FROM chapters WHERE bookId = :bookId AND hasAudio = 1")
    fun observeVoicedCount(bookId: String): Flow<Int>

    @Query("SELECT COUNT(*) FROM chapters WHERE bookId = :bookId AND isRead = 1")
    fun observeReadCount(bookId: String): Flow<Int>

    @Query(
        "SELECT bookId, " +
            "SUM(CASE WHEN hasAudio = 1 THEN 1 ELSE 0 END) AS voicedCount, " +
            "SUM(CASE WHEN isRead = 1 THEN 1 ELSE 0 END) AS readCount " +
            "FROM chapters GROUP BY bookId"
    )
    fun observeAllBookStats(): Flow<List<BookStats>>

    @Query("SELECT chapterId FROM chapters WHERE bookId = :bookId AND hasAudio = 1")
    suspend fun getVoicedChapterIds(bookId: String): List<Int>

    @Query("SELECT COUNT(*) FROM chapters WHERE bookId = :bookId")
    suspend fun getChapterCount(bookId: String): Int

    @Query("UPDATE chapters SET isRead = 1, lastReadAt = :ts WHERE bookId = :bookId AND chapterId = :chapterId")
    suspend fun markChapterRead(bookId: String, chapterId: Int, ts: Long = System.currentTimeMillis())

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertChapters(chapters: List<ChapterEntity>)
}

@Dao
interface BookmarkDao {
    @Query("SELECT * FROM bookmarks WHERE bookId = :bookId ORDER BY createdAt DESC")
    fun observeBookmarks(bookId: String): Flow<List<BookmarkEntity>>

    @Query("SELECT * FROM bookmarks WHERE bookId = :bookId AND chapterId = :chapterId AND segId = :segId LIMIT 1")
    suspend fun findBySegment(bookId: String, chapterId: Int, segId: Long): BookmarkEntity?

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insert(bookmark: BookmarkEntity): Long

    @Query("DELETE FROM bookmarks WHERE id = :id")
    suspend fun delete(id: Long)
}

@Database(
    entities = [BookEntity::class, ChapterEntity::class, BookmarkEntity::class],
    version = 3,
    exportSchema = false,
)
abstract class AppDatabase : RoomDatabase() {
    abstract fun bookDao(): BookDao
    abstract fun chapterDao(): ChapterDao
    abstract fun bookmarkDao(): BookmarkDao

    companion object {
        val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE chapters ADD COLUMN isRead INTEGER NOT NULL DEFAULT 0")
                db.execSQL("ALTER TABLE chapters ADD COLUMN lastReadAt INTEGER NOT NULL DEFAULT 0")
                db.execSQL(
                    """
                    CREATE TABLE IF NOT EXISTS bookmarks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL,
                        bookId TEXT NOT NULL,
                        chapterId INTEGER NOT NULL,
                        chapterTitle TEXT NOT NULL,
                        segId INTEGER NOT NULL,
                        positionMs INTEGER NOT NULL,
                        excerpt TEXT NOT NULL,
                        createdAt INTEGER NOT NULL,
                        FOREIGN KEY(bookId) REFERENCES books(bookId) ON DELETE CASCADE
                    )
                    """.trimIndent()
                )
                db.execSQL("CREATE INDEX IF NOT EXISTS index_bookmarks_bookId ON bookmarks(bookId)")
            }
        }

        val MIGRATION_2_3 = object : Migration(2, 3) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE books ADD COLUMN category TEXT NOT NULL DEFAULT '未分类'")
            }
        }

        @Volatile
        private var INSTANCE: AppDatabase? = null

        fun get(context: Context): AppDatabase =
            INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    AppDatabase::class.java,
                    "novelvoice_reader.db",
                )
                    .addMigrations(MIGRATION_1_2, MIGRATION_2_3)
                    .build()
                    .also { INSTANCE = it }
            }
    }
}
