package com.novelvoice.reader.data

import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(tableName = "books")
data class BookEntity(
    @PrimaryKey val bookId: String,
    val title: String,
    val author: String = "",
    val description: String = "",
    val category: String = "未分类",
    val totalChapters: Int = 0,
    val lastChapterId: Int = 1,
    val lastPositionMs: Long = 0L,
    val lastSegId: Long = -1L,
    val updatedAt: Long = System.currentTimeMillis(),
)

data class BookStats(
    val bookId: String,
    val voicedCount: Int,
    val readCount: Int,
)

@Entity(
    tableName = "chapters",
    primaryKeys = ["bookId", "chapterId"],
    foreignKeys = [
        ForeignKey(
            entity = BookEntity::class,
            parentColumns = ["bookId"],
            childColumns = ["bookId"],
            onDelete = ForeignKey.CASCADE,
        )
    ],
    indices = [Index("bookId")],
)
data class ChapterEntity(
    val bookId: String,
    val chapterId: Int,
    val title: String,
    val wordCount: Int = 0,
    val hasAudio: Boolean = false,
    val durationMs: Long = 0L,
    val jsonPath: String,
    val audioPath: String? = null,
    val isRead: Boolean = false,
    val lastReadAt: Long = 0L,
)

@Entity(
    tableName = "bookmarks",
    foreignKeys = [
        ForeignKey(
            entity = BookEntity::class,
            parentColumns = ["bookId"],
            childColumns = ["bookId"],
            onDelete = ForeignKey.CASCADE,
        )
    ],
    indices = [Index("bookId")],
)
data class BookmarkEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0L,
    val bookId: String,
    val chapterId: Int,
    val chapterTitle: String,
    val segId: Long,
    val positionMs: Long = 0L,
    val excerpt: String,
    val createdAt: Long = System.currentTimeMillis(),
)
