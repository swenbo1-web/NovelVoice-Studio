package com.novelvoice.reader.data

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class AbkManifest(
    @SerialName("format_version") val formatVersion: Int = 1,
    @SerialName("book_id") val bookId: String,
    val title: String,
    val author: String = "",
    val description: String = "",
    @SerialName("exported_at") val exportedAt: String = "",
    @SerialName("is_incremental") val isIncremental: Boolean = false,
    @SerialName("total_chapters") val totalChapters: Int = 0,
    val characters: List<AbkCharacter> = emptyList(),
    val chapters: List<AbkChapterEntry> = emptyList(),
)

@Serializable
data class AbkCharacter(
    val name: String,
    val role: String = "character",
    val gender: String = "unknown",
    @SerialName("voice_desc") val voiceDesc: String = "",
)

@Serializable
data class AbkChapterEntry(
    @SerialName("chapter_id") val chapterId: Int,
    val title: String,
    @SerialName("word_count") val wordCount: Int = 0,
    @SerialName("has_audio") val hasAudio: Boolean = false,
    @SerialName("duration_ms") val durationMs: Long = 0L,
    @SerialName("text_file") val textFile: String,
    @SerialName("audio_file") val audioFile: String? = null,
)

@Serializable
data class ChapterTimeline(
    @SerialName("chapter_id") val chapterId: Int,
    val title: String,
    @SerialName("has_audio") val hasAudio: Boolean = false,
    @SerialName("audio_file") val audioFile: String? = null,
    @SerialName("duration_ms") val durationMs: Long = 0L,
    val paragraphs: List<TimelineParagraph> = emptyList(),
)

@Serializable
data class TimelineParagraph(
    @SerialName("p_index") val pIndex: Int,
    val segments: List<TimelineSegment> = emptyList(),
)

@Serializable
data class TimelineSegment(
    @SerialName("seg_id") val segId: Long,
    val type: String = "narrator",
    val speaker: String = "旁白",
    val emotion: String = "平静",
    val text: String,
    @SerialName("start_ms") val startMs: Long = -1L,
    @SerialName("end_ms") val endMs: Long = -1L,
)

@Serializable
data class SyncPingResponse(
    val app: String,
    val version: String,
    @SerialName("lan_ip") val lanIp: String,
    val port: Int,
)

@Serializable
data class SyncBookItem(
    @SerialName("book_id") val bookId: String,
    val title: String,
    val author: String = "",
    @SerialName("total_chapters") val totalChapters: Int = 0,
    @SerialName("ready_audio_chapters") val readyAudioChapters: List<Int> = emptyList(),
)

/**
 * O(log N) binary search finding the currently spoken segment at [positionMs].
 * Assumes [segments] is ordered by non-decreasing startMs and only includes segments with startMs >= 0.
 */
object TimelineLookup {
    fun findActiveSegmentIndex(segments: List<TimelineSegment>, positionMs: Long): Int {
        if (segments.isEmpty()) return -1
        var lo = 0
        var hi = segments.size - 1
        var candidate = -1
        while (lo <= hi) {
            val mid = (lo + hi) ushr 1
            val s = segments[mid]
            if (s.startMs <= positionMs) {
                candidate = mid
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        if (candidate < 0) return -1
        val seg = segments[candidate]
        // Inside segment directly
        if (positionMs <= seg.endMs) return candidate
        // During tiny silence gap right after this segment, keep it highlighted until next starts
        if (candidate + 1 < segments.size && positionMs < segments[candidate + 1].startMs) {
            return candidate
        }
        return candidate
    }
}
