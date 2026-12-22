package com.novelvoice.reader.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

internal data class ChapterRepair(
    val oldCount: Int,
    val chapters: List<Pair<String, String>>,
    val firstChange: Int,
    val estimatedParts: Int = 0,
) {
    val longCount = chapters.count { it.second.length > LONG_CHAPTER }

    /** Optional last resort. Estimated sections never masquerade as numbered chapters. */
    fun divideLongChapters(): ChapterRepair {
        val parts = mutableListOf<Pair<String, String>>()
        var first = firstChange
        var estimated = 0
        for ((title, body) in chapters) {
            if (body.length <= LONG_CHAPTER) {
                parts.add(title to body)
                continue
            }
            first = minOf(first, parts.size)
            var start = 0
            var part = 1
            while (start < body.length) {
                var end = body.length
                if (end - start > 5000) {
                    end = start + 4000
                    // Bound the backwards search even for a single enormous line.
                    val window = end downTo start + 2500
                    val boundary = window.firstOrNull { body[it] == '\n' }
                        ?: window.firstOrNull { body[it] in "。！？….!?" }
                    if (boundary != null) end = boundary + 1
                    if (body[end].isLowSurrogate()) end++
                }
                val chunk = body.substring(start, end).trim()
                if (chunk.isNotEmpty()) {
                    parts.add("$title · 分段 ${part++}" to chunk)
                    estimated++
                }
                start = end
            }
        }
        return ChapterRepair(oldCount, parts, first, estimated)
    }

    companion object {
        const val LONG_CHAPTER = 20_000

        suspend fun preview(bookId: String, db: AppDatabase, importer: AbkImporter): ChapterRepair =
            withContext(Dispatchers.IO) {
                val previous = db.chapterDao().getChapters(bookId)
                require(previous.isNotEmpty()) { "书架中没有可读取的章节" }
                val suffixes = TxtChapterSplitter.repeatedSuffixes(previous.map { it.title })
                val chapters = mutableListOf<Pair<String, String>>()
                var first = previous.size
                for (ch in previous) {
                    currentCoroutineContext().ensureActive()
                    // Load one timeline at a time. A chapter may contain thousands
                    // of paragraphs. Keep only the text, never the timing objects.
                    val body = importer.loadTimeline(ch.jsonPath).paragraphs.joinToString("\n") { p ->
                        p.segments.joinToString("") { it.text }
                    }
                    require(body.isNotBlank()) { "第${ch.chapterId}章缺少正文，请检查原文件" }
                    val parts = TxtChapterSplitter.splitStored(body, ch.title, suffixes)
                    if (parts.size > 1) first = minOf(first, chapters.size)
                    chapters.addAll(parts)
                }
                ChapterRepair(previous.size, chapters, first)
            }
    }
}
