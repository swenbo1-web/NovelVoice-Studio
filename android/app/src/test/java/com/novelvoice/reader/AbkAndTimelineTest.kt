package com.novelvoice.reader

import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AbkManifest
import com.novelvoice.reader.data.BookCategoryGuesser
import com.novelvoice.reader.data.ChapterTimeline
import com.novelvoice.reader.data.TimelineLookup
import com.novelvoice.reader.data.TimelineSegment
import com.novelvoice.reader.data.TxtChapterSplitter
import com.novelvoice.reader.ui.ReadingLayoutMode
import com.novelvoice.reader.ui.findAnchorSegmentOnPage
import com.novelvoice.reader.ui.findFirstVoicedSegmentOnPage
import com.novelvoice.reader.ui.findPageIndexForSegment
import com.novelvoice.reader.ui.packSegmentsIntoPages
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.charset.Charset

class AbkAndTimelineTest {
    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun binarySearchTimelineLookupHandlesBoundariesAndGaps() {
        val segs = listOf(
            TimelineSegment(segId = 1, text = "第一句", startMs = 0, endMs = 1500),
            TimelineSegment(segId = 2, text = "第二句", startMs = 1800, endMs = 3600),
            TimelineSegment(segId = 3, text = "第三句", startMs = 4200, endMs = 7000),
        )
        assertEquals(0, TimelineLookup.findActiveSegmentIndex(segs, 0))
        assertEquals(0, TimelineLookup.findActiveSegmentIndex(segs, 1500))
        // In silence gap (1650ms) stays on previous segment
        assertEquals(0, TimelineLookup.findActiveSegmentIndex(segs, 1650))
        assertEquals(1, TimelineLookup.findActiveSegmentIndex(segs, 1800))
        assertEquals(2, TimelineLookup.findActiveSegmentIndex(segs, 5000))
        assertEquals(2, TimelineLookup.findActiveSegmentIndex(segs, 9000))
    }

    @Test
    fun abkManifestAndTimelineParseCorrectly() {
        val manifestJson = """
            {
              "format_version": 1,
              "book_id": "demo_book_001",
              "title": "星城旧事",
              "author": "示例作者",
              "is_incremental": true,
              "total_chapters": 983,
              "chapters": [
                {
                  "chapter_id": 1,
                  "title": "第1章 初雪之约",
                  "word_count": 2675,
                  "has_audio": true,
                  "duration_ms": 480000,
                  "text_file": "chapters/ch_0001.json",
                  "audio_file": "chapters/ch_0001.m4a"
                }
              ]
            }
        """.trimIndent()
        val m = json.decodeFromString<AbkManifest>(manifestJson)
        assertEquals("星城旧事", m.title)
        assertEquals("示例作者", m.author)
        assertTrue(m.isIncremental)
        assertEquals(1, m.chapters.first().chapterId)

        val chJson = """
            {
              "chapter_id": 1,
              "title": "第1章 初雪之约",
              "has_audio": true,
              "audio_file": "chapters/ch_0001.m4a",
              "duration_ms": 10000,
              "paragraphs": [
                {
                  "p_index": 0,
                  "segments": [
                    {"seg_id": 1, "type": "dialogue", "speaker": "林舟", "emotion": "平静", "text": "“苏晚，我们谈谈吧。”", "start_ms": 0, "end_ms": 2200}
                  ]
                }
              ]
            }
        """.trimIndent()
        val ch = json.decodeFromString<ChapterTimeline>(chJson)
        assertEquals("林舟", ch.paragraphs[0].segments[0].speaker)
    }

    @Test
    fun gb18030AndSubtitlelessChaptersSplitCleanly() {
        val sample = """
            《星城旧事》
            作者：示例作者
            文案：
            一段发生在现代都市的悬疑故事。
            第1章 初雪之约
            “苏晚，我们谈谈吧。”
            第9章
            夜色渐深。
        """.trimIndent()
        val bytes = sample.toByteArray(Charset.forName("GB18030"))
        val decoded = AbkImporter.decodeChineseText(bytes)
        val res = TxtChapterSplitter.split(decoded, "fallback")
        assertEquals("星城旧事", res.title)
        assertEquals("示例作者", res.author)
        assertEquals(2, res.chapters.size)
        assertEquals("第1章 初雪之约", res.chapters[0].first)
        assertEquals("第9章", res.chapters[1].first)
    }

    @Test
    fun paginationCoversAllSegmentsWithoutDroppingOrDuplicating() {
        val segs = (1L..12L).map { id ->
            TimelineSegment(segId = id, text = "这是第${id}句话。", startMs = id * 1000, endMs = id * 1000 + 800)
        }
        val heights = List(segs.size) { 110 }
        val pages = packSegmentsIntoPages(
            segments = segs,
            itemHeightsPx = heights,
            firstPageHeaderPx = 180,
            availableHeightPx = 420,
        )
        assertTrue(pages.size >= 3)
        assertTrue(pages.first().isFirstPage)
        assertTrue(pages.drop(1).none { it.isFirstPage })
        val flattened = pages.flatMap { it.segments }.map { it.segId }
        assertEquals(segs.map { it.segId }, flattened)
    }

    @Test
    fun pageLookupAnchorAndFirstVoicedSegmentWorkAccurately() {
        val segs = listOf(
            TimelineSegment(segId = 10, text = "第1段纯文字", startMs = -1L, endMs = -1L),
            TimelineSegment(segId = 11, text = "第2段纯文字", startMs = -1L, endMs = -1L),
            TimelineSegment(segId = 12, text = "第3段有声", startMs = 2000L, endMs = 4000L),
            TimelineSegment(segId = 13, text = "第4段有声", startMs = 4200L, endMs = 6000L),
            TimelineSegment(segId = 14, text = "第5段有声", startMs = 6500L, endMs = 8000L),
        )
        val heights = List(segs.size) { 200 }
        val pages = packSegmentsIntoPages(
            segments = segs,
            itemHeightsPx = heights,
            firstPageHeaderPx = 100,
            availableHeightPx = 420,
        )
        // Page 0 holds seg 10, Page 1 holds seg 11 & 12, Page 2 holds seg 13 & 14
        assertEquals(1, findPageIndexForSegment(pages, 12L))
        assertEquals(2, findPageIndexForSegment(pages, 14L))
        assertEquals(0, findPageIndexForSegment(pages, 999L))
        assertEquals(11L, findAnchorSegmentOnPage(pages, 1)?.segId)
        assertEquals(12L, findFirstVoicedSegmentOnPage(pages, 1, segs)?.segId)
        // Page 0 has no voiced segment, falls back to first voiced segment in chapter
        assertEquals(12L, findFirstVoicedSegmentOnPage(pages, 0, segs)?.segId)
    }

    @Test
    fun readingLayoutModeFromStoredMapsLegacyAndDefaultToCover() {
        assertEquals(ReadingLayoutMode.COVER, ReadingLayoutMode.fromStored(null))
        assertEquals(ReadingLayoutMode.COVER, ReadingLayoutMode.fromStored("PAGED"))
        assertEquals(ReadingLayoutMode.COVER, ReadingLayoutMode.fromStored("COVER"))
        assertEquals(ReadingLayoutMode.SCROLL, ReadingLayoutMode.fromStored("SCROLL"))
        assertEquals(ReadingLayoutMode.COVER, ReadingLayoutMode.fromStored("UNKNOWN"))
    }

    @Test
    fun categoryGuesserDetectsGenresAndFallsBack() {
        assertEquals("都市", BookCategoryGuesser.suggest("星城旧事", "都市豪门重生故事"))
        assertEquals("玄幻", BookCategoryGuesser.suggest("凡人修仙传", "宗门灵气渡劫飞升"))
        assertEquals("未分类", BookCategoryGuesser.suggest("无名日记", "今天天气不错"))
    }

    @Test
    fun decodeChineseTextWithCharsetReportsEncoding() {
        val text = "第1章 开始\n这是一段中文测试内容。"
        val (utf8Name, utf8Decoded) = AbkImporter.decodeChineseTextWithCharset(text.toByteArray(Charsets.UTF_8))
        assertEquals("UTF-8", utf8Name)
        assertEquals(text, utf8Decoded)

        val (gbName, gbDecoded) = AbkImporter.decodeChineseTextWithCharset(text.toByteArray(Charset.forName("GB18030")))
        assertEquals("GB18030", gbName)
        assertEquals(text, gbDecoded)
    }
}
