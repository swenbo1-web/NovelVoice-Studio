package com.novelvoice.reader

import com.novelvoice.reader.data.ChapterRepair
import com.novelvoice.reader.data.TxtChapterSplitter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TxtChapterSplitterTest {
    @Test fun mixedHeadingsDoNotFoldHundredsOfChaptersIntoAPreface() {
        val names = (1..400).map { n ->
            when (n) {
                in 1..300 -> "【${n.toString().padStart(4, '0')}】清晨"
                301 -> "301"
                302 -> "第三百零二 清晨"
                303 -> "第303章 风 - 雨"
                else -> "第${n}章 来信"
            }
        }
        val book = names.mapIndexed { i, name ->
            "$name - 四季 - 小树\n    第${i + 1}章 内标题\n    段落 $i。"
        }.joinToString("\r\n")
        val result = TxtChapterSplitter.split(book, "书")
        assertEquals(names, result.chapters.map { it.first })
        result.chapters.forEachIndexed { i, (_, body) -> assertEquals("第${i + 1}章 内标题\n段落 $i。", body) }
    }

    @Test fun globalSuffixesHelpRepairAnIsolatedMalformedHeadingInAnOldChapter() {
        val titles = (1..3).map { "第${it}章 山 - 河 - 四季 - 小树" }
        val known = TxtChapterSplitter.repeatedSuffixes(titles)
        assertEquals("第1章 山 - 河", TxtChapterSplitter.displayTitle(titles.first(), known))
        assertEquals("第3章 山 - 远方 - 河", TxtChapterSplitter.displayTitle("第3章 山 - 远方 - 河", known))
        val parts = TxtChapterSplitter.splitStored("原段落\n253 - 四季 - 小树\n新段落", titles.first(), known)
        assertEquals(listOf("第1章 山 - 河" to "原段落", "253" to "新段落"), parts)
    }

    @Test fun mixedWidthAndPunctuationAndEarlyProseArePreserved() {
        val input = "《书》\n作者：阿甲\n开篇的文字。\n第一章起点\n甲\n正文 第 ２ 章：来客\u2028乙\n" +
            "第\u200B三章　归途\n丙\n【004】终点\n丁\n番外1\n后文"
        val split = TxtChapterSplitter.split(input, "fallback")
        assertEquals("书", split.title)
        assertEquals("阿甲", split.author)
        assertEquals(listOf("开篇的文字。", "甲", "乙", "丙", "丁", "后文"), split.chapters.map { it.second })
    }

    @Test fun repeatedOrSkippedNumbersAreNotDiscarded() {
        val chapters = TxtChapterSplitter.split("【0013】春\nA\n【0013】春\nA\n【0015】秋\nB", "春秋").chapters
        assertEquals(listOf("A", "A", "B"), chapters.map { it.second })
    }

    @Test fun bareNumbersRequireSequenceAndInterveningProse() {
        val body = "2024 年\n第一回见面。\n1、白\n2、黑\n3、灰\n我们读过第三章。"
        assertEquals(body, TxtChapterSplitter.split(body, "无题").chapters.single().second)
        val numbered = TxtChapterSplitter.split("一、初春\n甲\n二、盛夏\n乙\n三、入秋\n丙", "四季")
        assertEquals(listOf("甲", "乙", "丙"), numbered.chapters.map { it.second })
    }

    @Test fun estimatedSectionsKeepUnicodeAndDoNotChangeOrdinaryChapters() {
        val body = "山".repeat(3999) + "🍀" + "水".repeat(17500)
        val original = ChapterRepair(2, listOf("前言" to "保留", "旧章" to body), 2)
        val repaired = original.divideLongChapters()
        assertEquals(1, repaired.firstChange)
        assertEquals(2, original.chapters.size)
        assertEquals("前言" to "保留", repaired.chapters.first())
        assertTrue(repaired.estimatedParts >= 5)
        assertTrue(repaired.chapters.drop(1).all { it.first.contains("分段") && !it.second.last().isHighSurrogate() })
        assertEquals(body, repaired.chapters.drop(1).joinToString("") { it.second })
    }
}
