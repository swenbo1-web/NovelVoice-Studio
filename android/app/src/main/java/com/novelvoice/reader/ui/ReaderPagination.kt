package com.novelvoice.reader.ui

import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.novelvoice.reader.data.TimelineSegment

internal fun chapterTitleStyle(fontSizeSp: Float) = TextStyle(
    fontSize = (fontSizeSp + 5).sp,
    lineHeight = (fontSizeSp + 12).sp,
    fontWeight = FontWeight.Bold,
)

internal fun segmentStyle(fontSizeSp: Float, lineHeightSp: Float, monologue: Boolean) = TextStyle(
    fontSize = fontSizeSp.sp,
    lineHeight = lineHeightSp.sp,
    fontWeight = FontWeight.Normal,
    fontStyle = if (monologue) FontStyle.Italic else FontStyle.Normal,
)

internal val speakerStyle = TextStyle(fontSize = 11.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium)

internal fun TimelineSegment.speakerLabel(enabled: Boolean): String? = when {
    !enabled || type == "narrator" || speaker.isBlank() -> null
    type == "monologue" -> "${speaker} · 内心"
    else -> speaker
}

data class ReaderPage(
    val pageIndex: Int,
    val isFirstPage: Boolean,
    val segments: List<TimelineSegment>,
)

/**
 * Pure greedy packer used by both Compose pagination and unit tests.
 * Guarantees every segment appears in exactly one page in original order.
 */
fun packSegmentsIntoPages(
    segments: List<TimelineSegment>,
    itemHeightsPx: List<Int>,
    firstPageHeaderPx: Int,
    availableHeightPx: Int,
): List<ReaderPage> {
    if (segments.isEmpty()) {
        return listOf(ReaderPage(pageIndex = 0, isFirstPage = true, segments = emptyList()))
    }
    val safeHeight = availableHeightPx.coerceAtLeast(1)
    val pages = mutableListOf<ReaderPage>()
    var cur = mutableListOf<TimelineSegment>()
    var used = firstPageHeaderPx.coerceAtLeast(0)
    var pageIdx = 0

    for (i in segments.indices) {
        val seg = segments[i]
        val h = itemHeightsPx.getOrElse(i) { 64 }.coerceAtLeast(16)
        if (cur.isNotEmpty() && used + h > safeHeight) {
            pages.add(ReaderPage(pageIndex = pageIdx, isFirstPage = (pageIdx == 0), segments = cur))
            pageIdx++
            cur = mutableListOf()
            used = 0
        }
        cur.add(seg)
        used += h
    }
    if (cur.isNotEmpty()) {
        pages.add(ReaderPage(pageIndex = pageIdx, isFirstPage = (pageIdx == 0), segments = cur))
    }
    return pages
}

/**
 * Screen-accurate pagination using Compose [TextMeasurer] so paged mode
 * fits text cleanly without clipped lines.
 */
fun paginateSegmentsMeasured(
    chapterTitle: String,
    segments: List<TimelineSegment>,
    paragraphStartSegIds: Set<Long>,
    availableWidthPx: Int,
    availableHeightPx: Int,
    fontSizeSp: Float,
    lineHeightSp: Float,
    showSpeakerBadge: Boolean,
    textMeasurer: TextMeasurer,
    density: Density,
): List<ReaderPage> {
    if (segments.isEmpty()) {
        return listOf(ReaderPage(pageIndex = 0, isFirstPage = true, segments = emptyList()))
    }
    val innerWidth = with(density) { (availableWidthPx - 2 * 10.dp.roundToPx()).coerceAtLeast(1) }
    val constraints = Constraints(maxWidth = innerWidth)

    val titleStyle = chapterTitleStyle(fontSizeSp)
    val headerPx = with(density) {
        val titleConstraints = Constraints(maxWidth = availableWidthPx.coerceAtLeast(1))
        val th = textMeasurer.measure(chapterTitle, style = titleStyle, constraints = titleConstraints).size.height
        th + 14.dp.roundToPx()
    }

    val badgeGapPx = with(density) { 2.dp.roundToPx() }
    val paraGapPx = with(density) { 10.dp.roundToPx() }
    val basePadPx = with(density) { 2 * (2.dp.roundToPx() + 5.dp.roundToPx()) }
    val regular = segmentStyle(fontSizeSp, lineHeightSp, monologue = false)
    val italic = segmentStyle(fontSizeSp, lineHeightSp, monologue = true)

    val heights = segments.mapIndexed { idx, seg ->
        val bodyStyle = if (seg.type == "monologue") italic else regular
        val measured = textMeasurer.measure(seg.text, style = bodyStyle, constraints = constraints).size.height
        val badge = seg.speakerLabel(showSpeakerBadge)?.let {
            textMeasurer.measure(it, style = speakerStyle, maxLines = 1, constraints = constraints).size.height + badgeGapPx
        } ?: 0
        val gap = if (idx > 0 && seg.segId in paragraphStartSegIds) paraGapPx else 0
        measured + badge + gap + basePadPx
    }

    return packSegmentsIntoPages(
        segments = segments,
        itemHeightsPx = heights,
        firstPageHeaderPx = headerPx,
        availableHeightPx = availableHeightPx,
    )
}

fun findPageIndexForSegment(pages: List<ReaderPage>, segId: Long): Int {
    if (pages.isEmpty() || segId < 0L) return 0
    val idx = pages.indexOfFirst { page -> page.segments.any { it.segId == segId } }
    return if (idx >= 0) idx else 0
}

fun findAnchorSegmentOnPage(pages: List<ReaderPage>, pageIndex: Int): TimelineSegment? {
    val safePage = pages.getOrNull(pageIndex.coerceIn(0, (pages.size - 1).coerceAtLeast(0))) ?: return null
    return safePage.segments.firstOrNull()
}

fun findFirstVoicedSegmentOnPage(
    pages: List<ReaderPage>,
    pageIndex: Int,
    fallbackSegments: List<TimelineSegment>,
): TimelineSegment? {
    val safePage = pages.getOrNull(pageIndex.coerceIn(0, (pages.size - 1).coerceAtLeast(0)))
    safePage?.segments?.firstOrNull { it.startMs >= 0L }?.let { return it }
    return fallbackSegments.firstOrNull { it.startMs >= 0L }
}
