package com.novelvoice.reader.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListScope
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.ProgressBarRangeInfo
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.progressBarRangeInfo
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.setProgress
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.novelvoice.reader.data.ChapterEntity
import kotlin.math.roundToInt

private fun LazyListState.scrollFraction(count: Int): Float {
    if (!canScrollBackward) return 0f
    if (!canScrollForward) return 1f
    val info = layoutInfo
    val row = info.visibleItemsInfo.firstOrNull()?.size?.coerceAtLeast(1) ?: return 0f
    val distance = count.toFloat() * row - info.viewportSize.height
    return ((firstVisibleItemIndex * row + firstVisibleItemScrollOffset) / distance.coerceAtLeast(1f))
        .coerceIn(0f, 1f)
}

@Composable
internal fun ChapterDirectory(
    chapters: List<ChapterEntity>,
    state: LazyListState,
    theme: ReaderThemeMode,
    modifier: Modifier = Modifier,
    content: LazyListScope.() -> Unit,
) {
    val show = chapters.size > 1 && (state.canScrollForward || state.canScrollBackward)
    Box(modifier) {
        LazyColumn(
            state = state,
            modifier = Modifier.fillMaxSize().padding(end = if (show) 28.dp else 0.dp),
            content = content,
        )
        if (show) DirectoryRail(chapters, state, theme)
    }
}

@Composable
private fun DirectoryRail(chapters: List<ChapterEntity>, state: LazyListState, theme: ReaderThemeMode) {
    var drag by remember(chapters) { mutableStateOf<Float?>(null) }
    fun index(fraction: Float) = (chapters.lastIndex * fraction).roundToInt().coerceIn(chapters.indices)
    fun seek(fraction: Float) {
        val info = state.layoutInfo
        val row = info.visibleItemsInfo.firstOrNull()?.size ?: return
        // Keep the target row under the thumb, including at both endpoints.
        val inset = (info.viewportSize.height - row).coerceAtLeast(0)
        state.requestScrollToItem(index(fraction), -(inset * fraction).roundToInt())
    }

    BoxWithConstraints(Modifier.fillMaxSize()) {
        val heightPx = constraints.maxHeight.toFloat()
        val thumb = with(LocalDensity.current) { 34.dp.toPx() }.coerceAtMost(heightPx * 0.55f)
        val travel = (heightPx - thumb).coerceAtLeast(1f)
        // The touch target is wider than the visible rail, away from the row labels.
        Canvas(
            Modifier.align(Alignment.CenterEnd).width(36.dp).fillMaxHeight()
                .semantics {
                    contentDescription = "快速滚动目录"
                    progressBarRangeInfo = ProgressBarRangeInfo(drag ?: state.scrollFraction(chapters.size), 0f..1f)
                    setProgress { fraction ->
                        seek(fraction.coerceIn(0f, 1f))
                        true
                    }
                }
                .pointerInput(chapters, state, thumb, travel) {
                    awaitEachGesture {
                        val down = awaitFirstDown()
                        down.consume()
                        val withinThumb = down.position.y - state.scrollFraction(chapters.size) * travel
                        val grab = if (withinThumb in 0f..thumb) withinThumb else thumb / 2
                        fun move(y: Float) {
                            val target = ((y - grab) / travel).coerceIn(0f, 1f)
                            drag = target
                            seek(target)
                        }
                        try {
                            move(down.position.y)
                            while (true) {
                                val change = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                                if (change.isConsumed) break
                                change.consume()
                                if (!change.pressed) break
                                move(change.position.y)
                            }
                        } finally {
                            drag = null
                        }
                    }
                },
        ) {
            val x = size.width - 11.dp.toPx()
            val width = if (drag == null) 5.dp.toPx() else 8.dp.toPx()
            val y = (drag ?: state.scrollFraction(chapters.size)) * travel
            drawLine(theme.textSecondary.copy(alpha = 0.15f), Offset(x, 1f), Offset(x, size.height - 1f), 2.dp.toPx(), StrokeCap.Round)
            drawLine(
                theme.accent.copy(alpha = if (drag != null) 1f else 0.76f),
                Offset(x, y + width / 2), Offset(x, y + thumb - width / 2), width, StrokeCap.Round,
            )
        }
        drag?.let { fraction ->
            val i = index(fraction)
            val bubbleTravel = with(LocalDensity.current) { (heightPx - 40.dp.toPx()).coerceAtLeast(0f) }
            Surface(
                color = theme.baseHighlightBg, contentColor = theme.highlightText,
                shape = RoundedCornerShape(12.dp), shadowElevation = 4.dp,
                modifier = Modifier.align(Alignment.TopEnd).padding(end = 32.dp)
                    .offset { IntOffset(0, (bubbleTravel * fraction).roundToInt()) }
                    .widthIn(max = 240.dp),
            ) {
                Text(
                    "${i + 1} / ${chapters.size}   ${chapters[i].title}",
                    fontSize = 13.sp, lineHeight = 20.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                )
            }
        }
    }
}
