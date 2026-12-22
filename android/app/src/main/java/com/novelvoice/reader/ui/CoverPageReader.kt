package com.novelvoice.reader.ui

import androidx.compose.animation.core.animate
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitHorizontalTouchSlopOrCancellation
import androidx.compose.foundation.gestures.horizontalDrag
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.key
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChange
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch
import kotlin.math.abs
import kotlin.math.roundToInt

// Keep the final offset on the outgoing layer until Compose removes it.
// Resetting a shared offset before the next composition can flash the old page.
private class PageTurn(val from: Int, val to: Int) {
    val forward = to > from
    var distance by mutableFloatStateOf(0f)
}

internal fun shouldCompleteTurn(distance: Float, width: Float, velocityTowardTarget: Float): Boolean =
    velocityTowardTarget > 600f || (distance > width * 0.22f && velocityTowardTarget >= -600f)

@Composable
fun CoverPageReader(
    pages: List<ReaderPage>,
    currentPage: Int,
    theme: ReaderThemeMode,
    hasPrevChapter: Boolean,
    hasNextChapter: Boolean,
    prevChapterTitle: String,
    nextChapterTitle: String,
    isChromeVisible: Boolean,
    isListeningMode: Boolean,
    hasPendingListenConfirm: Boolean,
    followPage: Int?,
    onPageChanged: (page: Int, manual: Boolean) -> Unit,
    onPrevChapter: () -> Unit,
    onNextChapter: () -> Unit,
    onToggleChrome: () -> Unit,
    onDismissPendingListen: () -> Unit,
    onBoundaryToast: (String) -> Unit,
    modifier: Modifier = Modifier,
    pageContent: @Composable (page: ReaderPage, onTapZone: (Float) -> Unit) -> Unit,
) {
    val chromeVisible by rememberUpdatedState(isChromeVisible)
    val listening by rememberUpdatedState(isListeningMode)
    val hasPending by rememberUpdatedState(hasPendingListenConfirm)
    val pageChanged by rememberUpdatedState(onPageChanged)
    val prevChapter by rememberUpdatedState(onPrevChapter)
    val nextChapter by rememberUpdatedState(onNextChapter)
    val toggleChrome by rememberUpdatedState(onToggleChrome)
    val dismissPending by rememberUpdatedState(onDismissPendingListen)
    val boundaryToast by rememberUpdatedState(onBoundaryToast)

    BoxWithConstraints(modifier.fillMaxSize().clipToBounds().background(theme.background)) {
        val widthPx = constraints.maxWidth.toFloat().coerceAtLeast(1f)
        // Resizing or re-pagination cancels an obsolete gesture/animation. Normal
        // commits stay in this group so the destination keeps its text layout.
        key(pages, widthPx) {
            val scope = rememberCoroutineScope()
            var turn by remember { mutableStateOf<PageTurn?>(null) }
            val index = currentPage.coerceIn(0, pages.lastIndex.coerceAtLeast(0))

            fun canReach(target: Int) = when {
                target < 0 -> hasPrevChapter
                target > pages.lastIndex -> hasNextChapter
                else -> true
            }

            fun atBoundary(target: Int) {
                boundaryToast(if (target < 0) "已经是第一页了" else "已经是最后一页了")
            }

            fun settle(motion: PageTurn, commit: Boolean, manual: Boolean) {
                val end = if (commit) widthPx else 0f
                val remaining = abs(end - motion.distance) / widthPx
                scope.launch {
                    try {
                        animate(
                            initialValue = motion.distance,
                            targetValue = end,
                            animationSpec = tween((225 * remaining).toInt().coerceIn(90, 225), easing = FastOutSlowInEasing),
                        ) { value, _ -> motion.distance = value }
                        if (commit) {
                            when {
                                motion.to < 0 -> prevChapter()
                                motion.to > pages.lastIndex -> nextChapter()
                                else -> pageChanged(motion.to, manual)
                            }
                        }
                    } finally {
                        if (turn === motion) turn = null
                    }
                }
            }

            fun startTurn(target: Int, manual: Boolean) {
                if (pages.isEmpty() || turn != null || target == index) return
                if (!canReach(target)) {
                    atBoundary(target)
                    return
                }
                val motion = PageTurn(index, target)
                turn = motion
                settle(motion, commit = true, manual = manual)
            }

            // If playback advances again while a turn is settling, follow the
            // latest target as soon as the previous turn has finished.
            LaunchedEffect(followPage, index, turn == null) {
                if (followPage != null && followPage in pages.indices && turn == null) {
                    startTurn(followPage, manual = false)
                }
            }

            val handleTapZone: (Float) -> Unit = { fraction ->
                when {
                    turn != null -> Unit
                    chromeVisible -> toggleChrome()
                    listening && hasPending -> dismissPending()
                    listening -> toggleChrome()
                    fraction < 0.30f -> startTurn(index - 1, manual = true)
                    fraction > 0.70f -> startTurn(index + 1, manual = true)
                    else -> toggleChrome()
                }
            }

            Box(
                Modifier.fillMaxSize().pointerInput(index, hasPrevChapter, hasNextChapter) {
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        if (turn != null || pages.isEmpty()) return@awaitEachGesture
                        val tracker = VelocityTracker()
                        tracker.addPosition(down.uptimeMillis, down.position)
                        var dragged = 0f
                        val slop = awaitHorizontalTouchSlopOrCancellation(down.id) { change, over ->
                            dragged = over
                            change.consume()
                        } ?: return@awaitEachGesture
                        if (turn != null) return@awaitEachGesture
                        tracker.addPosition(slop.uptimeMillis, slop.position)
                        if (hasPending) dismissPending()
                        if (chromeVisible) toggleChrome()

                        // Pointer updates write only to the graphics layer. No
                        // snapTo coroutine per input sample or whole-page redraw.
                        fun updateDrag() {
                            val to = if (dragged < 0f) index + 1 else index - 1
                            val motion = turn?.takeIf { it.to == to } ?: PageTurn(index, to).also { turn = it }
                            val resistance = if (canReach(to)) 1f else 0.22f
                            motion.distance = abs(dragged).coerceAtMost(widthPx) * resistance
                        }
                        updateDrag()
                        var released = false
                        try {
                            released = horizontalDrag(slop.id) { change ->
                                tracker.addPosition(change.uptimeMillis, change.position)
                                dragged += change.positionChange().x
                                change.consume()
                                updateDrag()
                            }
                        } finally {
                            val motion = turn
                            if (motion != null) {
                                val velocity = tracker.calculateVelocity().x * if (motion.forward) -1f else 1f
                                val allowed = canReach(motion.to)
                                if (released && !allowed && motion.distance > 28f) atBoundary(motion.to)
                                val commit = released && allowed && shouldCompleteTurn(motion.distance, widthPx, velocity)
                                settle(motion, commit, manual = true)
                            }
                        }
                    }
                }
            ) {
                val motion = turn
                // A smaller page number always covers a larger one. Use the
                // actual destination even for multi-page audio seeks.
                val layers = if (motion == null) listOf(index)
                    else listOf(maxOf(motion.from, motion.to), minOf(motion.from, motion.to))
                for (pageIndex in layers) {
                    key(pageIndex) {
                        val moving = motion != null && pageIndex == layers.last()
                        Box(
                            Modifier.fillMaxSize().graphicsLayer {
                                translationX = if (moving) {
                                    val x = if (motion.forward) -motion.distance else motion.distance - widthPx
                                    x.roundToInt().toFloat()
                                } else 0f
                            }.background(theme.background)
                        ) {
                            val page = pages.getOrNull(pageIndex)
                            when {
                                page != null -> pageContent(page, handleTapZone)
                                pageIndex < 0 && hasPrevChapter -> ChapterTransitionCard("上一章", prevChapterTitle, theme)
                                pageIndex > pages.lastIndex && hasNextChapter -> ChapterTransitionCard("下一章", nextChapterTitle, theme)
                            }
                        }
                    }
                }
                if (motion != null) {
                    val brush = remember {
                        Brush.horizontalGradient(listOf(Color.Black.copy(alpha = 0.15f), Color.Transparent))
                    }
                    // The shadow fades out at both ends. Never dim the whole page.
                    Box(
                        Modifier.fillMaxHeight().width(18.dp).graphicsLayer {
                            val edge = if (motion.forward) widthPx - motion.distance else motion.distance
                            translationX = edge.roundToInt().toFloat()
                            alpha = (minOf(edge, widthPx - edge) / size.width.coerceAtLeast(1f)).coerceIn(0f, 1f)
                        }.background(brush)
                    )
                }
            }
        }
    }
}

@Composable
internal fun ChapterTransitionCard(
    label: String,
    title: String,
    theme: ReaderThemeMode,
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(theme.background)
            .padding(horizontal = 32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text(
            text = label,
            fontSize = 13.sp,
            color = theme.accent,
            fontWeight = FontWeight.SemiBold,
        )
        Spacer(Modifier.height(10.dp))
        Text(
            text = title.ifBlank { label },
            fontSize = 20.sp,
            color = theme.textPrimary,
            fontWeight = FontWeight.Bold,
            textAlign = TextAlign.Center,
            lineHeight = 28.sp,
        )
    }
}
