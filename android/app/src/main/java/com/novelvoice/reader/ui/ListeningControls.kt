package com.novelvoice.reader.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.GraphicEq
import androidx.compose.material.icons.filled.Headphones
import androidx.compose.material.icons.filled.MyLocation
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.layout
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

/** Fractions of the travel available after subtracting the measured control size. */
data class ListeningPosition(val x: Float = 1f, val y: Float = 1f) {
    fun offset(travel: IntSize) = IntOffset(
        (x.coerceIn(0f, 1f) * travel.width.coerceAtLeast(0)).roundToInt(),
        (y.coerceIn(0f, 1f) * travel.height.coerceAtLeast(0)).roundToInt(),
    )

    fun moved(delta: Offset, travel: IntSize) = ListeningPosition(
        if (travel.width > 0) (x + delta.x / travel.width).coerceIn(0f, 1f) else x,
        if (travel.height > 0) (y + delta.y / travel.height).coerceIn(0f, 1f) else y,
    )
}

@Composable
internal fun ListeningControls(
    settings: ReaderSettings,
    isPlaying: Boolean,
    showLocateButton: Boolean,
    onLocate: () -> Unit,
    onPositionChange: (ListeningPosition) -> Unit,
    onTogglePlayPause: () -> Unit,
    onOpenPanel: () -> Unit,
    onStopListening: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val theme = settings.themeMode
    val saved = settings.listeningPosition
    var position by remember(saved) { mutableStateOf(saved) }
    var dragging by remember { mutableStateOf(false) }
    val savePosition by rememberUpdatedState(onPositionChange)
    val presses = remember { MutableInteractionSource() }
    val pressed by presses.collectIsPressedAsState()
    val opacity by animateFloatAsState(
        targetValue = if (pressed || dragging) 1f else 1f - settings.listeningTransparency.coerceIn(0f, 0.8f),
        animationSpec = tween(if (pressed || dragging) 70 else 220),
        label = "听书按钮透明度",
    )

    BoxWithConstraints(
        modifier.fillMaxSize().safeDrawingPadding().padding(
            start = 10.dp, end = 10.dp,
            top = 8.dp,
            bottom = if (settings.layoutMode == ReadingLayoutMode.COVER) 32.dp else 12.dp,
        ),
    ) {
        val area = IntSize(constraints.maxWidth, constraints.maxHeight)
        // Only the capsule participates in hit testing. Place with the measured
        // size on the first frame, even after rotation or a change of insets.
        Row(
            modifier = Modifier
                .layout { measurable, limits ->
                    val child = measurable.measure(limits)
                    val travel = IntSize(area.width - child.width, area.height - child.height)
                    layout(area.width, area.height) { child.place(position.offset(travel)) }
                }
                .graphicsLayer { alpha = opacity }
                .clip(CircleShape)
                .background(theme.baseHighlightBg)
                .border(1.dp, theme.highlightText.copy(alpha = 0.18f), CircleShape)
                .pointerInput(area, saved) {
                    detectDragGestures(
                        onDragStart = { dragging = true },
                        onDragCancel = {
                            position = saved
                            dragging = false
                        },
                        onDragEnd = {
                            dragging = false
                            if (position != saved) savePosition(position)
                        },
                        onDrag = { finger, delta ->
                            finger.consume()
                            position = position.moved(delta, IntSize(area.width - size.width, area.height - size.height))
                        },
                    )
                },
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                Modifier.size(46.dp).clickable(
                    interactionSource = presses, indication = null, role = Role.Button, onClick = onTogglePlayPause,
                ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    if (isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                    contentDescription = if (isPlaying) "暂停听书" else "继续听书",
                    tint = theme.highlightText, modifier = Modifier.size(24.dp),
                )
            }
            Column(
                modifier = Modifier.size(46.dp).clickable(
                    interactionSource = presses, indication = null, role = Role.Button, onClick = onOpenPanel,
                ),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center,
            ) {
                Icon(
                    if (isPlaying) Icons.Default.GraphicEq else Icons.Default.Headphones,
                    contentDescription = "打开听书面板",
                    tint = theme.highlightText, modifier = Modifier.size(15.dp),
                )
                Text(
                    if (isPlaying) "听书中" else "已暂停",
                    color = theme.highlightText, fontSize = 10.sp, lineHeight = 14.sp, maxLines = 1,
                )
            }
            if (showLocateButton) {
                Box(
                    Modifier.size(40.dp).clickable(
                        interactionSource = presses, indication = null, role = Role.Button, onClick = onLocate,
                    ),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(Icons.Default.MyLocation, "定位当前句", tint = theme.highlightText, modifier = Modifier.size(20.dp))
                }
            }
            Box(
                Modifier.size(40.dp).clickable(
                    interactionSource = presses, indication = null, role = Role.Button, onClick = onStopListening,
                ),
                contentAlignment = Alignment.Center,
            ) {
                Icon(
                    Icons.Default.Close, contentDescription = "退出听书",
                    tint = theme.highlightText, modifier = Modifier.size(17.dp),
                )
            }
        }
    }
}
