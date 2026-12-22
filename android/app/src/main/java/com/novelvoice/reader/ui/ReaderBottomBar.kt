package com.novelvoice.reader.ui

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.FormatListBulleted
import androidx.compose.material.icons.filled.Headphones
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.roundToInt

internal enum class ReaderPanel { Hidden, Menu, Progress, Audio, AddAudio }

@Composable
internal fun ReadingMenu(
    theme: ReaderThemeMode,
    listening: Boolean,
    onContents: () -> Unit,
    onProgress: () -> Unit,
    onAudio: () -> Unit,
    onSettings: () -> Unit,
) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp)) {
        @Composable
        fun Action(label: String, icon: ImageVector, active: Boolean = false, action: () -> Unit) {
            val color = if (active) theme.accent else theme.textPrimary
            Column(
                Modifier.weight(1f).clip(RoundedCornerShape(12.dp))
                    .clickable(role = Role.Button, onClick = action).padding(vertical = 8.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Icon(icon, contentDescription = null, modifier = Modifier.size(22.dp), tint = color)
                Text(label, fontSize = 12.sp, lineHeight = 16.sp, color = color, maxLines = 1)
            }
        }
        Action("目录", Icons.AutoMirrored.Filled.FormatListBulleted, action = onContents)
        Action("进度", Icons.Default.Tune, action = onProgress)
        Action("听书", Icons.Default.Headphones, listening, onAudio)
        Action("设置", Icons.Default.Settings, action = onSettings)
    }
}

@Composable
internal fun PanelHeader(
    title: String,
    theme: ReaderThemeMode,
    onMenu: () -> Unit,
    action: @Composable () -> Unit = {},
) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onMenu) {
            Icon(Icons.AutoMirrored.Filled.ArrowBack, "返回阅读菜单", tint = theme.textPrimary)
        }
        Text(
            title, fontSize = 14.sp, fontWeight = FontWeight.SemiBold, color = theme.textPrimary,
            modifier = Modifier.weight(1f), maxLines = 1,
        )
        action()
    }
}

@Composable
internal fun ReadingProgressPanel(
    theme: ReaderThemeMode,
    current: Int,
    count: Int,
    paged: Boolean,
    onMenu: () -> Unit,
    previous: (() -> Unit)?,
    next: (() -> Unit)?,
    onSeek: (Int) -> Unit,
) {
    val last = (count - 1).coerceAtLeast(0)
    var draft by remember(count) { mutableStateOf<Float?>(null) }
    val position = draft ?: current.coerceIn(0, last).toFloat()
    val index = position.roundToInt().coerceIn(0, last)
    val percent = ((index + 1) * 100f / count.coerceAtLeast(1)).roundToInt()
    Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        PanelHeader("本章进度", theme, onMenu) {
            val unit = if (paged) "页" else "段"
            Text(
                if (count == 0) "暂无正文" else "${index + 1} / $count $unit  ·  $percent%",
                fontSize = 13.sp, color = theme.textSecondary, modifier = Modifier.padding(end = 12.dp),
            )
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            TextButton(enabled = previous != null, onClick = { previous?.invoke() }) {
                Text("上一章", color = if (previous != null) theme.accent else theme.textSecondary.copy(alpha = 0.5f))
            }
            Slider(
                value = position, enabled = count > 1, valueRange = 0f..last.coerceAtLeast(1).toFloat(),
                onValueChange = { draft = it },
                onValueChangeFinished = { draft?.let { onSeek(it.roundToInt().coerceIn(0, last)) } },
                modifier = Modifier.weight(1f),
                colors = SliderDefaults.colors(thumbColor = theme.accent, activeTrackColor = theme.accent),
            )
            TextButton(enabled = next != null, onClick = { next?.invoke() }) {
                Text("下一章", color = if (next != null) theme.accent else theme.textSecondary.copy(alpha = 0.5f))
            }
        }
    }
}

@Composable
internal fun AddAudioPanel(
    theme: ReaderThemeMode,
    onMenu: () -> Unit,
    onScan: () -> Unit,
    onPick: () -> Unit,
) {
    Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
        PanelHeader("本章还没有配音", theme, onMenu)
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            TextButton(onClick = onPick, modifier = Modifier.weight(1f)) { Text("选择文件", color = theme.accent) }
            Button(
                onClick = onScan, modifier = Modifier.weight(1f),
                colors = ButtonDefaults.buttonColors(containerColor = theme.baseHighlightBg, contentColor = theme.highlightText),
            ) { Text("扫描音频包") }
        }
    }
}
