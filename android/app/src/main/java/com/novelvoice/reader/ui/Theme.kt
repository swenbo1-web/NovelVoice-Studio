package com.novelvoice.reader.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

enum class ReadingLayoutMode(val label: String) {
    COVER("覆盖翻页"),
    SCROLL("上下滚动");

    companion object {
        fun fromStored(name: String?): ReadingLayoutMode = when (name) {
            "SCROLL" -> SCROLL
            "COVER", "PAGED", null -> COVER
            else -> COVER
        }
    }
}

enum class ReaderThemeMode(
    val label: String,
    val background: Color,
    val surface: Color,
    val divider: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val monologueText: Color,
    val baseHighlightBg: Color,
    val highlightText: Color,
    val accent: Color,
    val isDark: Boolean,
) {
    PAPER(
        label = "羊皮纸",
        background = Color(0xFFF4ECD8),
        surface = Color(0xFFEBE0C8),
        divider = Color(0xFFD8CBB0),
        textPrimary = Color(0xFF2B2318),
        textSecondary = Color(0xFF706350),
        monologueText = Color(0xFF5C4B35),
        baseHighlightBg = Color(0xFF241E17),
        highlightText = Color(0xFFFAF4E6),
        accent = Color(0xFF8A5A2B),
        isDark = false,
    ),
    EYE_GREEN(
        label = "护眼绿",
        background = Color(0xFFD4E7D2),
        surface = Color(0xFFC4DBC2),
        divider = Color(0xFFABC7A8),
        textPrimary = Color(0xFF1E2D21),
        textSecondary = Color(0xFF4D6351),
        monologueText = Color(0xFF35503A),
        baseHighlightBg = Color(0xFF173022),
        highlightText = Color(0xFFEDF7EE),
        accent = Color(0xFF246A45),
        isDark = false,
    ),
    DAY(
        label = "日间纯白",
        background = Color(0xFFFAFAFA),
        surface = Color(0xFFF0F2F5),
        divider = Color(0xFFE1E5EB),
        textPrimary = Color(0xFF1E232A),
        textSecondary = Color(0xFF667080),
        monologueText = Color(0xFF475569),
        baseHighlightBg = Color(0xFF182230),
        highlightText = Color(0xFFF4F7FA),
        accent = Color(0xFF2B62C4),
        isDark = false,
    ),
    NIGHT(
        label = "夜间暗黑",
        background = Color(0xFF0F1115),
        surface = Color(0xFF181C23),
        divider = Color(0xFF262C37),
        textPrimary = Color(0xFFC8CDD6),
        textSecondary = Color(0xFF7A8496),
        monologueText = Color(0xFF9AA5B8),
        baseHighlightBg = Color(0xFF24344B),
        highlightText = Color(0xFFFFFFFF),
        accent = Color(0xFF6EA3FF),
        isDark = true,
    );

    fun activeOverlayColor(alpha: Float): Color = baseHighlightBg.copy(alpha = alpha.coerceIn(0.65f, 1.0f))
}

data class ReaderSettings(
    val themeMode: ReaderThemeMode = ReaderThemeMode.PAPER,
    val layoutMode: ReadingLayoutMode = ReadingLayoutMode.COVER,
    val eyeCareFilterEnabled: Boolean = false,
    val eyeCareStrength: Float = 0.16f,
    val fontSizeSp: Float = 19f,
    val lineHeightSp: Float = 32f,
    val overlayAlpha: Float = 0.92f,
    val listeningTransparency: Float = 0.55f,
    val listeningPosition: ListeningPosition = ListeningPosition(),
    val showSpeakerBadge: Boolean = true,
    val autoFollow: Boolean = true,
)

@Composable
fun NovelVoiceTheme(
    darkTheme: Boolean = false,
    content: @Composable () -> Unit,
) {
    val scheme = if (darkTheme) {
        darkColorScheme(
            primary = Color(0xFF6EA3FF),
            background = Color(0xFF0F1115),
            surface = Color(0xFF181C23),
            onSurface = Color(0xFFE6E9EF),
        )
    } else {
        lightColorScheme(
            primary = Color(0xFF2B62C4),
            background = Color(0xFFF6F4EE),
            surface = Color(0xFFFFFFFF),
            onSurface = Color(0xFF1F2329),
        )
    }
    MaterialTheme(colorScheme = scheme, content = content)
}
