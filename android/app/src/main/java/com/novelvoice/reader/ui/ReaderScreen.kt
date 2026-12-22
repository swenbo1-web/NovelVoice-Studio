package com.novelvoice.reader.ui

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsDraggedAsState
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.MenuBook
import androidx.compose.material.icons.filled.Bookmark
import androidx.compose.material.icons.filled.BookmarkBorder
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Headphones
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.SkipNext
import androidx.compose.material.icons.filled.SkipPrevious
import androidx.compose.material.icons.filled.SwapVert
import androidx.compose.material.icons.filled.Timer
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.TabRowDefaults
import androidx.compose.material3.TabRowDefaults.tabIndicatorOffset
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookmarkEntity
import com.novelvoice.reader.data.TimelineSegment
import com.novelvoice.reader.data.TxtChapterSplitter
import com.novelvoice.reader.player.PlaybackController
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

private sealed interface LandingTarget {
    data class Top(val autoPlay: Boolean = false) : LandingTarget
    data object LastPage : LandingTarget
    data class Segment(val segId: Long, val autoPlay: Boolean = false) : LandingTarget
}

private data class ReaderPlayerSnapshot(
    val isPlaying: Boolean = false,
    val activeSegId: Long = -1L,
    val currentBookId: String? = null,
    val currentChapterId: Int = -1,
)

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun ReaderScreen(
    bookId: String,
    db: AppDatabase,
    importer: AbkImporter,
    player: PlaybackController,
    settings: ReaderSettings,
    onSettingsChange: (ReaderSettings) -> Unit,
    onPersistProgress: (chapterId: Int, posMs: Long, segId: Long) -> Unit,
    onBack: () -> Unit,
    onImportAudioPack: () -> Unit,
    onOpenLocalScanForBook: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    val textMeasurer = rememberTextMeasurer()
    val lifecycleOwner = LocalLifecycleOwner.current

    val storedChapters by remember(db, bookId) { db.chapterDao().observeChapters(bookId) }.collectAsState(initial = emptyList())
    val suffixes = remember(storedChapters) { TxtChapterSplitter.repeatedSuffixes(storedChapters.map { it.title }) }
    val chapters = remember(storedChapters, suffixes) {
        if (suffixes.isEmpty()) storedChapters else storedChapters.map { ch ->
            val title = TxtChapterSplitter.displayTitle(ch.title, suffixes)
            if (title == ch.title) ch else ch.copy(title = title)
        }
    }
    val bookmarks by remember(db, bookId) { db.bookmarkDao().observeBookmarks(bookId) }.collectAsState(initial = emptyList())

    // Subscribe only to minimal playback fields to avoid 80ms full-screen recompositions
    val playerSnap by remember(player) {
        player.state
            .map {
                ReaderPlayerSnapshot(
                    isPlaying = it.isPlaying,
                    activeSegId = it.activeSegId,
                    currentBookId = it.currentBookId,
                    currentChapterId = it.currentChapterId,
                )
            }
            .distinctUntilChanged()
    }.collectAsState(initial = ReaderPlayerSnapshot())

    var bookTitle by remember { mutableStateOf("") }
    var currentChapterId by remember { mutableIntStateOf(1) }
    var loadedChapterId by remember { mutableIntStateOf(-1) }
    var flatSegments by remember { mutableStateOf<List<TimelineSegment>>(emptyList()) }
    var paragraphStartIds by remember { mutableStateOf<Set<Long>>(emptySet()) }
    var pendingLanding by remember { mutableStateOf<LandingTarget?>(null) }
    var initialBookLoaded by remember { mutableStateOf(false) }

    // Deterministic reading position tracking
    var currentAnchorSegId by remember { mutableLongStateOf(-1L) }
    var latestPages by remember { mutableStateOf<List<ReaderPage>>(emptyList()) }

    // Listening mode (strictly off by default so tapping never triggers audio unexpectedly)
    var isListeningMode by remember(bookId) {
        val snap = player.state.value
        mutableStateOf(snap.currentBookId == bookId && snap.isPlaying)
    }
    var pendingListenSegment by remember { mutableStateOf<TimelineSegment?>(null) }

    // UI chrome states
    var panel by remember(bookId) { mutableStateOf(ReaderPanel.Hidden) }
    val showChrome = panel != ReaderPanel.Hidden
    fun toggleChrome() {
        pendingListenSegment = null
        panel = if (panel == ReaderPanel.Hidden) ReaderPanel.Menu else ReaderPanel.Hidden
    }
    var showTocSheet by remember { mutableStateOf(false) }
    var tocTab by remember { mutableIntStateOf(0) } // 0 = 目录, 1 = 书签
    var showSettingsSheet by remember { mutableStateOf(false) }
    var showSleepSheet by remember { mutableStateOf(false) }
    var actionSegment by remember { mutableStateOf<TimelineSegment?>(null) }
    var toastMsg by remember { mutableStateOf<String?>(null) }
    var isFollowing by remember { mutableStateOf(true) }
    var clockText by remember { mutableStateOf("") }

    val scrollListState = rememberLazyListState()
    val theme = settings.themeMode

    fun showToast(msg: String) {
        toastMsg = msg
    }

    LaunchedEffect(toastMsg) {
        if (toastMsg != null) {
            delay(1800)
            toastMsg = null
        }
    }

    // Surface audio playback errors instead of failing silently
    val playerLastError by remember(player) {
        player.state.map { it.lastError }.distinctUntilChanged()
    }.collectAsState(initial = null)
    LaunchedEffect(playerLastError) {
        val err = playerLastError
        if (!err.isNullOrBlank()) {
            showToast(err)
            player.clearError()
        }
    }

    // Update subtle clock every 30s
    LaunchedEffect(Unit) {
        val fmt = SimpleDateFormat("HH:mm", Locale.getDefault())
        while (true) {
            clockText = fmt.format(Date())
            delay(30_000L)
        }
    }

    // Load initial book progress ONCE
    LaunchedEffect(bookId) {
        val book = withContext(Dispatchers.IO) { db.bookDao().getBook(bookId) }
        if (book != null) {
            bookTitle = book.title
            currentChapterId = book.lastChapterId.coerceAtLeast(1)
            pendingLanding = if (book.lastSegId >= 0L) {
                LandingTarget.Segment(book.lastSegId)
            } else {
                LandingTarget.Top()
            }
            if (book.lastSegId >= 0L) {
                currentAnchorSegId = book.lastSegId
            }
        } else {
            pendingLanding = LandingTarget.Top()
        }
        initialBookLoaded = true
    }

    val currentChapter = remember(chapters, currentChapterId) { chapters.find { it.chapterId == currentChapterId } }
    val chapterBookmarks = remember(bookmarks, currentChapterId) {
        bookmarks.filter { it.chapterId == currentChapterId }.mapTo(hashSetOf()) { it.segId }
    }

    val displayActiveSegId = if (
        isListeningMode &&
        playerSnap.currentBookId == bookId &&
        playerSnap.currentChapterId == currentChapterId
    ) {
        playerSnap.activeSegId
    } else {
        -1L
    }

    val activeFlatIndex = remember(flatSegments, displayActiveSegId) {
        if (displayActiveSegId < 0L) -1 else flatSegments.indexOfFirst { it.segId == displayActiveSegId }
    }

    fun currentFocusSegment(): TimelineSegment? {
        if (isListeningMode && isFollowing && activeFlatIndex >= 0) {
            flatSegments.getOrNull(activeFlatIndex)?.let { return it }
        }
        if (settings.layoutMode == ReadingLayoutMode.COVER) {
            if (currentAnchorSegId >= 0L) {
                flatSegments.find { it.segId == currentAnchorSegId }?.let { return it }
            }
            return flatSegments.firstOrNull()
        }
        // In Scroll mode index 0 is chapter_header, segments start at index 1
        val firstVisSegIdx = (scrollListState.firstVisibleItemIndex - 1).coerceAtLeast(0)
        return flatSegments.getOrNull(firstVisSegIdx) ?: flatSegments.firstOrNull()
    }

    fun currentVisibleVoicedSegment(): TimelineSegment? {
        if (settings.layoutMode == ReadingLayoutMode.COVER) {
            val page = findPageIndexForSegment(latestPages, currentAnchorSegId)
            return findFirstVoicedSegmentOnPage(latestPages, page, flatSegments)
        }
        val firstVisSegIdx = (scrollListState.firstVisibleItemIndex - 1).coerceAtLeast(0)
        val lastVisSegIdx = (scrollListState.layoutInfo.visibleItemsInfo.lastOrNull()?.index?.minus(1) ?: firstVisSegIdx)
            .coerceIn(firstVisSegIdx, (flatSegments.size - 1).coerceAtLeast(0))
        for (i in firstVisSegIdx..lastVisSegIdx) {
            val s = flatSegments.getOrNull(i)
            if (s != null && s.startMs >= 0L) return s
        }
        return flatSegments.firstOrNull { it.startMs >= 0L }
    }

    fun saveCurrentReadingPosition() {
        if (!initialBookLoaded || loadedChapterId != currentChapterId || flatSegments.isEmpty()) return
        val target = currentFocusSegment() ?: return
        val segId = target.segId
        val posMs = target.startMs.coerceAtLeast(0L)
        if (settings.layoutMode == ReadingLayoutMode.SCROLL) currentAnchorSegId = segId
        onPersistProgress(currentChapterId, posMs, segId)
    }

    val latestSaveFn by rememberUpdatedState(::saveCurrentReadingPosition)

    // Persist progress when app goes to background or reader leaves composition
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE || event == Lifecycle.Event.ON_STOP) {
                latestSaveFn()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            latestSaveFn()
        }
    }

    fun markCurrentChapterRead() {
        val chId = currentChapterId
        scope.launch(Dispatchers.IO) {
            db.chapterDao().markChapterRead(bookId, chId)
        }
    }

    fun exitListeningMode(toast: String = "已退出听书模式") {
        player.stopListening()
        isListeningMode = false
        panel = ReaderPanel.Hidden
        pendingListenSegment = null
        showToast(toast)
    }

    fun startListeningFromCurrentPosition(explicitSegment: TimelineSegment? = null) {
        val ch = currentChapter ?: return
        if (!ch.hasAudio || ch.audioPath.isNullOrBlank()) {
            showToast("本章暂无配音音频，请先导入或扫描音频包")
            return
        }
        val target = explicitSegment ?: currentVisibleVoicedSegment()
        isListeningMode = true
        isFollowing = true
        pendingListenSegment = null
        panel = ReaderPanel.Hidden
        player.loadChapterAudio(
            bookId = bookId,
            chapterId = ch.chapterId,
            chapterTitle = ch.title,
            bookTitle = bookTitle,
            audioPath = ch.audioPath,
            segments = flatSegments,
            startPosMs = target?.startMs?.coerceAtLeast(0L) ?: 0L,
            autoPlay = true,
            forceSeek = true,
        )

    }

    fun switchToChapter(
        targetChId: Int,
        landing: LandingTarget = LandingTarget.Top(),
        markPrevRead: Boolean = false,
    ) {
        if (targetChId == currentChapterId && landing is LandingTarget.Top) {
            pendingLanding = landing
            return
        }
        if (markPrevRead) {
            markCurrentChapterRead()
        }
        pendingListenSegment = null
        pendingLanding = landing
        isFollowing = true
        currentAnchorSegId = -1L
        currentChapterId = targetChId
        val initialSegId = (landing as? LandingTarget.Segment)?.segId ?: -1L
        onPersistProgress(targetChId, 0L, initialSegId)
    }

    // Load chapter JSON (and audio ONLY when listening mode is active or explicitly requested)
    LaunchedEffect(initialBookLoaded, currentChapter?.chapterId, currentChapter?.hasAudio, currentChapter?.jsonPath) {
        if (!initialBookLoaded) return@LaunchedEffect
        val ch = currentChapter ?: return@LaunchedEffect
        val loaded = withContext(Dispatchers.IO) {
            runCatching { importer.loadTimeline(ch.jsonPath) }.getOrNull()
        }
        val pStarts = mutableSetOf<Long>()
        val segs = mutableListOf<TimelineSegment>()
        loaded?.paragraphs?.forEachIndexed { idx, p ->
            p.segments.firstOrNull()?.let { first ->
                if (idx > 0) pStarts.add(first.segId)
            }
            segs.addAll(p.segments)
        }
        paragraphStartIds = pStarts
        flatSegments = segs
        loadedChapterId = ch.chapterId

        val shouldAutoPlay = when (val land = pendingLanding) {
            is LandingTarget.Top -> land.autoPlay
            is LandingTarget.Segment -> land.autoPlay
            else -> false
        }

        if (isListeningMode || shouldAutoPlay) {
            if (ch.hasAudio && !ch.audioPath.isNullOrBlank()) {
                val landSegId = (pendingLanding as? LandingTarget.Segment)?.segId ?: -1L
                val startPos = if (landSegId >= 0L) {
                    segs.find { it.segId == landSegId }?.startMs?.coerceAtLeast(0L) ?: 0L
                } else {
                    0L
                }
                isListeningMode = true
                player.loadChapterAudio(
                    bookId = bookId,
                    chapterId = ch.chapterId,
                    chapterTitle = ch.title,
                    bookTitle = bookTitle,
                    audioPath = ch.audioPath,
                    segments = segs,
                    startPosMs = startPos,
                    autoPlay = shouldAutoPlay || playerSnap.isPlaying,
                    forceSeek = shouldAutoPlay,
                )
            } else if (isListeningMode) {
                exitListeningMode("本章为纯文字，已退出听书模式")
            }
        }
        isFollowing = true
    }

    // Intercept system back button cleanly
    BackHandler {
        when {
            pendingListenSegment != null -> pendingListenSegment = null
            showChrome -> panel = if (panel == ReaderPanel.Menu) ReaderPanel.Hidden else ReaderPanel.Menu
            else -> {
                saveCurrentReadingPosition()
                onBack()
            }
        }
    }

    // Auto-advance to next chapter when audio ends (ONLY in listening mode)
    DisposableEffect(player, bookId) {
        player.setOnChapterEnded {
            if (!isListeningMode) return@setOnChapterEnded
            markCurrentChapterRead()
            val next = chapters.firstOrNull { it.chapterId > currentChapterId }
            if (next != null && next.hasAudio) {
                switchToChapter(next.chapterId, LandingTarget.Top(autoPlay = true), markPrevRead = false)
            } else {
                exitListeningMode("本章朗读完毕（后续章节暂无音频）")
            }
        }
        onDispose { player.setOnChapterEnded(null) }
    }

    // Scroll Mode: detect manual scroll -> pause auto-follow & persist when idle
    val isDraggingList by scrollListState.interactionSource.collectIsDraggedAsState()
    LaunchedEffect(isDraggingList) {
        if (isDraggingList) isFollowing = false
    }
    LaunchedEffect(scrollListState, settings.layoutMode) {
        if (settings.layoutMode != ReadingLayoutMode.SCROLL) return@LaunchedEffect
        // Ignore the initial idle value while restoring the cover-mode anchor.
        snapshotFlow { scrollListState.isScrollInProgress }.drop(1).collect { scrolling ->
            if (!scrolling && pendingLanding == null) latestSaveFn()
        }
    }

    // Scroll Mode: mark chapter read near bottom
    val reachedBottom by remember {
        derivedStateOf {
            val info = scrollListState.layoutInfo
            val last = info.visibleItemsInfo.lastOrNull() ?: return@derivedStateOf false
            info.totalItemsCount > 2 && last.index >= info.totalItemsCount - 2
        }
    }
    LaunchedEffect(reachedBottom, currentChapterId, settings.layoutMode) {
        if (settings.layoutMode == ReadingLayoutMode.SCROLL && reachedBottom &&
            loadedChapterId == currentChapterId && flatSegments.isNotEmpty() && currentChapter?.isRead == false
        ) {
            markCurrentChapterRead()
        }
    }

    // Scroll Mode: deterministic landing & layout-switch anchor restore
    LaunchedEffect(loadedChapterId, flatSegments, pendingLanding, settings.layoutMode) {
        if (settings.layoutMode != ReadingLayoutMode.SCROLL) return@LaunchedEffect
        if (loadedChapterId != currentChapterId || flatSegments.isEmpty()) return@LaunchedEffect
        when (val land = pendingLanding) {
            is LandingTarget.Top -> {
                scrollListState.scrollToItem(0)
                currentAnchorSegId = flatSegments.firstOrNull()?.segId ?: -1L
                pendingLanding = null
            }
            LandingTarget.LastPage -> {
                scrollListState.scrollToItem(flatSegments.size) // index 0 is header
                currentAnchorSegId = flatSegments.lastOrNull()?.segId ?: -1L
                pendingLanding = null
            }
            is LandingTarget.Segment -> {
                val idx = flatSegments.indexOfFirst { it.segId == land.segId }
                scrollListState.scrollToItem(if (idx >= 0) idx + 1 else 0)
                currentAnchorSegId = if (idx >= 0) land.segId else (flatSegments.firstOrNull()?.segId ?: -1L)
                pendingLanding = null
            }
            null -> {
                if (currentAnchorSegId >= 0L) {
                    val idx = flatSegments.indexOfFirst { it.segId == currentAnchorSegId }
                    if (idx >= 0) {
                        scrollListState.scrollToItem(idx + 1)
                    }
                }
            }
        }
    }

    // Scroll Mode: auto-follow active sentence when listening
    LaunchedEffect(activeFlatIndex, isListeningMode, isFollowing, settings.autoFollow, settings.layoutMode) {
        if (settings.layoutMode == ReadingLayoutMode.SCROLL && isListeningMode && isFollowing && settings.autoFollow && activeFlatIndex >= 0) {
            val targetItem = activeFlatIndex + 1
            val layout = scrollListState.layoutInfo
            val visible = layout.visibleItemsInfo.find { it.index == targetItem }
            if (visible == null || visible.offset < 100 || visible.offset > layout.viewportEndOffset - 260) {
                scrollListState.animateScrollToItem(index = (targetItem - 1).coerceAtLeast(0))
            }
        }
    }

    fun toggleBookmark(seg: TimelineSegment?) {
        val target = seg ?: currentFocusSegment() ?: return
        val ch = currentChapter ?: return
        scope.launch {
            val existing = withContext(Dispatchers.IO) {
                db.bookmarkDao().findBySegment(bookId, ch.chapterId, target.segId)
            }
            if (existing != null) {
                withContext(Dispatchers.IO) { db.bookmarkDao().delete(existing.id) }
                showToast("已移除书签")
            } else {
                withContext(Dispatchers.IO) {
                    db.bookmarkDao().insert(
                        BookmarkEntity(
                            bookId = bookId,
                            chapterId = ch.chapterId,
                            chapterTitle = ch.title,
                            segId = target.segId,
                            positionMs = target.startMs.coerceAtLeast(0L),
                            excerpt = target.text.take(60),
                        )
                    )
                }
                showToast("🔖 已添加书签")
            }
        }
    }

    val bookmarkId = if (displayActiveSegId >= 0L && isFollowing) displayActiveSegId else currentAnchorSegId
    val isCurrentBookmarked = bookmarkId in chapterBookmarks

    val prevChapter = remember(chapters, currentChapterId) { chapters.lastOrNull { it.chapterId < currentChapterId } }
    val nextChapter = remember(chapters, currentChapterId) { chapters.firstOrNull { it.chapterId > currentChapterId } }

    Box(modifier = Modifier.fillMaxSize().background(theme.background)) {
        // Main Reading Surface (Cover Page-Turn OR Scroll)
        Column(modifier = Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding()) {
            // Subtle persistent micro header
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                    ) { toggleChrome() }
                    .padding(horizontal = 18.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    currentChapter?.title ?: bookTitle,
                    fontSize = 11.sp,
                    color = theme.textSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                val statusLabel = when {
                    isListeningMode && playerSnap.isPlaying -> "🎧 听书中"
                    isListeningMode -> "🎧 已暂停"
                    currentChapter?.hasAudio == true -> "🎧 可听书"
                    else -> "📖 纯文字"
                }
                Text(
                    statusLabel,
                    fontSize = 11.sp,
                    color = if (isListeningMode) theme.accent else theme.textSecondary,
                    fontWeight = if (isListeningMode) FontWeight.SemiBold else FontWeight.Normal,
                )
            }

            val footerHeight = with(density) { 16.sp.toDp() + 12.dp }
            if (loadedChapterId != currentChapterId && initialBookLoaded && currentChapter != null) {
                // Keep the same chapter card until its own text is ready. Never
                // bind the new title to the previous chapter's first page.
                val label = when {
                    loadedChapterId < 0 -> "正在加载"
                    loadedChapterId < currentChapterId -> "下一章"
                    else -> "上一章"
                }
                Box(Modifier.weight(1f)) { ChapterTransitionCard(label, currentChapter.title, theme) }
                if (settings.layoutMode == ReadingLayoutMode.COVER) Spacer(Modifier.height(footerHeight))
            } else if (settings.layoutMode == ReadingLayoutMode.COVER) {
                BoxWithConstraints(modifier = Modifier.weight(1f).fillMaxWidth()) {
                    val widthPx = with(density) { constraints.maxWidth - 2 * 18.dp.roundToPx() }
                    val heightPx = with(density) { constraints.maxHeight - footerHeight.roundToPx() - 2 * 6.dp.roundToPx() }
                    val title = currentChapter?.title.orEmpty()
                    val pages = remember(
                        loadedChapterId, flatSegments, paragraphStartIds, title, widthPx, heightPx, textMeasurer,
                        settings.fontSizeSp, settings.lineHeightSp, settings.showSpeakerBadge,
                    ) {
                        paginateSegmentsMeasured(
                            chapterTitle = title,
                            segments = flatSegments,
                            paragraphStartSegIds = paragraphStartIds,
                            availableWidthPx = widthPx,
                            availableHeightPx = heightPx,
                            fontSizeSp = settings.fontSizeSp,
                            lineHeightSp = settings.lineHeightSp,
                            showSpeakerBadge = settings.showSpeakerBadge,
                            textMeasurer = textMeasurer,
                            density = density,
                        )
                    }

                    // Resolve the landing before drawing, including after a font
                    // change. A post-frame jump would briefly display page zero.
                    val currentPage = remember(pages, pendingLanding, currentAnchorSegId) {
                        when (val land = pendingLanding) {
                            is LandingTarget.Top -> 0
                            LandingTarget.LastPage -> pages.lastIndex
                            is LandingTarget.Segment -> findPageIndexForSegment(pages, land.segId)
                            null -> findPageIndexForSegment(pages, currentAnchorSegId)
                        }
                    }
                    SideEffect {
                        latestPages = pages
                        if (loadedChapterId == currentChapterId && flatSegments.isNotEmpty() && pendingLanding != null) {
                            currentAnchorSegId = findAnchorSegmentOnPage(pages, currentPage)?.segId ?: -1L
                            pendingLanding = null
                        }
                    }

                    LaunchedEffect(currentPage, loadedChapterId, pages.size) {
                        if (loadedChapterId != currentChapterId || flatSegments.isEmpty()) return@LaunchedEffect
                        if (currentPage == pages.lastIndex && currentChapter?.isRead == false) markCurrentChapterRead()
                        delay(300L)
                        latestSaveFn()
                    }

                    val followPage = remember(pages, displayActiveSegId, isFollowing, settings.autoFollow) {
                        if (displayActiveSegId >= 0L && isFollowing && settings.autoFollow) {
                            pages.indexOfFirst { page -> page.segments.any { it.segId == displayActiveSegId } }.takeIf { it >= 0 }
                        } else null
                    }

                    Column(modifier = Modifier.fillMaxSize()) {
                        CoverPageReader(
                            pages = pages,
                            currentPage = currentPage,
                            theme = theme,
                            hasPrevChapter = prevChapter != null,
                            hasNextChapter = nextChapter != null,
                            prevChapterTitle = prevChapter?.title ?: "",
                            nextChapterTitle = nextChapter?.title ?: "",
                            isChromeVisible = showChrome,
                            isListeningMode = isListeningMode,
                            hasPendingListenConfirm = pendingListenSegment != null,
                            followPage = followPage,
                            onPageChanged = { nextIdx, manual ->
                                if (manual) isFollowing = false
                                currentAnchorSegId = findAnchorSegmentOnPage(pages, nextIdx)?.segId ?: -1L
                            },
                            onPrevChapter = {
                                prevChapter?.let { switchToChapter(it.chapterId, LandingTarget.LastPage) }
                            },
                            onNextChapter = {
                                nextChapter?.let { switchToChapter(it.chapterId, LandingTarget.Top()) }
                            },
                            onToggleChrome = { toggleChrome() },
                            onDismissPendingListen = { pendingListenSegment = null },
                            onBoundaryToast = ::showToast,
                            modifier = Modifier.weight(1f).fillMaxWidth(),
                        ) { page, onTapZone ->
                            val tapZone by rememberUpdatedState(onTapZone)
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .pointerInput(Unit) {
                                        detectTapGestures(
                                            onTap = { offset ->
                                                val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                                                tapZone(frac)
                                            }
                                        )
                                    }
                                    .padding(horizontal = 18.dp, vertical = 6.dp)
                            ) {
                                // A long TXT paragraph may exceed one screen. Keep it
                                // scrollable without changing its audio/paragraph ID.
                                val content = if (page.segments.size == 1) {
                                    Modifier.fillMaxSize().verticalScroll(rememberScrollState())
                                } else Modifier.fillMaxSize()
                                Column(modifier = content) {
                                    if (page.isFirstPage) {
                                        Text(
                                            currentChapter?.title ?: "",
                                            style = chapterTitleStyle(settings.fontSizeSp),
                                            color = theme.textPrimary,
                                            modifier = Modifier.padding(bottom = 14.dp),
                                        )
                                    }
                                    page.segments.forEachIndexed { idx, seg ->
                                        val isNewPara = idx > 0 && seg.segId in paragraphStartIds
                                        if (isNewPara) Spacer(Modifier.height(10.dp))
                                        SegmentBlock(
                                            seg = seg,
                                            isActive = seg.segId == displayActiveSegId && displayActiveSegId >= 0L,
                                            isPendingConfirm = isListeningMode && pendingListenSegment?.segId == seg.segId,
                                            isBookmarked = seg.segId in chapterBookmarks,
                                            settings = settings,
                                            onTapWithFraction = { xFrac ->
                                                when {
                                                    showChrome -> panel = ReaderPanel.Hidden
                                                    isListeningMode -> {
                                                        if (seg.startMs >= 0L) {
                                                            pendingListenSegment = if (pendingListenSegment?.segId == seg.segId) null else seg
                                                        } else {
                                                            pendingListenSegment = null
                                                            toggleChrome()
                                                        }
                                                    }
                                                    else -> onTapZone(xFrac)
                                                }
                                            },
                                            onLongPress = { actionSegment = seg },
                                        )
                                    }
                                }
                            }
                        }

                        // Chapter page and clock. The menu exposes detailed progress.
                        val totalPages = pages.size.coerceAtLeast(1)
                        val safePage = currentPage.coerceIn(0, totalPages - 1)
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null,
                                ) { toggleChrome() }
                                .height(footerHeight)
                                .padding(horizontal = 18.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                "本章  ${safePage + 1} / $totalPages 页",
                                fontSize = 11.sp,
                                lineHeight = 16.sp,
                                maxLines = 1,
                                color = theme.textSecondary,
                            )
                            Text(
                                clockText,
                                fontSize = 11.sp,
                                lineHeight = 16.sp,
                                maxLines = 1,
                                color = theme.textSecondary,
                            )
                        }
                    }
                }
            } else {
                // ---------------- SCROLL (LazyColumn) MODE ----------------

                LazyColumn(
                    state = scrollListState,
                    modifier = Modifier.weight(1f).fillMaxWidth(),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 14.dp),
                ) {
                    item(key = "chapter_header") {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null,
                                ) { toggleChrome() }
                                .padding(bottom = 18.dp),
                        ) {
                            Text(
                                currentChapter?.title ?: "",
                                fontSize = (settings.fontSizeSp + 5).sp,
                                fontWeight = FontWeight.Bold,
                                color = theme.textPrimary,
                                lineHeight = (settings.fontSizeSp + 12).sp,
                            )
                        }
                    }

                    itemsIndexed(
                        items = flatSegments,
                        key = { _, seg -> seg.segId },
                    ) { idx, seg ->
                        if (idx > 0 && seg.segId in paragraphStartIds) {
                            Spacer(Modifier.height(10.dp))
                        }
                        SegmentBlock(
                            seg = seg,
                            isActive = seg.segId == displayActiveSegId && displayActiveSegId >= 0L,
                            isPendingConfirm = isListeningMode && pendingListenSegment?.segId == seg.segId,
                            isBookmarked = seg.segId in chapterBookmarks,
                            settings = settings,
                            onTapWithFraction = { _ ->
                                when {
                                    showChrome -> panel = ReaderPanel.Hidden
                                    isListeningMode -> {
                                        if (seg.startMs >= 0L) {
                                            pendingListenSegment = if (pendingListenSegment?.segId == seg.segId) null else seg
                                        } else {
                                            pendingListenSegment = null
                                            toggleChrome()
                                        }
                                    }
                                    else -> toggleChrome()
                                }
                            },
                            onLongPress = { actionSegment = seg },
                        )
                    }

                    item(key = "chapter_footer") {
                        Spacer(Modifier.height(16.dp))
                        HorizontalDivider(color = theme.divider)
                        Box(Modifier.fillMaxWidth().padding(top = 10.dp, bottom = 64.dp), contentAlignment = Alignment.Center) {
                            if (nextChapter == null) {
                                Text("已读至全书末尾", color = theme.textSecondary, fontSize = 13.sp)
                            } else {
                                TextButton(onClick = { switchToChapter(nextChapter.chapterId, markPrevRead = true) }) {
                                    Text("下一章  ·  ${nextChapter.title}", maxLines = 1, overflow = TextOverflow.Ellipsis, color = theme.accent)
                                }
                            }
                        }
                    }
                }
            }
        }

        // Top Overlay Toolbar
        AnimatedVisibility(
            visible = showChrome,
            enter = slideInVertically { -it } + fadeIn(),
            exit = slideOutVertically { -it } + fadeOut(),
            modifier = Modifier.align(Alignment.TopCenter),
        ) {
            Surface(
                color = theme.surface.copy(alpha = 0.97f),
                shadowElevation = 4.dp,
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .statusBarsPadding()
                        .padding(horizontal = 4.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    IconButton(onClick = {
                        saveCurrentReadingPosition()
                        onBack()
                    }) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回书架", tint = theme.textPrimary)
                    }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            currentChapter?.title ?: bookTitle,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = theme.textPrimary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            bookTitle,
                            fontSize = 11.sp,
                            color = theme.textSecondary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    IconButton(onClick = { toggleBookmark(null) }) {
                        Icon(
                            if (isCurrentBookmarked) Icons.Default.Bookmark else Icons.Default.BookmarkBorder,
                            contentDescription = "书签",
                            tint = if (isCurrentBookmarked) theme.accent else theme.textPrimary,
                        )
                    }
                }
            }
        }

        // Exactly one bottom surface is active. The floating player only
        // belongs to immersive reading, never to a menu or confirmation.
        val showLocate = isListeningMode && !isFollowing && activeFlatIndex >= 0
        val pending = pendingListenSegment
        val returnToMenu = { panel = ReaderPanel.Menu }
        when {
            showChrome -> Surface(
                modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
                color = theme.surface, contentColor = theme.textPrimary,
                shadowElevation = 6.dp,
            ) {
                Column(Modifier.navigationBarsPadding().verticalScroll(rememberScrollState())) {
                    when (panel) {
                        ReaderPanel.Menu -> ReadingMenu(
                            theme = theme, listening = isListeningMode,
                            onContents = {
                                panel = ReaderPanel.Hidden
                                tocTab = 0
                                showTocSheet = true
                            },
                            onProgress = { panel = ReaderPanel.Progress },
                            onAudio = {
                                when {
                                    isListeningMode -> panel = ReaderPanel.Audio
                                    currentChapter?.hasAudio != true -> panel = ReaderPanel.AddAudio
                                    else -> startListeningFromCurrentPosition()
                                }
                            },
                            onSettings = {
                                panel = ReaderPanel.Hidden
                                showSettingsSheet = true
                            },
                        )
                        ReaderPanel.Progress -> {
                            val paged = settings.layoutMode == ReadingLayoutMode.COVER
                            val firstSegment by remember(scrollListState) {
                                derivedStateOf { (scrollListState.firstVisibleItemIndex - 1).coerceAtLeast(0) }
                            }
                            val current = if (paged) findPageIndexForSegment(latestPages, currentAnchorSegId)
                                else firstSegment
                            ReadingProgressPanel(
                                theme, current,
                                count = if (paged) latestPages.size else flatSegments.size,
                                paged = paged, onMenu = returnToMenu,
                                previous = prevChapter?.let { chapter ->
                                    {
                                        panel = ReaderPanel.Hidden
                                        switchToChapter(chapter.chapterId)
                                    }
                                },
                                next = nextChapter?.let { chapter ->
                                    {
                                        panel = ReaderPanel.Hidden
                                        switchToChapter(chapter.chapterId)
                                    }
                                },
                                onSeek = { index ->
                                    panel = ReaderPanel.Hidden
                                    if (isListeningMode) isFollowing = false
                                    if (paged) {
                                        currentAnchorSegId = findAnchorSegmentOnPage(latestPages, index)?.segId ?: -1L
                                    } else {
                                        scope.launch {
                                            scrollListState.scrollToItem(if (index == 0) 0 else index + 1)
                                            latestSaveFn()
                                        }
                                    }
                                },
                            )
                        }
                        ReaderPanel.Audio -> AudioControlPanel(
                            player = player, theme = theme,
                            onMenu = returnToMenu,
                            onOpenSleepSheet = { showSleepSheet = true },
                            onExitListening = { exitListeningMode() },
                        )
                        ReaderPanel.AddAudio -> AddAudioPanel(
                            theme, onMenu = returnToMenu,
                            onScan = {
                                panel = ReaderPanel.Hidden
                                onOpenLocalScanForBook()
                            },
                            onPick = {
                                panel = ReaderPanel.Hidden
                                onImportAudioPack()
                            },
                        )
                        ReaderPanel.Hidden -> Unit
                    }
                }
            }
            isListeningMode && pending != null -> Surface(
                modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth(),
                color = theme.surface,
                shadowElevation = 6.dp,
            ) {
                Row(
                    modifier = Modifier.navigationBarsPadding().padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        pending.text, modifier = Modifier.weight(1f), color = theme.textPrimary,
                        fontSize = 13.sp, maxLines = 2, overflow = TextOverflow.Ellipsis,
                    )
                    TextButton(onClick = { pendingListenSegment = null }) { Text("取消", color = theme.textSecondary) }
                    Button(
                        onClick = {
                            isFollowing = true
                            player.seekToSegment(pending, autoPlay = true)
                            pendingListenSegment = null
                        },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = theme.baseHighlightBg, contentColor = theme.highlightText,
                        ),
                    ) { Text("从这里听") }
                }
            }
            isListeningMode && !showTocSheet && !showSettingsSheet && actionSegment == null -> ListeningControls(
                settings = settings,
                isPlaying = playerSnap.isPlaying,
                showLocateButton = showLocate,
                onLocate = {
                    isFollowing = true
                    if (settings.layoutMode == ReadingLayoutMode.SCROLL) {
                        scope.launch { scrollListState.animateScrollToItem(activeFlatIndex + 1) }
                    } else if (!settings.autoFollow) {
                        currentAnchorSegId = displayActiveSegId
                    }
                },
                onPositionChange = { onSettingsChange(settings.copy(listeningPosition = it)) },
                onTogglePlayPause = { player.togglePlayPause() },
                onOpenPanel = { panel = ReaderPanel.Audio },
                onStopListening = { exitListeningMode() },
            )
        }

        // Transient Toast Pill
        AnimatedVisibility(
            visible = toastMsg != null,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier.align(Alignment.Center),
        ) {
            Surface(
                color = Color(0xDD1A1D24),
                shape = RoundedCornerShape(999.dp),
            ) {
                Text(
                    toastMsg ?: "",
                    color = Color.White,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                )
            }
        }

        // Global Eye-Care Warm Amber Screen Veil (100% touch-through)
        if (settings.eyeCareFilterEnabled) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFFFFA726).copy(alpha = settings.eyeCareStrength.coerceIn(0.06f, 0.32f)))
            )
        }
    }

    // ==================== Bottom Sheet: 目录 & 书签 ====================
    if (showTocSheet) {
        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        var searchQuery by remember { mutableStateOf("") }
        var onlyVoiced by remember { mutableStateOf(false) }
        var reverseOrder by remember { mutableStateOf(false) }
        val tocListState = rememberLazyListState()

        val filteredChapters = remember(chapters, searchQuery, onlyVoiced, reverseOrder) {
            var list = chapters
            if (onlyVoiced) list = list.filter { it.hasAudio }
            if (searchQuery.isNotBlank()) {
                val q = searchQuery.trim()
                list = list.filter { it.title.contains(q, ignoreCase = true) }
            }
            if (reverseOrder) list.reversed() else list
        }

        LaunchedEffect(tocTab, searchQuery, onlyVoiced, reverseOrder, filteredChapters.size) {
            if (tocTab == 0 && filteredChapters.isNotEmpty()) {
                val idx = filteredChapters.indexOfFirst { it.chapterId == currentChapterId }
                tocListState.scrollToItem(if (searchQuery.isBlank() && idx >= 0) idx else 0)
            }
        }

        ModalBottomSheet(
            onDismissRequest = { showTocSheet = false },
            sheetState = sheetState,
            containerColor = theme.surface,
            contentColor = theme.textPrimary,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(540.dp)
                    .padding(horizontal = 16.dp)
            ) {
                TabRow(
                    selectedTabIndex = tocTab,
                    containerColor = Color.Transparent,
                    contentColor = theme.accent,
                    divider = { HorizontalDivider(color = theme.divider) },
                    indicator = { tabs ->
                        TabRowDefaults.SecondaryIndicator(Modifier.tabIndicatorOffset(tabs[tocTab]), color = theme.accent)
                    },
                ) {
                    Tab(
                        selected = tocTab == 0,
                        onClick = { tocTab = 0 },
                        text = { Text("目录 (${chapters.size})") },
                    )
                    Tab(
                        selected = tocTab == 1,
                        onClick = { tocTab = 1 },
                        text = { Text("书签 (${bookmarks.size})") },
                    )
                }

                Spacer(Modifier.height(10.dp))

                if (tocTab == 0) {
                    val readCount = remember(chapters) { chapters.count { it.isRead } }
                    val voicedCount = remember(chapters) { chapters.count { it.hasAudio } }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            "已读 $readCount · 🎧 有声 $voicedCount",
                            fontSize = 12.sp,
                            color = theme.textSecondary,
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            FilterChip(
                                selected = onlyVoiced,
                                onClick = { onlyVoiced = !onlyVoiced },
                                label = { Text("仅看有声", fontSize = 11.sp) },
                            )
                            TextButton(onClick = { reverseOrder = !reverseOrder }, contentPadding = PaddingValues(horizontal = 6.dp)) {
                                Icon(Icons.Default.SwapVert, null, modifier = Modifier.size(16.dp), tint = theme.textPrimary)
                                Text(if (reverseOrder) "倒序" else "正序", fontSize = 12.sp, color = theme.textPrimary)
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = { searchQuery = it },
                            placeholder = { Text("搜索章节名…", fontSize = 13.sp) },
                            leadingIcon = { Icon(Icons.Default.Search, null, modifier = Modifier.size(18.dp)) },
                            singleLine = true,
                            modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = {
                            val idx = filteredChapters.indexOfFirst { it.chapterId == currentChapterId }
                            if (idx >= 0) scope.launch { tocListState.animateScrollToItem(idx) }
                        }) {
                            Text("定位", fontSize = 12.sp, color = theme.accent)
                        }
                    }

                    Spacer(Modifier.height(8.dp))

                    ChapterDirectory(filteredChapters, tocListState, theme, Modifier.weight(1f)) {
                        items(filteredChapters, key = { it.chapterId }) { ch ->
                            val isCurrent = ch.chapterId == currentChapterId
                            val textColor = when {
                                isCurrent -> theme.highlightText
                                ch.isRead -> theme.textSecondary
                                else -> theme.textPrimary
                            }
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(10.dp))
                                    .background(if (isCurrent) theme.baseHighlightBg else Color.Transparent)
                                    .clickable {
                                        showTocSheet = false
                                        switchToChapter(ch.chapterId, LandingTarget.Top())
                                    }
                                    .padding(horizontal = 12.dp, vertical = 12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Icon(
                                    if (ch.hasAudio) Icons.Default.Headphones else Icons.AutoMirrored.Filled.MenuBook,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                    tint = if (isCurrent) theme.highlightText
                                    else if (ch.hasAudio) Color(0xFF2FA86B) else theme.textSecondary.copy(alpha = 0.65f),
                                )
                                Spacer(Modifier.width(8.dp))
                                Text(
                                    ch.title,
                                    fontSize = 14.sp,
                                    color = textColor,
                                    fontWeight = if (isCurrent) FontWeight.SemiBold else FontWeight.Normal,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                    modifier = Modifier.weight(1f),
                                )
                                if (isCurrent) {
                                    TagPill("当前", theme.highlightText.copy(alpha = 0.2f), theme.highlightText)
                                } else if (ch.isRead) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Icon(Icons.Default.CheckCircle, null, modifier = Modifier.size(13.dp), tint = Color(0xFF2FA86B))
                                        Spacer(Modifier.width(2.dp))
                                        Text("已读", fontSize = 11.sp, color = Color(0xFF2FA86B))
                                    }
                                }
                            }
                            HorizontalDivider(color = theme.divider.copy(alpha = 0.5f))
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth().padding(vertical = 8.dp),
                        horizontalArrangement = Arrangement.SpaceEvenly,
                    ) {
                        TextButton(colors = ButtonDefaults.textButtonColors(contentColor = theme.accent), onClick = {
                            showTocSheet = false
                            onImportAudioPack()
                        }) {
                            Icon(Icons.Default.Headphones, null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(5.dp))
                            Text("选择音频包", fontSize = 12.sp)
                        }
                        TextButton(colors = ButtonDefaults.textButtonColors(contentColor = theme.accent), onClick = {
                            showTocSheet = false
                            onOpenLocalScanForBook()
                        }) {
                            Icon(Icons.Default.FolderOpen, null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(5.dp))
                            Text("扫描音频包", fontSize = 12.sp)
                        }
                    }
                } else {
                    if (bookmarks.isEmpty()) {
                        Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                            Text("暂无书签 · 长按任意句子或点击右上角即可收藏", fontSize = 13.sp, color = theme.textSecondary)
                        }
                    } else {
                        val fmt = remember { SimpleDateFormat("MM-dd HH:mm", Locale.getDefault()) }
                        LazyColumn(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            items(bookmarks, key = { it.id }) { bm ->
                                Surface(
                                    color = theme.background,
                                    shape = RoundedCornerShape(10.dp),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable {
                                            showTocSheet = false
                                            switchToChapter(bm.chapterId, LandingTarget.Segment(bm.segId))
                                        },
                                ) {
                                    Row(
                                        modifier = Modifier.padding(12.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Icon(Icons.Default.Bookmark, null, tint = theme.accent, modifier = Modifier.size(18.dp))
                                        Spacer(Modifier.width(10.dp))
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(TxtChapterSplitter.displayTitle(bm.chapterTitle, suffixes), fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = theme.accent)
                                            Spacer(Modifier.height(2.dp))
                                            Text(bm.excerpt, fontSize = 13.sp, color = theme.textPrimary, maxLines = 2, overflow = TextOverflow.Ellipsis)
                                            Text(fmt.format(Date(bm.createdAt)), fontSize = 11.sp, color = theme.textSecondary)
                                        }
                                        IconButton(onClick = {
                                            scope.launch(Dispatchers.IO) { db.bookmarkDao().delete(bm.id) }
                                        }) {
                                            Icon(Icons.Default.DeleteOutline, contentDescription = "删除书签", tint = theme.textSecondary)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ==================== Bottom Sheet: Long-press Sentence Actions ====================
    actionSegment?.let { seg ->
        val alreadyMarked = bookmarks.any { it.chapterId == currentChapterId && it.segId == seg.segId }
        ModalBottomSheet(
            onDismissRequest = { actionSegment = null },
            containerColor = theme.surface,
            contentColor = theme.textPrimary,
        ) {
            Column(modifier = Modifier.fillMaxWidth().padding(20.dp)) {
                Text(
                    seg.text.take(80),
                    fontSize = 13.sp,
                    color = theme.textSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis,
                )
                Spacer(Modifier.height(14.dp))
                if (seg.startMs >= 0L && currentChapter?.hasAudio == true) {
                    TextButton(
                        onClick = {
                            actionSegment = null
                            startListeningFromCurrentPosition(explicitSegment = seg)
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Icon(Icons.Default.Headphones, null)
                        Spacer(Modifier.width(8.dp))
                        Text("开启听书并从此句朗读", fontSize = 15.sp)
                    }
                }
                TextButton(
                    onClick = {
                        toggleBookmark(seg)
                        actionSegment = null
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Icon(if (alreadyMarked) Icons.Default.Bookmark else Icons.Default.BookmarkBorder, null)
                    Spacer(Modifier.width(8.dp))
                    Text(if (alreadyMarked) "移除此句书签" else "添加书签", fontSize = 15.sp)
                }
                Spacer(Modifier.height(10.dp))
            }
        }
    }

    // ==================== Bottom Sheet: Settings ====================
    if (showSettingsSheet) {
        var tab by remember { mutableIntStateOf(if (isListeningMode) 1 else 0) }
        ModalBottomSheet(
            onDismissRequest = { showSettingsSheet = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
            containerColor = theme.surface,
            contentColor = theme.textPrimary,
        ) {
            TabRow(selectedTabIndex = tab, containerColor = theme.surface, contentColor = theme.accent) {
                listOf("阅读设置", "听书设置").forEachIndexed { index, name ->
                    Tab(
                        selected = tab == index,
                        onClick = { tab = index },
                        text = { Text(name) },
                        selectedContentColor = theme.accent,
                        unselectedContentColor = theme.textSecondary,
                    )
                }
            }
            Column(
                modifier = Modifier.fillMaxWidth().verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp, vertical = 16.dp),
            ) {
                if (tab == 0) {
                    Text("翻页模式", fontSize = 13.sp, color = theme.textSecondary)
                    Spacer(Modifier.height(6.dp))
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        ReadingLayoutMode.entries.forEach { lm ->
                            FilterChip(
                                selected = settings.layoutMode == lm,
                                onClick = {
                                    saveCurrentReadingPosition()
                                    onSettingsChange(settings.copy(layoutMode = lm))
                                },
                                label = { Text(lm.label) },
                            )
                        }
                    }

                    Spacer(Modifier.height(10.dp))
                    Text("主题配色", fontSize = 13.sp, color = theme.textSecondary)
                    Spacer(Modifier.height(6.dp))
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ReaderThemeMode.entries.forEach { mode ->
                            FilterChip(
                                selected = settings.themeMode == mode,
                                onClick = { onSettingsChange(settings.copy(themeMode = mode)) },
                                label = { Text(mode.label, fontSize = 12.sp) },
                            )
                        }
                    }

                    Spacer(Modifier.height(10.dp))
                    SettingSwitch("暖光护眼滤镜", settings.eyeCareFilterEnabled) {
                        onSettingsChange(settings.copy(eyeCareFilterEnabled = it))
                    }
                    if (settings.eyeCareFilterEnabled) {
                        Text("护眼暖光强度：${(settings.eyeCareStrength * 100).toInt()}%", fontSize = 12.sp, color = theme.textSecondary)
                        Slider(
                            value = settings.eyeCareStrength,
                            onValueChange = { onSettingsChange(settings.copy(eyeCareStrength = it)) },
                            valueRange = 0.06f..0.32f,
                        )
                    }

                    // Re-measure the chapter when the slider is released.
                    var draftSize by remember(settings.fontSizeSp) { mutableFloatStateOf(settings.fontSizeSp) }
                    Text("字号：${draftSize.roundToInt()} sp", fontSize = 12.sp, color = theme.textSecondary)
                    Slider(
                        value = draftSize,
                        onValueChange = { draftSize = it },
                        onValueChangeFinished = {
                            onSettingsChange(settings.copy(fontSizeSp = draftSize, lineHeightSp = draftSize * 1.65f))
                        },
                        valueRange = 15f..26f, steps = 10,
                    )
                    SettingSwitch("显示说话人角色角标", settings.showSpeakerBadge) {
                        onSettingsChange(settings.copy(showSpeakerBadge = it))
                    }
                } else {
                    SettingSwitch("自动跟随朗读位置", settings.autoFollow) {
                        onSettingsChange(settings.copy(autoFollow = it))
                    }
                    Spacer(Modifier.height(12.dp))
                    Text("朗读高亮强度：${(settings.overlayAlpha * 100).toInt()}%", fontSize = 12.sp, color = theme.textSecondary)
                    Slider(
                        value = settings.overlayAlpha,
                        onValueChange = { onSettingsChange(settings.copy(overlayAlpha = it)) },
                        valueRange = 0.65f..1.0f,
                    )

                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            "悬浮按钮透明度：${(settings.listeningTransparency * 100).roundToInt()}%",
                            fontSize = 13.sp, modifier = Modifier.weight(1f),
                        )
                        TextButton(onClick = { onSettingsChange(settings.copy(listeningPosition = ListeningPosition())) }) {
                            Text("重置位置", fontSize = 12.sp)
                        }
                    }
                    Slider(
                        value = settings.listeningTransparency,
                        onValueChange = { onSettingsChange(settings.copy(listeningTransparency = it)) },
                        valueRange = 0f..0.8f,
                        steps = 15,
                    )
                    Text("拖动按钮可移动位置，按下时会恢复清晰。", fontSize = 12.sp, color = theme.textSecondary)
                }
            }
        }
    }

    // ==================== Bottom Sheet: Sleep Timer ====================
    if (showSleepSheet) {
        ModalBottomSheet(
            onDismissRequest = { showSleepSheet = false },
            containerColor = theme.surface,
            contentColor = theme.textPrimary,
        ) {
            Column(modifier = Modifier.fillMaxWidth().padding(20.dp)) {
                Text("定时关闭", fontWeight = FontWeight.Bold, fontSize = 17.sp)
                Spacer(Modifier.height(10.dp))
                listOf(0 to "不开启", 15 to "15 分钟后", 30 to "30 分钟后", 60 to "60 分钟后").forEach { (m, label) ->
                    TextButton(
                        onClick = { player.setSleepMinutes(m); showSleepSheet = false },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text(label) }
                }
                TextButton(
                    onClick = { player.setSleepEndOfChapter(true); showSleepSheet = false },
                    modifier = Modifier.fillMaxWidth(),
                ) { Text("播完当前章节后暂停") }
                Spacer(Modifier.height(10.dp))
            }
        }
    }
}

@Composable
private fun AudioControlPanel(
    player: PlaybackController,
    theme: ReaderThemeMode,
    onMenu: () -> Unit,
    onOpenSleepSheet: () -> Unit,
    onExitListening: () -> Unit,
) {
    val playerState by player.state.collectAsState()
    val dur = playerState.durationMs.coerceAtLeast(1L)
    val pos = playerState.positionMs.coerceIn(0L, dur)
    var seekPreview by remember(playerState.currentChapterId) { mutableStateOf<Float?>(null) }
    val fraction = seekPreview ?: (pos.toFloat() / dur.toFloat())

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        PanelHeader(if (playerState.isPlaying) "正在听书" else "已暂停", theme, onMenu) {
            TextButton(onClick = onExitListening) { Text("退出听书", fontSize = 13.sp, color = theme.accent) }
        }
        Row(Modifier.padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(formatMs((fraction * dur).toLong()), fontSize = 11.sp, color = theme.textSecondary)
            Slider(
                value = fraction,
                onValueChange = { seekPreview = it },
                onValueChangeFinished = {
                    seekPreview?.let { player.seekTo((it * dur).toLong()) }
                    seekPreview = null
                },
                modifier = Modifier.weight(1f).padding(horizontal = 8.dp),
                colors = SliderDefaults.colors(
                    thumbColor = theme.baseHighlightBg,
                    activeTrackColor = theme.baseHighlightBg,
                ),
            )
            Text(formatMs(dur), fontSize = 11.sp, color = theme.textSecondary)
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            TextButton(onClick = {
                val speeds = listOf(0.8f, 1.0f, 1.25f, 1.5f, 1.75f, 2.0f)
                val nextIdx = (speeds.indexOfFirst { kotlin.math.abs(it - playerState.speed) < 0.05f } + 1) % speeds.size
                player.setSpeed(speeds[nextIdx])
            }) {
                Text("${playerState.speed}x", color = theme.textPrimary, fontWeight = FontWeight.SemiBold)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { player.prevSegment() }) {
                    Icon(Icons.Default.SkipPrevious, contentDescription = "上一句", tint = theme.textPrimary)
                }
                Box(
                    modifier = Modifier
                        .size(46.dp)
                        .clip(CircleShape)
                        .background(theme.baseHighlightBg)
                        .clickable { player.togglePlayPause() },
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        if (playerState.isPlaying) Icons.Default.Pause else Icons.Default.PlayArrow,
                        contentDescription = "播放/暂停",
                        tint = theme.highlightText,
                        modifier = Modifier.size(28.dp),
                    )
                }
                IconButton(onClick = { player.nextSegment() }) {
                    Icon(Icons.Default.SkipNext, contentDescription = "下一句", tint = theme.textPrimary)
                }
            }
            IconButton(onClick = onOpenSleepSheet) {
                Icon(
                    Icons.Default.Timer,
                    contentDescription = "定时关闭",
                    tint = if (playerState.sleepRemainingSec > 0 || playerState.sleepEndOfChapter)
                        theme.accent else theme.textPrimary,
                )
            }
        }
    }
}

@Composable
internal fun SegmentBlock(
    seg: TimelineSegment,
    isActive: Boolean,
    isPendingConfirm: Boolean,
    isBookmarked: Boolean,
    settings: ReaderSettings,
    onTapWithFraction: (Float) -> Unit,
    onLongPress: () -> Unit,
) {
    val theme = settings.themeMode
    val isMonologue = seg.type == "monologue"
    val bgColor = when {
        isActive -> theme.activeOverlayColor(settings.overlayAlpha)
        isPendingConfirm -> theme.accent.copy(alpha = 0.14f)
        else -> Color.Transparent
    }
    val fgColor = when {
        isActive -> theme.highlightText
        isMonologue -> theme.monologueText
        else -> theme.textPrimary
    }
    val curOnTap by rememberUpdatedState(onTapWithFraction)
    val curOnLongPress by rememberUpdatedState(onLongPress)

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(bgColor)
            .then(
                when {
                    isPendingConfirm && !isActive -> Modifier.border(1.5.dp, theme.accent, RoundedCornerShape(10.dp))
                    isBookmarked && !isActive -> Modifier.border(1.dp, theme.accent.copy(alpha = 0.5f), RoundedCornerShape(10.dp))
                    else -> Modifier
                }
            )
            .pointerInput(seg.segId) {
                detectTapGestures(
                    onTap = { offset ->
                        val frac = (offset.x / size.width.coerceAtLeast(1)).coerceIn(0f, 1f)
                        curOnTap(frac)
                    },
                    onLongPress = { curOnLongPress() },
                )
            }
            .semantics { if (isActive) stateDescription = "正在朗读" }
    ) {
        // Speaker metadata is the only optional line. Highlight and bookmark
        // changes must never remeasure the paragraph or move the lines below it.
        Column(Modifier.padding(horizontal = 10.dp, vertical = 5.dp)) {
            seg.speakerLabel(settings.showSpeakerBadge)?.let { label ->
                Text(
                    text = label,
                    style = speakerStyle,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    color = if (isActive) theme.highlightText.copy(alpha = 0.72f) else theme.textSecondary,
                    modifier = Modifier.padding(bottom = 2.dp),
                )
            }
            Text(
                text = seg.text,
                style = segmentStyle(settings.fontSizeSp, settings.lineHeightSp, isMonologue),
                color = fgColor,
            )
        }
        if (isBookmarked) {
            Icon(
                Icons.Default.Bookmark,
                contentDescription = "已加书签",
                modifier = Modifier.align(Alignment.TopEnd).size(10.dp),
                tint = if (isActive) theme.highlightText else theme.accent,
            )
        }
    }
}

@Composable
private fun SettingSwitch(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, fontSize = 14.sp)
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

@Composable
private fun TagPill(text: String, bg: Color, fg: Color) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .background(bg)
            .padding(horizontal = 7.dp, vertical = 2.dp)
    ) {
        Text(text, fontSize = 10.sp, color = fg, fontWeight = FontWeight.SemiBold)
    }
}

private fun formatMs(ms: Long): String {
    val sec = (ms / 1000L).coerceAtLeast(0L)
    return "%02d:%02d".format(sec / 60L, sec % 60L)
}
