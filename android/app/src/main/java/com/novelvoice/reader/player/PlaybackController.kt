package com.novelvoice.reader.player

import android.content.ComponentName
import android.content.Context
import android.net.Uri
import androidx.media3.common.MediaItem
import androidx.media3.common.MediaMetadata
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.session.MediaController
import androidx.media3.session.SessionToken
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.TimelineLookup
import com.novelvoice.reader.data.TimelineSegment
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.guava.await
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

data class PlayerUiState(
    val isPlaying: Boolean = false,
    val positionMs: Long = 0L,
    val durationMs: Long = 0L,
    val speed: Float = 1.0f,
    val activeSegId: Long = -1L,
    val activeSegIndex: Int = -1,
    val sleepRemainingSec: Int = 0,
    val sleepEndOfChapter: Boolean = false,
    val currentBookId: String? = null,
    val currentChapterId: Int = -1,
    val lastError: String? = null,
)

class PlaybackController(
    private val context: Context,
    private val db: AppDatabase,
) {
    private data class PendingLoad(
        val bookId: String,
        val chapterId: Int,
        val chapterTitle: String,
        val bookTitle: String,
        val audioPath: String,
        val segments: List<TimelineSegment>,
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val connectMutex = Mutex()
    private var mediaController: MediaController? = null
    private var pollJob: Job? = null
    private var sleepJob: Job? = null
    private var loadJob: Job? = null
    private var orderedSegments: List<TimelineSegment> = emptyList()
    private var lastLoad: PendingLoad? = null
    private var onChapterEndedCallback: (() -> Unit)? = null
    private var lastSavedMs = 0L

    private val _state = MutableStateFlow(PlayerUiState())
    val state: StateFlow<PlayerUiState> = _state.asStateFlow()

    suspend fun connect() {
        ensureConnected()
    }

    private suspend fun ensureConnected(): MediaController? = connectMutex.withLock {
        val existing = mediaController
        if (existing != null && existing.isConnected) {
            return@withLock existing
        }
        if (existing != null) {
            runCatching { existing.release() }
            mediaController = null
        }

        val token = SessionToken(context, ComponentName(context, AudiobookService::class.java))
        var built: MediaController? = null
        for (attempt in 0..1) {
            built = runCatching {
                MediaController.Builder(context, token)
                    .setListener(object : MediaController.Listener {
                        override fun onDisconnected(controller: MediaController) {
                            if (mediaController === controller) {
                                pollJob?.cancel()
                                mediaController = null
                                _state.value = _state.value.copy(isPlaying = false)
                            }
                        }
                    })
                    .buildAsync()
                    .await()
            }.getOrNull()
            if (built != null) break
            if (attempt == 0) delay(180L)
        }

        val mc = built ?: return@withLock null
        mc.addListener(object : Player.Listener {
            override fun onIsPlayingChanged(isPlaying: Boolean) {
                _state.value = _state.value.copy(isPlaying = isPlaying)
            }

            override fun onPlaybackStateChanged(playbackState: Int) {
                if (playbackState == Player.STATE_READY) {
                    val dur = mc.duration
                    if (dur > 0L && dur != _state.value.durationMs) {
                        _state.value = _state.value.copy(durationMs = dur)
                    }
                } else if (playbackState == Player.STATE_ENDED) {
                    if (_state.value.sleepEndOfChapter) {
                        _state.value = _state.value.copy(sleepEndOfChapter = false, isPlaying = false)
                    } else {
                        onChapterEndedCallback?.invoke()
                    }
                }
            }

            override fun onPlayerError(error: PlaybackException) {
                _state.value = _state.value.copy(
                    isPlaying = false,
                    lastError = error.localizedMessage?.takeIf { it.isNotBlank() } ?: "音频播放出错",
                )
            }
        })
        mediaController = mc
        if (_state.value.currentBookId != null) startPolling()
        return@withLock mc
    }

    fun setOnChapterEnded(cb: (() -> Unit)?) {
        onChapterEndedCallback = cb
    }

    fun clearError() {
        if (_state.value.lastError != null) {
            _state.value = _state.value.copy(lastError = null)
        }
    }

    fun loadChapterAudio(
        bookId: String,
        chapterId: Int,
        chapterTitle: String,
        bookTitle: String,
        audioPath: String,
        segments: List<TimelineSegment>,
        startPosMs: Long = 0L,
        autoPlay: Boolean = false,
        forceSeek: Boolean = false,
    ) {
        val pending = PendingLoad(
            bookId = bookId,
            chapterId = chapterId,
            chapterTitle = chapterTitle,
            bookTitle = bookTitle,
            audioPath = audioPath,
            segments = segments,
        )
        lastLoad = pending
        orderedSegments = segments.filter { it.startMs >= 0L }.sortedBy { it.startMs }

        loadJob?.cancel()
        loadJob = scope.launch {
            val file = File(audioPath)
            if (!file.isFile || file.length() <= 0L) {
                _state.value = _state.value.copy(
                    isPlaying = false,
                    lastError = "音频文件不存在或已损坏",
                )
                return@launch
            }

            val mc = ensureConnected()
            if (mc == null) {
                _state.value = _state.value.copy(
                    isPlaying = false,
                    lastError = "音频服务连接失败，请重试",
                )
                return@launch
            }

            val item = MediaItem.Builder()
                .setUri(Uri.fromFile(file))
                .setMediaMetadata(
                    MediaMetadata.Builder()
                        .setTitle(chapterTitle)
                        .setArtist(bookTitle)
                        .build()
                )
                .build()

            val safeStartPos = startPosMs.coerceAtLeast(0L)
            val sameLoaded = _state.value.currentBookId == bookId && _state.value.currentChapterId == chapterId
            if (!sameLoaded) lastSavedMs = safeStartPos
            val currentUri = mc.currentMediaItem?.localConfiguration?.uri
            val needsReload = !sameLoaded ||
                mc.mediaItemCount == 0 ||
                mc.playbackState == Player.STATE_IDLE ||
                mc.playbackState == Player.STATE_ENDED ||
                mc.playerError != null ||
                currentUri != item.localConfiguration?.uri

            if (needsReload) {
                mc.setMediaItem(item, safeStartPos)
                mc.prepare()
                mc.setPlaybackSpeed(_state.value.speed)
            } else if (forceSeek) {
                mc.seekTo(safeStartPos)
            }

            val effectivePos = if (needsReload || forceSeek) safeStartPos else mc.currentPosition.coerceAtLeast(0L)
            val idx = TimelineLookup.findActiveSegmentIndex(orderedSegments, effectivePos)
            val fallbackDur = orderedSegments.lastOrNull()?.endMs ?: 0L
            val mcDur = mc.duration.takeIf { it > 0L } ?: fallbackDur
            _state.value = _state.value.copy(
                currentBookId = bookId,
                currentChapterId = chapterId,
                positionMs = effectivePos,
                durationMs = mcDur,
                activeSegIndex = idx,
                activeSegId = orderedSegments.getOrNull(idx)?.segId ?: -1L,
                lastError = null,
            )
            if (autoPlay) {
                mc.playWhenReady = true
                mc.play()
            }
            startPolling()
        }
    }

    private fun needsPlayerReload(mc: MediaController): Boolean =
        mc.mediaItemCount == 0 ||
            mc.playbackState == Player.STATE_IDLE ||
            mc.playerError != null

    fun togglePlayPause() {
        scope.launch {
            val mc = ensureConnected() ?: run {
                _state.value = _state.value.copy(lastError = "音频服务连接失败，请重试")
                return@launch
            }
            if (needsPlayerReload(mc)) {
                val pending = lastLoad
                if (pending != null) {
                    loadChapterAudio(
                        bookId = pending.bookId,
                        chapterId = pending.chapterId,
                        chapterTitle = pending.chapterTitle,
                        bookTitle = pending.bookTitle,
                        audioPath = pending.audioPath,
                        segments = pending.segments,
                        startPosMs = _state.value.positionMs.coerceAtLeast(0L),
                        autoPlay = true,
                        forceSeek = true,
                    )
                }
                return@launch
            }
            if (mc.isPlaying) {
                mc.pause()
            } else {
                if (mc.playbackState == Player.STATE_ENDED) {
                    mc.seekTo(0L)
                }
                mc.playWhenReady = true
                mc.play()
            }
        }
    }

    fun pause() {
        mediaController?.takeIf { it.isConnected }?.pause()
    }

    fun stopListening() {
        pollJob?.cancel()
        pollJob = null
        loadJob?.cancel()
        loadJob = null
        sleepJob?.cancel()
        sleepJob = null
        mediaController?.run {
            if (isConnected) {
                playWhenReady = false
                pause()
                stop()
                clearMediaItems()
            }
        }
        orderedSegments = emptyList()
        lastLoad = null
        _state.value = _state.value.copy(
            isPlaying = false,
            positionMs = 0L,
            durationMs = 0L,
            activeSegId = -1L,
            activeSegIndex = -1,
            currentBookId = null,
            currentChapterId = -1,
            sleepRemainingSec = 0,
            sleepEndOfChapter = false,
            lastError = null,
        )
    }

    fun seekTo(ms: Long) {
        val clamped = ms.coerceAtLeast(0L)
        scope.launch {
            val mc = ensureConnected() ?: return@launch
            if (needsPlayerReload(mc)) {
                val pending = lastLoad ?: return@launch
                loadChapterAudio(
                    bookId = pending.bookId,
                    chapterId = pending.chapterId,
                    chapterTitle = pending.chapterTitle,
                    bookTitle = pending.bookTitle,
                    audioPath = pending.audioPath,
                    segments = pending.segments,
                    startPosMs = clamped,
                    autoPlay = true,
                    forceSeek = true,
                )
                return@launch
            }
            mc.seekTo(clamped)
            updatePositionSnapshot(clamped)
        }
    }

    fun seekToSegment(seg: TimelineSegment, autoPlay: Boolean = true) {
        if (seg.startMs < 0L) return
        scope.launch {
            val mc = ensureConnected() ?: return@launch
            if (needsPlayerReload(mc)) {
                val pending = lastLoad ?: return@launch
                loadChapterAudio(
                    bookId = pending.bookId,
                    chapterId = pending.chapterId,
                    chapterTitle = pending.chapterTitle,
                    bookTitle = pending.bookTitle,
                    audioPath = pending.audioPath,
                    segments = pending.segments,
                    startPosMs = seg.startMs,
                    autoPlay = autoPlay,
                    forceSeek = true,
                )
                return@launch
            }
            mc.seekTo(seg.startMs)
            updatePositionSnapshot(seg.startMs)
            if (autoPlay && !mc.isPlaying) {
                mc.playWhenReady = true
                mc.play()
            }
        }
    }

    fun prevSegment() {
        if (orderedSegments.isEmpty()) return
        val idx = (_state.value.activeSegIndex - 1).coerceAtLeast(0)
        seekToSegment(orderedSegments[idx], autoPlay = _state.value.isPlaying)
    }

    fun nextSegment() {
        if (orderedSegments.isEmpty()) return
        val idx = (_state.value.activeSegIndex + 1).coerceAtMost(orderedSegments.lastIndex)
        seekToSegment(orderedSegments[idx], autoPlay = _state.value.isPlaying)
    }

    fun setSpeed(speed: Float) {
        val s = speed.coerceIn(0.8f, 2.0f)
        mediaController?.takeIf { it.isConnected }?.setPlaybackSpeed(s)
        _state.value = _state.value.copy(speed = s)
    }

    fun setSleepMinutes(minutes: Int) {
        sleepJob?.cancel()
        if (minutes <= 0) {
            _state.value = _state.value.copy(sleepRemainingSec = 0, sleepEndOfChapter = false)
            return
        }
        _state.value = _state.value.copy(sleepRemainingSec = minutes * 60, sleepEndOfChapter = false)
        sleepJob = scope.launch {
            while (_state.value.sleepRemainingSec > 0) {
                delay(1000L)
                val left = _state.value.sleepRemainingSec - 1
                _state.value = _state.value.copy(sleepRemainingSec = left)
                if (left <= 0) {
                    mediaController?.takeIf { it.isConnected }?.pause()
                }
            }
        }
    }

    fun setSleepEndOfChapter(enabled: Boolean) {
        sleepJob?.cancel()
        _state.value = _state.value.copy(sleepRemainingSec = 0, sleepEndOfChapter = enabled)
    }

    private fun updatePositionSnapshot(posMs: Long) {
        val idx = TimelineLookup.findActiveSegmentIndex(orderedSegments, posMs)
        val segId = orderedSegments.getOrNull(idx)?.segId ?: -1L
        val mcDur = mediaController?.takeIf { it.isConnected }?.duration ?: 0L
        val current = _state.value
        val nextDur = if (mcDur > 0L) mcDur else current.durationMs
        if (posMs != current.positionMs || segId != current.activeSegId || idx != current.activeSegIndex || nextDur != current.durationMs) {
            _state.value = current.copy(
                positionMs = posMs,
                durationMs = nextDur,
                activeSegIndex = idx,
                activeSegId = segId,
            )
        }
    }

    private fun startPolling() {
        if (pollJob?.isActive == true) return
        pollJob = scope.launch {
            while (true) {
                val mc = mediaController
                val connected = mc != null && mc.isConnected
                val isPlayingNow = connected && mc!!.isPlaying
                if (connected &&
                    _state.value.currentBookId != null &&
                    mc!!.mediaItemCount > 0 &&
                    mc.playbackState != Player.STATE_IDLE
                ) {
                    val pos = mc.currentPosition.coerceAtLeast(0L)
                    // Avoid flashing slider back to 0 while seeking/preparing
                    val ignoreTransientZero = pos == 0L &&
                        mc.playbackState == Player.STATE_BUFFERING &&
                        _state.value.positionMs > 0L
                    if (!ignoreTransientZero) {
                        updatePositionSnapshot(pos)
                    }
                    // Persist progress every ~3 seconds while playing
                    if (isPlayingNow && kotlin.math.abs(pos - lastSavedMs) >= 3000L) {
                        lastSavedMs = pos
                        val bId = _state.value.currentBookId!!
                        val cId = _state.value.currentChapterId
                        val sId = _state.value.activeSegId
                        launch(Dispatchers.IO) {
                            db.bookDao().updateProgress(bId, cId, pos, sId)
                        }
                    }
                }
                delay(if (isPlayingNow) 80L else 300L)
            }
        }
    }

    fun release() {
        loadJob?.cancel()
        loadJob = null
        pollJob?.cancel()
        pollJob = null
        sleepJob?.cancel()
        sleepJob = null
        runCatching { mediaController?.release() }
        mediaController = null
    }
}
