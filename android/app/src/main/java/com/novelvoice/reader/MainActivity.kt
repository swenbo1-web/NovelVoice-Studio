package com.novelvoice.reader

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.player.PlaybackController
import com.novelvoice.reader.ui.BookshelfScreen
import com.novelvoice.reader.ui.LanSyncScreen
import com.novelvoice.reader.ui.ListeningPosition
import com.novelvoice.reader.ui.LocalScanScreen
import com.novelvoice.reader.ui.NovelVoiceTheme
import com.novelvoice.reader.ui.ReaderScreen
import com.novelvoice.reader.ui.ReaderSettings
import com.novelvoice.reader.ui.ReaderThemeMode
import com.novelvoice.reader.ui.ReadingLayoutMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var db: AppDatabase
    private lateinit var importer: AbkImporter
    private lateinit var player: PlaybackController
    private val prefs by lazy { getSharedPreferences("novelvoice_prefs", MODE_PRIVATE) }

    private var pendingTargetBookId: String? = null
    private var isBusy by mutableStateOf(false)
    private var statusMessage by mutableStateOf<String?>(null)
    private var readerSettings by mutableStateOf(ReaderSettings())

    private val filePicker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            handlePickedUri(uri, pendingTargetBookId)
            pendingTargetBookId = null
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        db = AppDatabase.get(this)
        importer = AbkImporter(this, db)
        player = PlaybackController(this, db)
        readerSettings = loadSettings()

        if (intent?.action == Intent.ACTION_VIEW && intent.data != null) {
            handlePickedUri(intent.data!!, null)
        }

        setContent {
            NovelVoiceTheme(darkTheme = readerSettings.themeMode.isDark) {
                val navController = rememberNavController()

                NavHost(navController = navController, startDestination = "bookshelf") {
                    composable("bookshelf") {
                        BookshelfScreen(
                            db = db,
                            isBusy = isBusy,
                            statusMessage = statusMessage,
                            onOpenBook = { book ->
                                navController.navigate("reader/${book.bookId}")
                            },
                            onImportNewFile = {
                                pendingTargetBookId = null
                                filePicker.launch(arrayOf("*/*"))
                            },
                            onImportAudioPackForBook = { book ->
                                pendingTargetBookId = book.bookId
                                filePicker.launch(arrayOf("*/*"))
                            },
                            onOpenLocalScan = {
                                navController.navigate("local_scan")
                            },
                            onOpenLocalScanForBook = { book ->
                                navController.navigate("local_scan/${book.bookId}")
                            },
                            onUpdateBookCategory = { book, category ->
                                updateBookCategory(book.bookId, category)
                            },
                            onOpenLanSync = {
                                navController.navigate("sync")
                            },
                            onDeleteBook = { book ->
                                deleteBook(book)
                            },
                            onDismissStatus = { statusMessage = null },
                        )
                    }

                    composable("reader/{bookId}") { backStackEntry ->
                        val bookId = backStackEntry.arguments?.getString("bookId") ?: return@composable
                        ReaderScreen(
                            bookId = bookId,
                            db = db,
                            importer = importer,
                            player = player,
                            settings = readerSettings,
                            onSettingsChange = { updated ->
                                readerSettings = updated
                                saveSettings(updated)
                            },
                            onPersistProgress = { chapterId, posMs, segId ->
                                persistBookProgress(bookId, chapterId, posMs, segId)
                            },
                            onBack = { navController.popBackStack() },
                            onImportAudioPack = {
                                pendingTargetBookId = bookId
                                filePicker.launch(arrayOf("*/*"))
                            },
                            onOpenLocalScanForBook = {
                                navController.navigate("local_scan/$bookId")
                            },
                        )
                    }

                    composable("local_scan") {
                        LocalScanScreen(
                            targetBookId = null,
                            initialTreeUri = prefs.getString("last_scan_tree_uri", null),
                            preferPhone = prefs.getBoolean("last_phone_scan", true),
                            onSaveMode = { prefs.edit().putBoolean("last_phone_scan", it).apply() },
                            db = db,
                            importer = importer,
                            onSaveTreeUri = { prefs.edit().putString("last_scan_tree_uri", it).apply() },
                            onBack = { navController.popBackStack() },
                        )
                    }

                    composable("local_scan/{targetBookId}") { backStackEntry ->
                        val tId = backStackEntry.arguments?.getString("targetBookId")
                        LocalScanScreen(
                            targetBookId = tId,
                            initialTreeUri = prefs.getString("last_scan_tree_uri", null),
                            preferPhone = prefs.getBoolean("last_phone_scan", true),
                            onSaveMode = { prefs.edit().putBoolean("last_phone_scan", it).apply() },
                            db = db,
                            importer = importer,
                            onSaveTreeUri = { prefs.edit().putString("last_scan_tree_uri", it).apply() },
                            onBack = { navController.popBackStack() },
                        )
                    }

                    composable("sync") {
                        LanSyncScreen(
                            initialUrl = prefs.getString("lan_url", "http://192.168.1.100:7860") ?: "",
                            db = db,
                            importer = importer,
                            onSaveUrl = { prefs.edit().putString("lan_url", it).apply() },
                            onBack = { navController.popBackStack() },
                        )
                    }
                }
            }
        }
    }

    private fun handlePickedUri(uri: Uri, targetBookId: String?) {
        val fileName = queryFileName(uri) ?: "novel.abk"
        isBusy = true
        statusMessage = "正在导入 $fileName …"
        lifecycleScope.launch {
            runCatching {
                val stream = contentResolver.openInputStream(uri) ?: error("无法读取文件")
                stream.use { input ->
                    if (fileName.endsWith(".txt", ignoreCase = true) && targetBookId == null) {
                        importer.importPlainTxt(input, fileName)
                    } else {
                        importer.importAbk(input, targetBookId = targetBookId)
                    }
                }
            }.onSuccess { res ->
                statusMessage = if (res.isMerge) {
                    "✅ 已成功向《${res.title}》合并 ${res.importedChapters} 章（含配音 ${res.voicedChapters} 章，原已读进度已保留）"
                } else {
                    "✅ 已导入《${res.title}》，共 ${res.importedChapters} 章（含配音 ${res.voicedChapters} 章）"
                }
            }.onFailure { err ->
                statusMessage = "导入失败：${err.message}"
            }
            isBusy = false
        }
    }

    private fun persistBookProgress(bookId: String, chapterId: Int, posMs: Long, segId: Long) {
        lifecycleScope.launch(Dispatchers.IO) {
            db.bookDao().updateProgress(bookId, chapterId, posMs, segId)
        }
    }

    private fun updateBookCategory(bookId: String, category: String) {
        lifecycleScope.launch(Dispatchers.IO) {
            db.bookDao().updateCategory(bookId, category)
        }
    }

    private fun deleteBook(book: BookEntity) {
        lifecycleScope.launch(Dispatchers.IO) {
            db.bookDao().deleteBook(book.bookId)
            File(filesDir, "books/${book.bookId}").deleteRecursively()
        }
    }

    private fun queryFileName(uri: Uri): String? {
        if (uri.scheme == "file") return uri.lastPathSegment
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) return c.getString(0)
        }
        return uri.lastPathSegment
    }

    private fun loadSettings(): ReaderSettings {
        val modeName = prefs.getString("theme_mode", ReaderThemeMode.PAPER.name) ?: ReaderThemeMode.PAPER.name
        val mode = runCatching { ReaderThemeMode.valueOf(modeName) }.getOrDefault(ReaderThemeMode.PAPER)
        val layout = ReadingLayoutMode.fromStored(prefs.getString("layout_mode", null))
        return ReaderSettings(
            themeMode = mode,
            layoutMode = layout,
            eyeCareFilterEnabled = prefs.getBoolean("eye_care_enabled", false),
            eyeCareStrength = prefs.getFloat("eye_care_strength", 0.16f),
            fontSizeSp = prefs.getFloat("font_size", 19f),
            lineHeightSp = prefs.getFloat("line_height", 32f),
            overlayAlpha = prefs.getFloat("overlay_alpha", 0.92f),
            listeningTransparency = prefs.getFloat("listening_transparency", 0.55f).coerceIn(0f, 0.8f),
            listeningPosition = ListeningPosition(
                prefs.getFloat("listening_x", 1f).coerceIn(0f, 1f),
                prefs.getFloat("listening_y", 1f).coerceIn(0f, 1f),
            ),
            showSpeakerBadge = prefs.getBoolean("speaker_badge", true),
            autoFollow = prefs.getBoolean("auto_follow", true),
        )
    }

    private fun saveSettings(s: ReaderSettings) {
        prefs.edit()
            .putString("theme_mode", s.themeMode.name)
            .putString("layout_mode", s.layoutMode.name)
            .putBoolean("eye_care_enabled", s.eyeCareFilterEnabled)
            .putFloat("eye_care_strength", s.eyeCareStrength)
            .putFloat("font_size", s.fontSizeSp)
            .putFloat("line_height", s.lineHeightSp)
            .putFloat("overlay_alpha", s.overlayAlpha)
            .putFloat("listening_transparency", s.listeningTransparency)
            .putFloat("listening_x", s.listeningPosition.x)
            .putFloat("listening_y", s.listeningPosition.y)
            .putBoolean("speaker_badge", s.showSpeakerBadge)
            .putBoolean("auto_follow", s.autoFollow)
            .apply()
    }

    override fun onStart() {
        super.onStart()
        // Opening the bookshelf or a text chapter should not start ExoPlayer.
        // loadChapterAudio connects on demand. Only reconnect an existing session.
        if (player.state.value.currentBookId == null) return
        lifecycleScope.launch {
            runCatching { player.connect() }
        }
    }

    override fun onDestroy() {
        player.release()
        super.onDestroy()
    }
}
