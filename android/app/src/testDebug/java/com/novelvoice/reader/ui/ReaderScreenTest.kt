package com.novelvoice.reader.ui

import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.test.click
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.performSemanticsAction
import androidx.compose.ui.semantics.SemanticsActions
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.swipeRight
import androidx.room.Room
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.data.BookmarkEntity
import com.novelvoice.reader.data.ChapterEntity
import com.novelvoice.reader.data.ChapterTimeline
import com.novelvoice.reader.data.TimelineParagraph
import com.novelvoice.reader.data.TimelineSegment
import com.novelvoice.reader.player.PlaybackController
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadows.ShadowDialog
import java.io.File

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [35], qualifiers = "w360dp-h720dp-mdpi")
class ReaderScreenTest {
    @get:Rule val compose = createComposeRule()

    private lateinit var readerView: View

    private fun savePreview(name: String, view: View = readerView) {
        val bitmap = compose.runOnIdle {
            Bitmap.createBitmap(view.width, view.height, Bitmap.Config.ARGB_8888)
                .also { view.draw(Canvas(it)) }
        }
        val directory = File("build/reports/reader-ui").apply { mkdirs() }
        File(directory, "$name.png").outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    }

    @Test fun repairFromShelfOnlyCreatesACopyAfterConfirmation() {
        val context = RuntimeEnvironment.getApplication()
        val db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java).build()
        val book = BookEntity("spring", "旧书", totalChapters = 1, lastSegId = 42, lastPositionMs = 3000)
        val paragraphs = (1..15).flatMap { listOf("【%04d】春天 - 旧书 - 小树".format(it), "段落 $it。") }
            .mapIndexed { i, text -> TimelineParagraph(i, listOf(TimelineSegment(i + 40L, text = text))) }
        val timeline = Json.encodeToString(ChapterTimeline(1, "序章", paragraphs = paragraphs))
        val file = File(context.cacheDir, "old.json").apply { writeText(timeline) }
        val original = ChapterEntity(book.bookId, 1, "序章", hasAudio = true, isRead = true, jsonPath = file.path)
        runBlocking(Dispatchers.IO) {
            db.bookDao().upsertBook(book)
            db.chapterDao().upsertChapters(listOf(original))
            db.bookmarkDao().insert(BookmarkEntity(bookId = book.bookId, chapterId = 1, chapterTitle = "序章", segId = 42, excerpt = "书签"))
        }
        var opened: BookEntity? = null
        var open by mutableStateOf(true)
        compose.setContent {
            if (open) NovelVoiceTheme {
                BookshelfScreen(
                    db = db, isBusy = false, statusMessage = null, onOpenBook = { opened = it },
                    onImportNewFile = {}, onImportAudioPackForBook = {}, onOpenLocalScan = {},
                    onOpenLocalScanForBook = {}, onUpdateBookCategory = { _, _ -> },
                    onOpenLanSync = {}, onDeleteBook = {}, onDismissStatus = {},
                )
            }
        }
        fun waitFor(label: String) {
            compose.waitUntil(10_000) { compose.onAllNodesWithText(label).fetchSemanticsNodes().isNotEmpty() }
        }
        fun start() {
            compose.onNodeWithContentDescription("更多操作").performClick()
            compose.onNodeWithText("重新分章").performClick()
            waitFor("另存并打开")
            compose.onNodeWithText("原目录 1 章  →  新目录 15 章").assertExists()
        }
        try {
            waitFor("旧书")
            start()
            compose.onNodeWithText("取消").performClick()
            assertEquals(1, runBlocking(Dispatchers.IO) { db.bookDao().getAllBooks().size })
            start()
            compose.onNodeWithText("另存并打开").performClick()
            compose.waitUntil(10_000) { opened != null }
            runBlocking(Dispatchers.IO) {
                assertEquals(2, db.bookDao().getAllBooks().size)
                assertEquals(book, db.bookDao().getBook(book.bookId))
                assertEquals(original, db.chapterDao().getChapter(book.bookId, 1))
                assertEquals("书签", db.bookmarkDao().findBySegment(book.bookId, 1, 42)?.excerpt)
                assertEquals(timeline, file.readText())
                val copy = db.chapterDao().getChapters(requireNotNull(opened).bookId)
                assertEquals(15, copy.size)
                assertEquals("【0001】春天", copy.first().title)
                assertEquals(false, copy.any { it.hasAudio || it.jsonPath == file.path })
            }
        } finally {
            compose.runOnIdle { open = false }
            compose.waitForIdle()
            db.close()
        }
    }

    @Test fun fastScrollAcrossLongDirectoryWithoutOpeningChapters() {
        val context = RuntimeEnvironment.getApplication()
        val db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java).build()
        val importer = AbkImporter(context, db)
        val player = PlaybackController(context, db)
        val txt = (1..1460).joinToString("\n") { "第${it}章 春天的信\n第${it}段文字。" }
        val book = runBlocking { importer.importPlainTxt(txt.byteInputStream(), "测试书.txt") }
        var open by mutableStateOf(true)
        compose.setContent {
            if (open) NovelVoiceTheme {
                ReaderScreen(
                    book.bookId, db, importer, player, ReaderSettings(), {}, { _, _, _ -> }, {}, {}, {},
                )
            }
        }
        try {
            compose.waitUntil(10_000) { compose.onAllNodesWithText("第1段文字。").fetchSemanticsNodes().isNotEmpty() }
            compose.onNodeWithText("本章  ", substring = true).performClick()
            compose.onNodeWithText("目录").performClick()
            val rail = compose.onNodeWithContentDescription("快速滚动目录")
            rail.assertIsDisplayed()
            val sheet = ShadowDialog.getLatestDialog()?.window?.decorView
            if (sheet != null) savePreview("directory", sheet)
            rail.performTouchInput {
                down(Offset(centerX, 17f))
                moveTo(center)
            }
            compose.onNodeWithText(" / 1460   ", substring = true).assertIsDisplayed()
            if (sheet != null) savePreview("directory-drag", sheet)
            rail.performTouchInput {
                moveTo(Offset(centerX, bottom))
                up()
            }
            compose.onNodeWithText(" / 1460   ", substring = true).assertDoesNotExist()
            compose.onNodeWithText("第1460章 春天的信").assertIsDisplayed()
            rail.performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
            compose.onNodeWithText("当前").assertIsDisplayed()
            compose.onNodeWithText("正序").performClick()
            rail.performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
            compose.onNodeWithText("第1460章 春天的信").assertIsDisplayed()
            compose.onNode(hasSetTextAction()).performTextInput("第980章")
            rail.assertDoesNotExist()
            compose.onNodeWithText("第980章 春天的信").performClick()
            compose.waitUntil(10_000) { compose.onAllNodesWithText("第980段文字。").fetchSemanticsNodes().isNotEmpty() }
        } finally {
            compose.runOnIdle { open = false }
            compose.waitForIdle()
            player.release()
            db.close()
        }
    }

    @Test fun resumeLastPageTapNextChapterAndSwipeBack() {
        val context = RuntimeEnvironment.getApplication()
        val db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java).build()
        val importer = AbkImporter(context, db)
        val player = PlaybackController(context, db)
        val book = BookEntity("sample", "测试书", totalChapters = 2, lastSegId = 40)
        val chapters = listOf(1, 2).map { id ->
            val title = "第" + id + "章"
            val paragraphs = (1..40).map { index ->
                val seg = TimelineSegment(index.toLong(), text = "章节 $id 段落 $index，测试翻页与阅读进度。")
                TimelineParagraph(index, listOf(seg))
            }
            val file = File(context.cacheDir, "chapter-$id.json")
            file.writeText(Json.encodeToString(ChapterTimeline(id, title, paragraphs = paragraphs)))
            ChapterEntity(book.bookId, id, title, jsonPath = file.absolutePath)
        }
        runBlocking(Dispatchers.IO) {
            db.bookDao().upsertBook(book)
            db.chapterDao().upsertChapters(chapters)
        }
        var settings by mutableStateOf(ReaderSettings())
        var open by mutableStateOf(true)
        var savedChapter = 0
        compose.setContent {
            if (open) NovelVoiceTheme {
                readerView = LocalView.current
                ReaderScreen(
                    book.bookId, db, importer, player, settings,
                    onSettingsChange = { settings = it },
                    onPersistProgress = { chapter, _, _ -> savedChapter = chapter },
                    onBack = {}, onImportAudioPack = {}, onOpenLocalScanForBook = {},
                )
            }
        }
        fun waitForText(text: String) {
            compose.waitUntil(10_000) { compose.onAllNodesWithText(text).fetchSemanticsNodes().isNotEmpty() }
        }
        val last = "章节 1 段落 40，测试翻页与阅读进度。"
        val first = "章节 2 段落 1，测试翻页与阅读进度。"
        try {
            waitForText(last)
            compose.onNodeWithText("章节 1 段落 1，测试翻页与阅读进度。").assertDoesNotExist()
            val centerY = compose.onNodeWithText(last).fetchSemanticsNode().boundsInRoot.center.y
            compose.onRoot().performTouchInput { click(Offset(width * 0.9f, centerY)) }
            waitForText(first)
            compose.runOnIdle { assertEquals(2, savedChapter) }
            compose.runOnIdle { settings = settings.copy(fontSizeSp = 25f, lineHeightSp = 40f) }
            compose.onNodeWithText(first).assertExists()
            compose.onRoot().performTouchInput { swipeRight() }
            waitForText(last)
            compose.runOnIdle { assertEquals(1, savedChapter) }
            compose.onNodeWithText("本章  ", substring = true).performClick()
            listOf("目录", "进度", "听书", "设置").forEach { compose.onNodeWithText(it).assertExists() }
            savePreview("menu")
            compose.onNodeWithText("听书").performClick()
            compose.onNodeWithText("本章还没有配音").assertExists()
            compose.onNodeWithText("扫描音频包").assertExists()
            savePreview("audio")
            compose.onNodeWithText("进度").assertDoesNotExist()
            compose.onNodeWithContentDescription("返回阅读菜单").performClick()
            compose.onNodeWithText("进度").performClick()
            compose.onNodeWithText("本章进度").assertExists()
            savePreview("progress")
            compose.onNodeWithText("扫描音频包").assertDoesNotExist()
            compose.onNode(SemanticsMatcher.keyIsDefined(SemanticsActions.SetProgress))
                .performSemanticsAction(SemanticsActions.SetProgress) { it(0f) }
            waitForText("章节 1 段落 1，测试翻页与阅读进度。")
            compose.onNodeWithText("本章进度").assertDoesNotExist()
            compose.onNodeWithText("本章  ", substring = true).performClick()
            compose.onNodeWithText("进度").performClick()
            compose.onNodeWithText("下一章").performClick()
            waitForText(first)
            compose.runOnIdle { assertEquals(2, savedChapter) }
            compose.onNodeWithText("本章  ", substring = true).performClick()
            compose.onNodeWithText("设置").performClick()
            compose.onNodeWithText("暖光护眼滤镜").assertExists()
            compose.onNodeWithText("重置位置").assertDoesNotExist()
            compose.onNodeWithText("听书设置").performClick()
            compose.onNodeWithText("暖光护眼滤镜").assertDoesNotExist()
            compose.onNodeWithText("重置位置").assertExists()
        } finally {
            compose.runOnIdle { open = false }
            compose.waitForIdle()
            player.release()
            db.close()
        }
    }
}
