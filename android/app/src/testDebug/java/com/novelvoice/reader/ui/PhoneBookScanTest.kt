package com.novelvoice.reader.ui

import android.app.AppOpsManager
import android.os.Environment
import android.os.Process
import android.os.storage.StorageManager
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.room.Room
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.data.LocalFileKind
import com.novelvoice.reader.data.LocalFolderScanner
import com.novelvoice.reader.data.PhoneBookScanner
import com.novelvoice.reader.data.StorageRoot
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.StorageVolumeBuilder
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "w360dp-h740dp-mdpi")
class PhoneBookScanTest {
    @get:Rule val files = TemporaryFolder()
    @get:Rule val compose = createComposeRule()

    private val context get() = RuntimeEnvironment.getApplication()
    private val sample = "《春天》\n作者：测试\n第1章 开始\n第一行。\n第2章 结束\n第二行。"

    private fun write(root: File, path: String, text: String): File {
        return File(root, path).apply { parentFile?.mkdirs(); writeText(text) }
    }

    private fun permission(allowed: Boolean) {
        val ops = context.getSystemService(AppOpsManager::class.java)
        shadowOf(ops).setMode(
            "android:manage_external_storage", context.applicationInfo.uid, context.packageName,
            if (allowed) AppOpsManager.MODE_ALLOWED else AppOpsManager.MODE_IGNORED,
        )
    }

    @Test fun findsNestedBooksAcrossVolumesAndOnlyDeduplicatesIdenticalContent() = runBlocking {
        val phone = files.newFolder("phone")
        val card = files.newFolder("card")
        write(phone, "one/two/three/four/five/six/novel.TXT", sample)
        write(card, "backup.txt", sample)
        write(card, "novel.txt", sample.replace("春天", "秋天"))
        write(phone, "Android/media/podcast/book.AbK", "example")
        write(phone, "Android/data/app/private.txt", "skip")
        write(phone, "Android/obb/app/private.txt", "skip")
        write(phone, ".hidden/ignore.txt", "skip")
        write(phone, "Download/empty.txt", "")
        write(phone, "Download/other.jpg", "skip")
        val roots = listOf(StorageRoot(phone, "手机"), StorageRoot(card, "SD"), StorageRoot(phone, "别名"))
        val scan = PhoneBookScanner.discover(roots)
        assertEquals(1, scan.duplicateCount)
        assertEquals(3, scan.documents.size)
        assertEquals(2, scan.documents.count { it.kind == LocalFileKind.TXT })
        val audio = PhoneBookScanner.discover(roots, audioOnly = true)
        assertEquals("book.AbK", audio.documents.single().displayName)
        assertTrue(LocalFolderScanner.analyzeDocument(context, audio.documents.single(), emptyList()).error != null)
    }

    @Test fun scansAreCancellableAndDoNotModifyTheSource() = runBlocking {
        val phone = files.newFolder("cancel")
        val original = write(phone, "first.txt", sample)
        var completed = false
        val job = launch {
            PhoneBookScanner.discover(listOf(StorageRoot(phone, "phone"))) { _, _ -> cancel() }
            completed = true
        }
        job.join()
        assertTrue(job.isCancelled)
        assertFalse(completed)
        assertEquals(sample, original.readText())
    }

    @Test fun textPreviewAndIncrementalAudioMatchTheirShelfBook() = runBlocking {
        val root = files.newFolder("metadata")
        write(root, "deep/novel.txt", sample + "长篇内容。".repeat(6000))
        ZipOutputStream(File(root, "audio.abk").outputStream()).use { out ->
            out.putNextEntry(ZipEntry("1.json"))
            out.write("""{"chapter_id":1,"title":"第一章","paragraphs":[]}""".toByteArray())
            out.closeEntry()
            out.putNextEntry(ZipEntry("chapters/audio.m4a"))
            out.write(ByteArray(100))
            out.closeEntry()
            out.putNextEntry(ZipEntry("book.json"))
            out.write("""{"book_id":"shelf","title":"春天","is_incremental":true,"chapters":[{"chapter_id":1,"title":"第一章","text_file":"1.json","has_audio":true,"audio_file":"chapters/audio.m4a"}]}""".toByteArray())
            out.closeEntry()
        }
        val shelf = listOf(BookEntity("shelf", "春天", author = "测试"))
        val result = PhoneBookScanner.discover(listOf(StorageRoot(root, "手机")))
        val candidates = result.documents.map { LocalFolderScanner.analyzeDocument(context, it, shelf) }
        candidates.forEach { assertNull(it.error); assertEquals("${it.detectedTitle} ${it.detectedEncoding}", "shelf", it.matchedBookId) }
        val text = candidates.single { it.kind == LocalFileKind.TXT }
        assertTrue(text.previewOnly)
        assertEquals("测试", text.detectedAuthor)
        val audio = candidates.single { it.kind == LocalFileKind.ABK }
        assertTrue(audio.isIncremental)
        assertEquals(1, audio.voicedChapterCount)

        val db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java).build()
        try {
            db.bookDao().upsertBook(shelf.single())
            val imported = File(root, "audio.abk").inputStream().use {
                AbkImporter(context, db).importAbk(it, targetBookId = audio.matchedBookId)
            }
            assertTrue(imported.isMerge)
            assertEquals(1, imported.voicedChapters)
            assertTrue(db.chapterDao().getChapter("shelf", 1)?.hasAudio == true)
            assertEquals(1, db.bookDao().getAllBooks().size)
        } finally {
            db.close()
        }
    }

    @Test fun cancellingThePermissionExplanationDoesNotStartAScan() {
        permission(false)
        assertFalse(PhoneBookScanner.hasAccess(context))
        var started = false
        compose.setContent {
            val request = rememberPhoneScanLauncher(onGranted = { started = true }, onUnavailable = {})
            androidx.compose.material3.Button(onClick = request) { androidx.compose.material3.Text("全机扫描") }
        }
        compose.onNodeWithText("全机扫描").performClick()
        compose.onNodeWithText("允许扫描手机书籍？").assertExists()
        compose.onNodeWithText("取消").performClick()
        compose.onNodeWithText("允许扫描手机书籍？").assertDoesNotExist()
        assertFalse(started)
    }

    @Test fun authorizedScanRequiresConfirmationAndUpdatesTheShelf() {
        val root = files.newFolder("library")
        val original = write(root, "Download/novel.txt", sample)
        val storage = shadowOf(context.getSystemService(StorageManager::class.java))
        storage.resetStorageVolumeList()
        storage.addStorageVolume(
            StorageVolumeBuilder("primary", root, "手机", Process.myUserHandle(), Environment.MEDIA_MOUNTED)
                .setIsPrimary(true).build()
        )
        permission(true)
        assertTrue(PhoneBookScanner.hasAccess(context))
        val db = Room.inMemoryDatabaseBuilder(context, AppDatabase::class.java).build()
        val importer = AbkImporter(context, db)
        fun shelf() = runBlocking(Dispatchers.IO) { db.bookDao().getAllBooks() }
        var open by mutableStateOf(true)
        compose.setContent {
            if (open) LocalScanScreen(
                targetBookId = null, initialTreeUri = null, preferPhone = true,
                db = db, importer = importer, onSaveMode = {}, onSaveTreeUri = {}, onBack = {},
            )
        }
        fun waitForText(label: String) {
            compose.waitUntil(8_000) { compose.onAllNodesWithText(label).fetchSemanticsNodes().isNotEmpty() }
        }
        try {
            waitForText("春天")
            compose.onNodeWithText("全选新书").performClick()
            compose.onNodeWithText("导入 (1)").performClick()
            assertTrue(shelf().isEmpty())
            compose.onNodeWithText("取消").performClick()
            assertTrue(shelf().isEmpty())
            compose.onNodeWithText("导入 (1)").performClick()
            compose.onNodeWithText("确认导入").performClick()
            waitForText("导入结果")
            assertEquals(2, shelf().single().totalChapters)
            assertEquals(sample, original.readText())
            compose.onNodeWithText("好的").performClick()
            compose.onNodeWithText("书架已有").assertExists()
        } finally {
            compose.runOnIdle { open = false }
            compose.waitForIdle()
            db.close()
            storage.resetStorageVolumeList()
        }
    }
}
