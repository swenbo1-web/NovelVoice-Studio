package com.novelvoice.reader.data

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.util.zip.ZipFile
import java.util.zip.ZipInputStream

enum class LocalFileKind(val label: String) {
    ABK(".abk 有声包"),
    TXT(".txt 小说");

    companion object {
        fun fromName(name: String) = when {
            name.endsWith(".abk", ignoreCase = true) -> ABK
            name.endsWith(".txt", ignoreCase = true) -> TXT
            else -> null
        }
    }
}

data class ScannedDocument(
    val uri: Uri,
    val displayName: String,
    val relativePath: String,
    val sizeBytes: Long,
    val kind: LocalFileKind,
)

data class LocalBookCandidate(
    val uri: Uri,
    val displayName: String,
    val relativePath: String,
    val sizeBytes: Long,
    val kind: LocalFileKind,
    val detectedTitle: String,
    val detectedAuthor: String,
    val detectedDescription: String,
    val detectedEncoding: String,
    val chapterCount: Int,
    val voicedChapterCount: Int,
    val wordCount: Int,
    val durationMs: Long,
    val isIncremental: Boolean,
    val sampleChapters: List<String>,
    val matchedBookId: String?,
    val matchedBookTitle: String?,
    val suggestedCategory: String,
    val error: String? = null,
    val previewOnly: Boolean = false,
    val sourceBookId: String? = null,
)

object LocalFolderScanner {
    private val json = Json { ignoreUnknownKeys = true }
    private const val MAX_TXT_BYTES = 30L * 1024L * 1024L // 30 MB
    private const val PREVIEW_BYTES = 64 * 1024

    private fun List<BookEntity>.matchBook(id: String, title: String, author: String): BookEntity? =
        find { it.bookId == id } ?: singleOrNull {
            it.title.trim().equals(title.trim(), ignoreCase = true) &&
                (author.isBlank() || it.author.isBlank() || it.author.trim().equals(author.trim(), ignoreCase = true))
        }

    private fun InputStream.readAtMost(limit: Int): ByteArray {
        val result = ByteArrayOutputStream()
        val buffer = ByteArray(8192)
        while (result.size() < limit) {
            val count = read(buffer, 0, minOf(buffer.size, limit - result.size()))
            if (count < 0) break
            result.write(buffer, 0, count)
        }
        return result.toByteArray()
    }

    suspend fun scanFolder(
        context: Context,
        treeUri: Uri,
        audioOnly: Boolean = false,
    ): List<ScannedDocument> = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        val rootDocId = runCatching { DocumentsContract.getTreeDocumentId(treeUri) }.getOrNull()
            ?: return@withContext emptyList()

        val results = mutableListOf<ScannedDocument>()

        val pending = ArrayDeque<Pair<String, String>>()
        val visited = hashSetOf<String>()
        pending.add(rootDocId to "")
        while (pending.isNotEmpty()) {
            ensureActive()
            val (parentDocId, relPrefix) = pending.removeFirst()
            if (!visited.add(parentDocId)) continue
            val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
            val projection = arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE,
                DocumentsContract.Document.COLUMN_SIZE,
            )
            try {
                resolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
                    val idIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                    val nameIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                    val mimeIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                    val sizeIdx = cursor.getColumnIndex(DocumentsContract.Document.COLUMN_SIZE)

                    while (cursor.moveToNext()) {
                        ensureActive()
                        val docId = if (idIdx >= 0) cursor.getString(idIdx) else continue
                        val name = (if (nameIdx >= 0) cursor.getString(nameIdx) else null) ?: continue
                        if (name.startsWith(".")) continue
                        val mime = (if (mimeIdx >= 0) cursor.getString(mimeIdx) else null) ?: ""
                        val size = if (sizeIdx >= 0 && !cursor.isNull(sizeIdx)) cursor.getLong(sizeIdx) else 0L
                        val relPath = if (relPrefix.isEmpty()) name else "$relPrefix/$name"

                        if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                            pending.add(docId to relPath)
                        } else {
                            val kind = LocalFileKind.fromName(name)
                            if (kind != null && (!audioOnly || kind == LocalFileKind.ABK)) {
                                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                                results.add(
                                    ScannedDocument(
                                        uri = docUri,
                                        displayName = name,
                                        relativePath = relPath,
                                        sizeBytes = size.coerceAtLeast(0L),
                                        kind = kind,
                                    )
                                )
                            }
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (parentDocId == rootDocId) error("无法读取该文件夹，请重新选择")
            }
        }

        results.distinctBy { it.uri }
    }

    suspend fun analyzeDocument(
        context: Context,
        doc: ScannedDocument,
        existingBooks: List<BookEntity>,
    ): LocalBookCandidate = withContext(Dispatchers.IO) {
        val fallbackTitle = doc.displayName.substringBeforeLast('.').ifBlank { doc.displayName }
        runCatching {
            when (doc.kind) {
                LocalFileKind.ABK -> analyzeAbk(context, doc, existingBooks, fallbackTitle)
                LocalFileKind.TXT -> analyzeTxt(context, doc, existingBooks, fallbackTitle)
            }
        }.getOrElse { err ->
            if (err is CancellationException) throw err
            LocalBookCandidate(
                uri = doc.uri,
                displayName = doc.displayName,
                relativePath = doc.relativePath,
                sizeBytes = doc.sizeBytes,
                kind = doc.kind,
                detectedTitle = fallbackTitle,
                detectedAuthor = "",
                detectedDescription = "",
                detectedEncoding = "-",
                chapterCount = 0,
                voicedChapterCount = 0,
                wordCount = 0,
                durationMs = 0L,
                isIncremental = false,
                sampleChapters = emptyList(),
                matchedBookId = null,
                matchedBookTitle = null,
                suggestedCategory = "未分类",
                error = err.message ?: "解析失败",
            )
        }
    }

    private fun analyzeAbk(
        context: Context,
        doc: ScannedDocument,
        existingBooks: List<BookEntity>,
        fallbackTitle: String,
    ): LocalBookCandidate {
        fun readManifest(input: InputStream): AbkManifest {
            val limit = 16 * 1024 * 1024
            val bytes = input.readAtMost(limit + 1)
            require(bytes.size <= limit) { "书包目录过大" }
            return json.decodeFromString(bytes.toString(Charsets.UTF_8))
        }
        val manifest = if (doc.uri.scheme == "file") {
            // Open the index directly, without decompressing audio before it.
            ZipFile(File(requireNotNull(doc.uri.path))).use { zip ->
                zip.getEntry("book.json")?.let { zip.getInputStream(it).use(::readManifest) }
            }
        } else {
            val stream = context.contentResolver.openInputStream(doc.uri) ?: error("无法读取文件")
            ZipInputStream(stream.buffered()).use { zip ->
                var entry = zip.nextEntry
                while (entry != null && entry.name != "book.json") {
                    zip.closeEntry()
                    entry = zip.nextEntry
                }
                if (entry != null) readManifest(zip) else null
            }
        }
        val m = manifest ?: error("缺少 book.json（非有效 .abk 书包）")
        val title = m.title.ifBlank { fallbackTitle }
        val matched = existingBooks.matchBook(m.bookId, title, m.author)
        val voicedCount = m.chapters.count { it.hasAudio && !it.audioFile.isNullOrBlank() }
        val totalWords = m.chapters.sumOf { it.wordCount }
        val totalDur = m.chapters.sumOf { it.durationMs.coerceAtLeast(0L) }
        val samples = m.chapters.take(3).map { it.title }
        val suggestedCat = matched?.category?.takeIf { it.isNotBlank() && it != "未分类" }
            ?: BookCategoryGuesser.suggest(title, m.description)

        return LocalBookCandidate(
            uri = doc.uri,
            displayName = doc.displayName,
            relativePath = doc.relativePath,
            sizeBytes = doc.sizeBytes,
            kind = LocalFileKind.ABK,
            detectedTitle = title,
            detectedAuthor = m.author,
            detectedDescription = m.description,
            detectedEncoding = "ABK/UTF-8",
            sourceBookId = m.bookId,
            chapterCount = maxOf(m.totalChapters, m.chapters.size),
            voicedChapterCount = voicedCount,
            wordCount = totalWords,
            durationMs = totalDur,
            isIncremental = m.isIncremental,
            sampleChapters = samples,
            matchedBookId = matched?.bookId,
            matchedBookTitle = matched?.title,
            suggestedCategory = suggestedCat,
        )
    }

    private fun analyzeTxt(
        context: Context,
        doc: ScannedDocument,
        existingBooks: List<BookEntity>,
        fallbackTitle: String,
    ): LocalBookCandidate {
        if (doc.sizeBytes > MAX_TXT_BYTES) {
            error("文件过大 (>30MB)，请拆分后导入")
        }
        val stream = context.contentResolver.openInputStream(doc.uri) ?: error("无法读取文件")
        val preview = doc.uri.scheme == "file" && doc.sizeBytes > PREVIEW_BYTES
        val raw = stream.use { input ->
            input.readAtMost(if (preview) PREVIEW_BYTES else MAX_TXT_BYTES.toInt() + 1)
        }
        if (raw.size.toLong() > MAX_TXT_BYTES) {
            error("文件过大 (>30MB)，请拆分后导入")
        }
        val (charset, text) = AbkImporter.decodeChineseTextWithCharset(raw, partial = preview)
        val split = TxtChapterSplitter.split(text, fallbackTitle)
        val computedId = AbkImporter.makeBookId(split.title, split.author)
        val matched = existingBooks.matchBook(computedId, split.title, split.author)
        val words = if (preview) 0 else text.count { !it.isWhitespace() }
        val samples = split.chapters.take(3).map { it.first }
        val suggestedCat = matched?.category?.takeIf { it.isNotBlank() && it != "未分类" }
            ?: BookCategoryGuesser.suggest(split.title, split.description)

        return LocalBookCandidate(
            uri = doc.uri,
            displayName = doc.displayName,
            relativePath = doc.relativePath,
            sizeBytes = if (doc.sizeBytes > 0L) doc.sizeBytes else raw.size.toLong(),
            kind = LocalFileKind.TXT,
            detectedTitle = split.title,
            detectedAuthor = split.author,
            detectedDescription = split.description,
            detectedEncoding = charset,
            previewOnly = preview,
            sourceBookId = computedId,
            chapterCount = split.chapters.size,
            voicedChapterCount = 0,
            wordCount = words,
            durationMs = 0L,
            isIncremental = false,
            sampleChapters = samples,
            matchedBookId = matched?.bookId,
            matchedBookTitle = matched?.title,
            suggestedCategory = suggestedCat,
        )
    }
}
