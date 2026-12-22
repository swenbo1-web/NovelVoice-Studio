package com.novelvoice.reader.data

import android.content.Context
import androidx.room.withTransaction
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset
import java.nio.charset.CodingErrorAction
import java.security.MessageDigest
import java.util.UUID
import java.util.zip.ZipInputStream

data class ImportResult(
    val bookId: String,
    val title: String,
    val importedChapters: Int,
    val voicedChapters: Int,
    val isMerge: Boolean,
)

class AbkImporter(
    private val context: Context,
    private val db: AppDatabase,
) {
    private val json = Json { ignoreUnknownKeys = true; prettyPrint = false }

    private fun File.bookEntry(relative: String): File {
        val entry = File(this, relative).canonicalFile
        require(entry.path.startsWith(canonicalPath + File.separator)) { "书包内的文件路径无效" }
        return entry
    }

    /**
     * Import a full or incremental .abk ZIP package.
     * Merges chapters by (bookId, chapterId) while preserving existing reading progress!
     */
    suspend fun importAbk(
        inputStream: InputStream,
        targetBookId: String? = null,
        category: String? = null,
    ): ImportResult = withContext(Dispatchers.IO) {
        val tempDir = File(context.cacheDir, "abk_tmp_${System.currentTimeMillis()}").apply { mkdirs() }
        try {
            // 1. Extract ZIP safely
            ZipInputStream(inputStream.buffered()).use { zis ->
                var entry = zis.nextEntry
                while (entry != null) {
                    if (!entry.isDirectory) {
                        val dest = tempDir.bookEntry(entry.name)
                        dest.parentFile?.mkdirs()
                        dest.outputStream().use { out -> zis.copyTo(out) }
                    }
                    zis.closeEntry()
                    entry = zis.nextEntry
                }
            }

            val manifestFile = File(tempDir, "book.json")
            require(manifestFile.isFile) { "无效的 .abk 书包：缺少 book.json" }
            val manifest = json.decodeFromString<AbkManifest>(manifestFile.readText(Charsets.UTF_8))

            val bookId = targetBookId ?: manifest.bookId
            require(bookId.isNotBlank() && bookId != "." && bookId != ".." &&
                '/' !in bookId && '\\' !in bookId) { "书籍编号无效" }
            val existingBook = db.bookDao().getBook(bookId)
            val bookDir = File(context.filesDir, "books/$bookId").apply { mkdirs() }
            val chaptersDestDir = File(bookDir, "chapters").apply { mkdirs() }

            val existingChapterMeta = if (existingBook != null) {
                db.chapterDao().getChapters(bookId).associateBy { it.chapterId }
            } else {
                emptyMap()
            }

            val entities = mutableListOf<ChapterEntity>()
            var voicedCount = 0

            for (ch in manifest.chapters) {
                val srcJson = tempDir.bookEntry(ch.textFile)
                if (!srcJson.isFile) continue
                val stem = "ch_${ch.chapterId.toString().padStart(4, '0')}"
                val dstJson = File(chaptersDestDir, "$stem.json")
                srcJson.copyTo(dstJson, overwrite = true)

                var audioAbsPath: String? = null
                val hasAudio = ch.hasAudio && ch.audioFile != null
                if (hasAudio) {
                    val srcAudio = tempDir.bookEntry(ch.audioFile!!)
                    if (srcAudio.isFile) {
                        val dstAudio = File(chaptersDestDir, "$stem.m4a")
                        srcAudio.copyTo(dstAudio, overwrite = true)
                        audioAbsPath = dstAudio.absolutePath
                        voicedCount++
                    }
                }

                val prev = existingChapterMeta[ch.chapterId]
                entities.add(
                    ChapterEntity(
                        bookId = bookId,
                        chapterId = ch.chapterId,
                        title = ch.title,
                        wordCount = ch.wordCount,
                        hasAudio = audioAbsPath != null,
                        durationMs = if (audioAbsPath != null) ch.durationMs else 0L,
                        jsonPath = dstJson.absolutePath,
                        audioPath = audioAbsPath,
                        isRead = prev?.isRead ?: false,
                        lastReadAt = prev?.lastReadAt ?: 0L,
                    )
                )
            }

            if (existingBook == null) {
                val resolvedCategory = category?.trim()?.takeIf { it.isNotEmpty() }
                    ?: BookCategoryGuesser.suggest(manifest.title, manifest.description)
                db.bookDao().upsertBook(
                    BookEntity(
                        bookId = bookId,
                        title = manifest.title,
                        author = manifest.author,
                        description = manifest.description,
                        category = resolvedCategory,
                        totalChapters = maxOf(manifest.totalChapters, entities.size),
                        lastChapterId = entities.firstOrNull()?.chapterId ?: 1,
                    )
                )
            } else if (!category.isNullOrBlank() && existingBook.category == "未分类") {
                db.bookDao().updateCategory(bookId, category.trim())
            }

            // Batch upsert in chunks to stay snappy even for 1000+ chapters
            entities.chunked(200).forEach { chunk ->
                db.chapterDao().upsertChapters(chunk)
            }
            val totalNow = maxOf(
                db.chapterDao().getChapterCount(bookId),
                existingBook?.totalChapters ?: 0,
                manifest.totalChapters,
            )
            db.bookDao().updateTotalChapters(bookId, totalNow)

            ImportResult(
                bookId = bookId,
                title = existingBook?.title ?: manifest.title,
                importedChapters = entities.size,
                voicedChapters = voicedCount,
                isMerge = existingBook != null,
            )
        } finally {
            tempDir.deleteRecursively()
        }
    }

    /**
     * Import a plain Chinese TXT novel directly (supports UTF-8, GB18030, GBK, UTF-16).
     * Creates text-only chapter JSONs so user can read immediately and import PC audio packs later.
     */
    suspend fun importPlainTxt(
        inputStream: InputStream,
        fileName: String,
        category: String? = null,
    ): ImportResult = withContext(Dispatchers.IO) {
        val text = decodeChineseText(inputStream.readBytes())
        val fallback = fileName.substringBeforeLast('.').ifBlank { "未命名书籍" }
        val (title, author, desc, parsed) = TxtChapterSplitter.split(text, fallback)
        require(parsed.isNotEmpty()) { "未找到可导入的正文" }
        val bookId = makeBookId(title, author)
        val existing = db.bookDao().getBook(bookId)
        val previous = if (existing == null) emptyMap()
            else db.chapterDao().getChapters(bookId).associateBy { it.chapterId }
        // Reusing old IDs after a split would attach later audio, bookmarks and
        // progress to unrelated text. Preserve the original as its own edition.
        if (existing != null && previous.values.any { parsed.getOrNull(it.chapterId - 1)?.first != it.title }) {
            return@withContext saveTextCopy(existing, parsed)
        }
        val book = existing ?: BookEntity(
            bookId, title, author, desc,
            category = category?.trim()?.takeIf { it.isNotEmpty() } ?: BookCategoryGuesser.suggest(title, desc),
            totalChapters = parsed.size,
        )
        writeChapters(book, parsed, previous, existing != null, category)
    }

    internal suspend fun saveTextCopy(
        original: BookEntity,
        chapters: List<Pair<String, String>>,
    ): ImportResult = withContext(Dispatchers.IO) {
        require(chapters.isNotEmpty()) { "没有可保存的章节" }
        val title = original.title + "（重新分章）"
        val book = BookEntity(
            UUID.randomUUID().toString(), title, original.author, original.description,
            category = original.category, totalChapters = chapters.size,
        )
        val directory = File(context.filesDir, "books/${book.bookId}")
        check(directory.mkdirs()) { "无法建立副本目录" }
        try {
            writeChapters(book, chapters, emptyMap(), false, null)
        } catch (e: Exception) {
            // Only this new, uncommitted copy is disposable.
            withContext(NonCancellable) {
                if (db.bookDao().getBook(book.bookId) == null) directory.deleteRecursively()
            }
            throw e
        }
    }

    private suspend fun writeChapters(
        book: BookEntity,
        chapters: List<Pair<String, String>>,
        previous: Map<Int, ChapterEntity>,
        merging: Boolean,
        category: String?,
    ): ImportResult {
        val bookId = book.bookId
        val chaptersDir = File(context.filesDir, "books/$bookId/chapters").apply { mkdirs() }
        val entities = mutableListOf<ChapterEntity>()
        chapters.forEachIndexed { idx, (title, body) ->
            currentCoroutineContext().ensureActive()
            val id = idx + 1
            val old = previous[id]
            if (old?.hasAudio == true) return@forEachIndexed
            val file = File(chaptersDir, "ch_${id.toString().padStart(4, '0')}.json")
            val timeline = ChapterTimeline(
                chapterId = id, title = title,
                paragraphs = body.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }
                    .mapIndexed { i, paragraph ->
                        TimelineParagraph(i, listOf(TimelineSegment(id * 10000L + i + 1, text = paragraph)))
                    }.toList(),
            )
            file.writeText(json.encodeToString(timeline), Charsets.UTF_8)
            entities.add(
                ChapterEntity(
                    bookId, id, title, wordCount = body.count { !it.isWhitespace() }, jsonPath = file.absolutePath,
                    isRead = old?.isRead ?: false, lastReadAt = old?.lastReadAt ?: 0L,
                )
            )
        }
        db.withTransaction {
            if (!merging) db.bookDao().upsertBook(book)
            else if (!category.isNullOrBlank() && book.category == "未分类") {
                db.bookDao().updateCategory(bookId, category.trim())
            }
            entities.chunked(200).forEach { db.chapterDao().upsertChapters(it) }
            db.bookDao().updateTotalChapters(bookId, db.chapterDao().getChapterCount(bookId))
        }
        return ImportResult(bookId, book.title, entities.size, voicedChapters = 0, isMerge = merging)
    }

    fun loadTimeline(jsonPath: String): ChapterTimeline {
        val file = File(jsonPath)
        return json.decodeFromString(file.readText(Charsets.UTF_8))
    }

    companion object {
        fun makeBookId(title: String, author: String): String {
            val md = MessageDigest.getInstance("SHA-1")
            val bytes = md.digest("${title.trim()}|${author.trim()}".toByteArray(Charsets.UTF_8))
            return bytes.joinToString("") { "%02x".format(it) }.take(16)
        }

        fun decodeChineseTextWithCharset(raw: ByteArray, partial: Boolean = false): Pair<String, String> {
            val utf16Bom = raw.size >= 2 && ((raw[0] == 0xFF.toByte() && raw[1] == 0xFE.toByte()) ||
                (raw[0] == 0xFE.toByte() && raw[1] == 0xFF.toByte()))
            val charsets = if (utf16Bom) listOf("UTF-16") else listOf("UTF-8", "GB18030", "GBK", "UTF-16")
            for (name in charsets) {
                try {
                    val cs = Charset.forName(name)
                    val dec = cs.newDecoder()
                        .onMalformedInput(CodingErrorAction.REPORT)
                        .onUnmappableCharacter(CodingErrorAction.REPORT)
                    val decoded = if (partial) {
                        // A scan preview can end in the middle of a multibyte
                        // character. Leave that tail in the input buffer.
                        val chars = CharBuffer.allocate(raw.size)
                        val status = dec.decode(ByteBuffer.wrap(raw), chars, false)
                        if (status.isError) status.throwException()
                        chars.flip()
                        chars.toString()
                    } else dec.decode(ByteBuffer.wrap(raw)).toString()
                    return name to decoded.removePrefix("\uFEFF")
                } catch (_: CharacterCodingException) {
                    continue
                } catch (_: Exception) {
                    continue
                }
            }
            return "GB18030" to String(raw, Charset.forName("GB18030"))
        }

        fun decodeChineseText(raw: ByteArray): String = decodeChineseTextWithCharset(raw).second
    }
}

object BookCategoryGuesser {
    val presetCategories = listOf("未分类", "都市", "玄幻", "言情", "科幻", "悬疑", "历史", "武侠", "轻小说")

    private val categoryRules: List<Pair<String, List<String>>> = listOf(
        "玄幻" to listOf("修仙", "仙侠", "玄幻", "斗气", "灵气", "宗门", "丹田", "渡劫", "元婴", "飞升", "妖兽", "神通"),
        "科幻" to listOf("科幻", "末世", "星际", "机甲", "赛博", "废土", "丧尸", "飞船", "文明", "太空", "克隆"),
        "悬疑" to listOf("悬疑", "诡异", "推理", "刑侦", "恐怖", "惊悚", "侦探", "凶案", "密室", "灵异", "法医"),
        "历史" to listOf("历史", "大明", "三国", "大唐", "皇朝", "皇帝", "科举", "宰相", "将军", "朝堂", "宋朝", "清朝"),
        "武侠" to listOf("武侠", "江湖", "剑客", "掌门", "秘籍", "内力", "少林", "魔教", "轻功", "刀客"),
        "轻小说" to listOf("轻小说", "异世界", "勇者", "魔王", "转生", "魔法少女", "学园", "召唤"),
        "言情" to listOf("甜宠", "暗恋", "婚恋", "竹马", "青梅", "宫斗", "宅斗", "王妃", "宠妻", "虐恋", "言情"),
        "都市" to listOf("离婚", "前妻", "总裁", "豪门", "都市", "神医", "战神", "校花", "职场", "债主", "首富", "重生"),
    )

    fun suggest(title: String, description: String): String {
        val sample = "$title $description"
        if (sample.isBlank()) return "未分类"
        var bestCategory = "未分类"
        var bestScore = 0
        for ((category, keywords) in categoryRules) {
            val score = keywords.count { sample.contains(it) }
            if (score > bestScore) {
                bestScore = score
                bestCategory = category
            }
        }
        return bestCategory
    }
}

