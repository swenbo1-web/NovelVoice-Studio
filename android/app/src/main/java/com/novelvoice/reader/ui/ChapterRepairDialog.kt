package com.novelvoice.reader.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.data.ChapterRepair
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun ChapterRepairDialog(
    book: BookEntity,
    db: AppDatabase,
    onDismiss: () -> Unit,
    onOpen: (BookEntity) -> Unit,
) {
    val context = LocalContext.current.applicationContext
    val importer = remember(db) { AbkImporter(context, db) }
    val scope = rememberCoroutineScope()
    var detected by remember(book.bookId) { mutableStateOf<ChapterRepair?>(null) }
    var preview by remember(book.bookId) { mutableStateOf<ChapterRepair?>(null) }
    var estimate by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    var saving by remember { mutableStateOf(false) }

    LaunchedEffect(book.bookId) {
        try {
            detected = ChapterRepair.preview(book.bookId, db, importer)
        } catch (cancel: CancellationException) {
            throw cancel
        } catch (e: Exception) {
            error = e.message ?: "读取失败，请检查书籍文件"
        }
    }
    LaunchedEffect(detected, estimate) {
        val base = detected ?: return@LaunchedEffect
        preview = if (estimate) withContext(Dispatchers.Default) { base.divideLongChapters() } else base
    }

    val result = preview
    AlertDialog(
        onDismissRequest = { if (!saving) onDismiss() },
        title = { Text("重新分章", fontWeight = FontWeight.SemiBold) },
        text = {
            Column(
                Modifier.fillMaxWidth().heightIn(max = 410.dp).verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Text(book.title, maxLines = 1, overflow = TextOverflow.Ellipsis)
                when {
                    error != null -> Text(error.orEmpty(), color = MaterialTheme.colorScheme.error)
                    saving || result == null -> {
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                        Text(if (saving) "正在保存文字副本…" else "正在检查章节标题…")
                    }
                    else -> {
                        Text(
                            "原目录 ${result.oldCount} 章  →  新目录 ${result.chapters.size} 章",
                            color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.SemiBold,
                        )
                        if ((detected?.longCount ?: 0) > 0) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text("超长章节辅助分段", modifier = Modifier.weight(1f))
                                Switch(checked = estimate, onCheckedChange = { preview = null; estimate = it })
                            }
                            Text(
                                if (estimate) "含 ${result.estimatedParts} 个估算分段，已标注「分段」。"
                                else "仍有 ${result.longCount} 章超过 2 万字符。找不到标题时，可按段落或句子估分。",
                                fontSize = 12.sp, lineHeight = 17.sp,
                            )
                        }
                        if (result.chapters.size > result.oldCount) {
                            val first = result.firstChange
                            Text("从目录第 ${first + 1} 项开始变化", fontSize = 12.sp)
                            result.chapters.drop(first).take(5).forEach { (title, body) ->
                                Row(Modifier.fillMaxWidth().padding(vertical = 1.dp)) {
                                    Text(title, maxLines = 1, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f))
                                    Text("  ${body.length} 字符", fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                }
                            }
                            Text("将另存为纯文字副本。配音、书签和阅读进度都保留在原书中。", fontSize = 13.sp)
                        } else {
                            Text("未发现可再拆分的章节。若原书导入时已丢失内容，请使用原始 TXT。")
                        }
                    }
                }
            }
        },
        confirmButton = {
            if (error == null && result != null && result.chapters.size > result.oldCount) {
                TextButton(enabled = !saving, onClick = {
                    saving = true
                    scope.launch {
                        try {
                            val saved = importer.saveTextCopy(book, result.chapters)
                            val copy = requireNotNull(db.bookDao().getBook(saved.bookId))
                            onDismiss()
                            onOpen(copy)
                        } catch (cancel: CancellationException) {
                            throw cancel
                        } catch (e: Exception) {
                            error = e.message ?: "保存失败，请检查存储空间"
                        } finally {
                            saving = false
                        }
                    }
                }) { Text("另存并打开") }
            }
        },
        dismissButton = {
            TextButton(enabled = !saving, onClick = onDismiss) {
                Text(if (error != null || (result != null && result.oldCount == result.chapters.size)) "关闭" else "取消")
            }
        },
    )
}
