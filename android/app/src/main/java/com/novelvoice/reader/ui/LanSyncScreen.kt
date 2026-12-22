package com.novelvoice.reader.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CloudDownload
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.LanSyncClient
import com.novelvoice.reader.data.SyncBookItem
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LanSyncScreen(
    initialUrl: String,
    db: AppDatabase,
    importer: AbkImporter,
    onSaveUrl: (String) -> Unit,
    onBack: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    val client = remember { LanSyncClient() }
    var serverUrl by remember { mutableStateOf(initialUrl) }
    var remoteBooks by remember { mutableStateOf<List<SyncBookItem>>(emptyList()) }
    var status by remember { mutableStateOf("请输入电脑端工作台右上角显示的局域网地址") }
    var loading by remember { mutableStateOf(false) }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("局域网增量同步") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回")
                    }
                },
            )
        }
    ) { padding ->
        Column(modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = serverUrl,
                    onValueChange = { serverUrl = it },
                    label = { Text("电脑端地址") },
                    placeholder = { Text("http://192.168.1.100:7860") },
                    singleLine = true,
                    modifier = Modifier.weight(1f),
                )
                Spacer(Modifier.width(10.dp))
                Button(enabled = !loading, onClick = {
                    onSaveUrl(serverUrl)
                    loading = true
                    status = "正在连接电脑端…"
                    scope.launch {
                        runCatching {
                            val ping = client.ping(serverUrl)
                            val books = client.fetchBooks(serverUrl)
                            remoteBooks = books
                            status = "已连接 NovelVoice Studio v${ping.version}，共发现 ${books.size} 本书"
                        }.onFailure {
                            status = "连接失败：${it.message}"
                        }
                        loading = false
                    }
                }) {
                    Text("连接")
                }
            }

            Spacer(Modifier.height(10.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (loading) {
                    CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                    Spacer(Modifier.width(8.dp))
                }
                Text(status, fontSize = 13.sp, color = Color.Gray)
            }
            Spacer(Modifier.height(14.dp))

            LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(remoteBooks, key = { it.bookId }) { rb ->
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(14.dp)) {
                            Text("《${rb.title}》", fontWeight = FontWeight.Bold, fontSize = 16.sp)
                            Text(
                                "${rb.author} · 总 ${rb.totalChapters} 章 · 电脑端已配音 ${rb.readyAudioChapters.size} 章",
                                fontSize = 12.sp,
                                color = Color.Gray,
                            )
                            Spacer(Modifier.height(10.dp))
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                Button(enabled = !loading && rb.readyAudioChapters.isNotEmpty(), onClick = {
                                    loading = true
                                    status = "正在对比本地缺失配音章节…"
                                    scope.launch {
                                        runCatching {
                                            val localVoiced = db.chapterDao().getVoicedChapterIds(rb.bookId).toSet()
                                            val missing = rb.readyAudioChapters.filter { it !in localVoiced }
                                            if (missing.isEmpty()) {
                                                status = "《${rb.title}》已配音章节已全部同步！"
                                            } else {
                                                status = "正在同步 ${missing.size} 个新增配音章节…"
                                                val res = client.downloadAndImport(
                                                    baseUrl = serverUrl,
                                                    bookId = rb.bookId,
                                                    chapterIds = missing,
                                                    includeTextOnly = false,
                                                    importer = importer,
                                                )
                                                status = "✅ 同步完成：《${res.title}》新增 ${res.voicedChapters} 章音频"
                                            }
                                        }.onFailure {
                                            status = "同步失败：${it.message}"
                                        }
                                        loading = false
                                    }
                                }) {
                                    Icon(Icons.Default.CloudDownload, null, modifier = Modifier.size(16.dp))
                                    Spacer(Modifier.width(6.dp))
                                    Text("同步新增音频")
                                }

                                Button(enabled = !loading, onClick = {
                                    loading = true
                                    status = "正在拉取全本文字 + 已配音章节…"
                                    scope.launch {
                                        runCatching {
                                            val res = client.downloadAndImport(
                                                baseUrl = serverUrl,
                                                bookId = rb.bookId,
                                                chapterIds = null,
                                                includeTextOnly = true,
                                                importer = importer,
                                            )
                                            status = "✅ 全本同步完成：《${res.title}》共 ${res.importedChapters} 章（配音 ${res.voicedChapters} 章）"
                                        }.onFailure {
                                            status = "同步失败：${it.message}"
                                        }
                                        loading = false
                                    }
                                }) {
                                    Text("同步全本")
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
