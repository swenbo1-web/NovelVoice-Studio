package com.novelvoice.reader.ui

import android.content.Intent
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.ExpandLess
import androidx.compose.material.icons.filled.ExpandMore
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Headphones
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.PhoneAndroid
import androidx.compose.material.icons.filled.Search
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.material3.HorizontalDivider
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import com.novelvoice.reader.data.AbkImporter
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookCategoryGuesser
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.data.LocalBookCandidate
import com.novelvoice.reader.data.LocalFileKind
import com.novelvoice.reader.data.LocalFolderScanner
import com.novelvoice.reader.data.PhoneBookScanner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun LocalScanScreen(
    targetBookId: String?,
    initialTreeUri: String?,
    preferPhone: Boolean,
    onSaveMode: (Boolean) -> Unit,
    db: AppDatabase,
    importer: AbkImporter,
    onSaveTreeUri: (String) -> Unit,
    onBack: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var targetBook by remember { mutableStateOf<BookEntity?>(null) }
    var existingBooks by remember { mutableStateOf<List<BookEntity>>(emptyList()) }
    var activeTreeUri by remember { mutableStateOf(initialTreeUri?.let { runCatching { Uri.parse(it) }.getOrNull() }) }
    var scanningPhone by remember { mutableStateOf(preferPhone || initialTreeUri == null) }
    var scanJob by remember { mutableStateOf<Job?>(null) }

    var isScanning by remember { mutableStateOf(false) }
    var scanStatusText by remember { mutableStateOf("") }
    var scanDoneCount by remember { mutableIntStateOf(0) }
    var scanTotalCount by remember { mutableIntStateOf(0) }

    var candidates by remember { mutableStateOf<List<LocalBookCandidate>>(emptyList()) }
    var kindFilter by remember { mutableStateOf("ALL") } // ALL, ABK, TXT
    var searchQuery by remember { mutableStateOf("") }

    val selectedUris = remember { mutableStateMapOf<String, Boolean>() }
    val categoryOverrides = remember { mutableStateMapOf<String, String>() }
    var categoryDialogCandidate by remember { mutableStateOf<LocalBookCandidate?>(null) }

    var isImporting by remember { mutableStateOf(false) }
    var importProgressText by remember { mutableStateOf("") }
    var resultMessage by remember { mutableStateOf<String?>(null) }
    var pendingImport by remember { mutableStateOf<List<LocalBookCandidate>>(emptyList()) }

    fun startScan(treeUri: Uri?) {
        if (isScanning || isImporting) return
        val phone = treeUri == null
        scanningPhone = phone
        onSaveMode(phone)
        isScanning = true
        scanDoneCount = 0
        scanTotalCount = 0
        scanStatusText = "正在查找书籍…"
        selectedUris.clear()
        categoryOverrides.clear()
        candidates = emptyList()
        searchQuery = ""
        kindFilter = "ALL"
        scanJob = scope.launch {
            try {
                val books = db.bookDao().getAllBooks()
                existingBooks = books
                targetBook = books.find { it.bookId == targetBookId }
                val summary = if (treeUri == null) {
                    PhoneBookScanner.scan(context, targetBookId != null) { dirs, found ->
                        withContext(Dispatchers.Main) {
                            scanStatusText = "已检查 $dirs 个目录，发现 $found 个文件"
                        }
                    }
                } else null
                val docs = summary?.documents ?: LocalFolderScanner.scanFolder(context, requireNotNull(treeUri), targetBookId != null)
                scanTotalCount = docs.size
                val analyzed = mutableListOf<LocalBookCandidate>()
                for ((index, doc) in docs.withIndex()) {
                    ensureActive()
                    scanStatusText = "正在分析 ${index + 1} / ${docs.size}  ·  ${doc.displayName}"
                    val candidate = LocalFolderScanner.analyzeDocument(context, doc, books)
                    if (targetBookId == null || candidate.matchedBookId == targetBookId) {
                        analyzed.add(candidate)
                    }
                    scanDoneCount = index + 1
                }
                candidates = analyzed.sortedWith(
                    compareBy<LocalBookCandidate> { it.error != null }
                        .thenBy { it.matchedBookId != null }
                        .thenBy { it.kind }
                        .thenBy { it.detectedTitle.lowercase() }
                )
                scanStatusText = buildString {
                    when {
                        candidates.isNotEmpty() -> {
                            append("找到 ${candidates.size} 个文件")
                            val existing = candidates.count { it.matchedBookId != null }
                            if (existing > 0) append(" · 书架已有 $existing 个")
                        }
                        targetBookId != null -> append("没有找到与本书匹配的音频包")
                        else -> append("没有找到 TXT 或 ABK 文件")
                    }
                    if (summary != null && summary.duplicateCount > 0) append(" · 去重 ${summary.duplicateCount} 个")
                    if (summary != null && summary.unreadableCount > 0) append(" · ${summary.unreadableCount} 项无法读取")
                }
            } catch (e: CancellationException) {
                scanStatusText = "已取消扫描"
                throw e
            } catch (e: Exception) {
                scanStatusText = e.message ?: "扫描失败，请重新选择目录"
            } finally {
                isScanning = false
            }
        }
    }

    val requestPhoneScan = rememberPhoneScanLauncher(
        onGranted = { startScan(null) },
        onUnavailable = { scanStatusText = it },
    )
    BackHandler(enabled = isScanning || isImporting) { if (isScanning) scanJob?.cancel() }

    val folderPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            runCatching {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            }
            activeTreeUri = uri
            onSaveTreeUri(uri.toString())
            startScan(uri)
        }
    }

    LaunchedEffect(targetBookId) {
        if (targetBookId != null) {
            targetBook = withContext(Dispatchers.IO) { db.bookDao().getBook(targetBookId) }
        }
    }

    LaunchedEffect(Unit) {
        val uri = activeTreeUri
        if (preferPhone && PhoneBookScanner.hasAccess(context)) {
            startScan(null)
        } else if (!preferPhone && uri != null && context.contentResolver.persistedUriPermissions.any {
                it.uri == uri && it.isReadPermission
            }) {
            startScan(uri)
        }
    }

    fun importCandidates(list: List<LocalBookCandidate>) {
        if (list.isEmpty() || isImporting || isScanning) return
        if (scanningPhone && !PhoneBookScanner.hasAccess(context)) {
            scanStatusText = "读取权限已关闭，请重新授权并扫描"
            return
        }
        isImporting = true
        scope.launch {
            var okCount = 0
            var failCount = 0
            val summaryLines = mutableListOf<String>()

            for ((idx, item) in list.withIndex()) {
                ensureActive()
                importProgressText = "正在导入 (${idx + 1}/${list.size})：《${item.detectedTitle}》…"
                val chosenCategory = categoryOverrides[item.uri.toString()] ?: item.suggestedCategory
                val targetId = when {
                    targetBookId != null && item.kind == LocalFileKind.ABK -> targetBookId
                    item.kind == LocalFileKind.ABK && item.matchedBookId != null -> item.matchedBookId
                    else -> null
                }

                val res = withContext(Dispatchers.IO) {
                    runCatching {
                        val stream = context.contentResolver.openInputStream(item.uri) ?: error("无法读取文件")
                        stream.use { input ->
                            when (item.kind) {
                                LocalFileKind.ABK -> importer.importAbk(input, targetBookId = targetId, category = chosenCategory)
                                LocalFileKind.TXT -> importer.importPlainTxt(input, item.displayName, category = chosenCategory)
                            }
                        }
                    }
                }
                res.onSuccess { r ->
                    okCount++
                    val verb = if (r.isMerge) "合并" else "导入"
                    summaryLines.add("✅ $verb《${r.title}》${r.importedChapters} 章（配音 ${r.voicedChapters}）")
                    selectedUris.remove(item.uri.toString())
                }.onFailure { err ->
                    failCount++
                    summaryLines.add("❌ 《${item.detectedTitle}》失败：${err.message}")
                }
            }

            val summary = buildString {
                append("导入完成：成功 $okCount 项")
                if (failCount > 0) append("，失败 $failCount 项")
                append("\n\n")
                append(summaryLines.take(8).joinToString("\n"))
                if (summaryLines.size > 8) append("\n…等共 ${summaryLines.size} 项")
            }
            // Refresh shelf matches
            existingBooks = runCatching { db.bookDao().getAllBooks() }.getOrDefault(existingBooks)
            val byId = existingBooks.associateBy { it.bookId }
            candidates = candidates.map { item ->
                val match = byId[item.matchedBookId ?: item.sourceBookId]
                if (match != null) item.copy(matchedBookId = match.bookId, matchedBookTitle = match.title)
                else item
            }
            scanStatusText = "共 ${candidates.size} 项 · 书架已有 ${candidates.count { it.matchedBookId != null }} 项"
            isImporting = false
            resultMessage = summary
        }
    }

    val filteredCandidates = remember(candidates, kindFilter, searchQuery) {
        candidates.filter { c ->
            val kindOk = when (kindFilter) {
                "ABK" -> c.kind == LocalFileKind.ABK
                "TXT" -> c.kind == LocalFileKind.TXT
                else -> true
            }
            val q = searchQuery.trim()
            val queryOk = q.isEmpty() ||
                c.detectedTitle.contains(q, ignoreCase = true) ||
                c.displayName.contains(q, ignoreCase = true) ||
                c.detectedAuthor.contains(q, ignoreCase = true) ||
                c.relativePath.contains(q, ignoreCase = true)
            kindOk && queryOk
        }
    }

    val selectedList = remember(candidates, selectedUris.toMap()) {
        candidates.filter { it.error == null && selectedUris[it.uri.toString()] == true }
    }
    val newFiles = remember(filteredCandidates, targetBookId) {
        filteredCandidates.filter {
            it.error == null && (targetBookId != null || (it.matchedBookId == null && !it.isIncremental))
        }.distinctBy { if (targetBookId == null) it.sourceBookId else it.uri.toString() }
    }

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        topBar = {
            TopAppBar(
                navigationIcon = {
                    IconButton(enabled = !isImporting, onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "返回")
                    }
                },
                title = {
                    Column {
                        Text(
                            if (targetBookId != null) "扫描音频包" else "扫描书籍",
                            fontWeight = FontWeight.Bold,
                            fontSize = 18.sp,
                        )
                        Text(
                            if (targetBookId != null) "仅显示匹配本书的 ABK 书包" else "TXT 小说与 ABK 听读书包",
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                actions = {
                    if (isScanning) {
                        TextButton(onClick = { scanJob?.cancel() }) { Text("取消扫描") }
                    } else if (scanStatusText.isNotEmpty()) {
                        IconButton(enabled = !isImporting, onClick = {
                            if (scanningPhone) requestPhoneScan() else activeTreeUri?.let { startScan(it) }
                        }) { Icon(Icons.Default.Refresh, contentDescription = "重新扫描") }
                    }
                },
            )
        },
        bottomBar = {
            if (candidates.isNotEmpty() && !isScanning && !isImporting) {
                Surface(tonalElevation = 6.dp, shadowElevation = 8.dp) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .navigationBarsPadding()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            TextButton(enabled = newFiles.isNotEmpty(), onClick = {
                                newFiles.forEach { selectedUris[it.uri.toString()] = true }
                            }) {
                                Text(if (targetBookId == null) "全选新书" else "全选匹配", fontSize = 12.sp)
                            }
                            if (selectedList.isNotEmpty()) {
                                TextButton(onClick = { selectedUris.clear() }) {
                                    Text("清空", fontSize = 12.sp)
                                }
                            }
                        }
                        Button(
                            enabled = selectedList.isNotEmpty() && !isImporting,
                            onClick = { pendingImport = selectedList },
                        ) {
                            Text("导入 (${selectedList.size})")
                        }
                    }
                }
            }
        },
    ) { padding ->
        Box(modifier = Modifier.fillMaxSize().padding(padding)) {
            Column(modifier = Modifier.fillMaxSize()) {
                // Target book banner when matching for a specific book
                targetBook?.let { tb ->
                    Surface(
                        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 6.dp),
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Icon(Icons.Default.Headphones, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text(
                                "正在为《${tb.title}》查找音频包",
                                fontSize = 12.sp,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                            )
                        }
                    }
                }

                Row(
                    Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 6.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Button(
                        onClick = requestPhoneScan,
                        enabled = !isScanning && !isImporting,
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 8.dp),
                    ) {
                        Icon(Icons.Default.PhoneAndroid, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("全机扫描")
                    }
                    OutlinedButton(
                        onClick = { folderPicker.launch(activeTreeUri) },
                        enabled = !isScanning && !isImporting,
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 8.dp),
                    ) {
                        Icon(Icons.Default.FolderOpen, null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("选择文件夹")
                    }
                }
                if (scanStatusText.isNotEmpty()) {
                    val location = if (scanningPhone) "全机" else activeTreeUri?.let(::decodeTreeLabel).orEmpty()
                    Text(
                        "$location  ·  $scanStatusText",
                        modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                        fontSize = 12.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                if (isScanning) {
                    if (scanTotalCount > 0) {
                        LinearProgressIndicator(
                            progress = { (scanDoneCount.toFloat() / scanTotalCount.toFloat()).coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
                        )
                    } else {
                        LinearProgressIndicator(
                            modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
                        )
                    }
                }

                if (candidates.isNotEmpty()) {
                    // Search + kind filter chips
                    OutlinedTextField(
                        value = searchQuery,
                        onValueChange = { searchQuery = it },
                        placeholder = { Text("搜索文件名、书名或作者…", fontSize = 13.sp) },
                        leadingIcon = { Icon(Icons.Default.Search, null, modifier = Modifier.size(18.dp)) },
                        trailingIcon = {
                            if (searchQuery.isNotEmpty()) {
                                IconButton(onClick = { searchQuery = "" }) {
                                    Icon(Icons.Default.Close, contentDescription = "清空", modifier = Modifier.size(18.dp))
                                }
                            }
                        },
                        singleLine = true,
                        shape = RoundedCornerShape(999.dp),
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
                    )
                    if (targetBookId == null) FlowRow(
                        modifier = Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val abkCount = candidates.count { it.kind == LocalFileKind.ABK }
                        val txtCount = candidates.count { it.kind == LocalFileKind.TXT }
                        FilterChip(
                            selected = kindFilter == "ALL",
                            onClick = { kindFilter = "ALL" },
                            label = { Text("全部 (${candidates.size})", fontSize = 12.sp) },
                        )
                        FilterChip(
                            selected = kindFilter == "ABK",
                            onClick = { kindFilter = "ABK" },
                            label = { Text("ABK ($abkCount)", fontSize = 12.sp) },
                        )
                        FilterChip(
                            selected = kindFilter == "TXT",
                            onClick = { kindFilter = "TXT" },
                            label = { Text("TXT ($txtCount)", fontSize = 12.sp) },
                        )
                    }

                    if (filteredCandidates.isEmpty()) {
                        Text("没有符合筛选条件的书籍", modifier = Modifier.padding(16.dp))
                    }
                    LazyColumn(
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        items(filteredCandidates, key = { it.uri.toString() }) { item ->
                            val key = item.uri.toString()
                            CandidateCard(
                                candidate = item,
                                targetBookId = targetBookId,
                                selected = selectedUris[key] == true,
                                category = categoryOverrides[key] ?: item.suggestedCategory,
                                onToggleSelect = { checked ->
                                    if (item.error == null) selectedUris[key] = checked
                                },
                                onEditCategory = { categoryDialogCandidate = item },
                                onImportSingle = { pendingImport = listOf(item) },
                            )
                        }
                    }
                } else if (!isScanning && scanStatusText.isEmpty()) {
                    Column(
                        modifier = Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(28.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Spacer(Modifier.height(36.dp))
                        Icon(Icons.Default.FolderOpen, null, Modifier.size(48.dp), tint = MaterialTheme.colorScheme.primary)
                        Spacer(Modifier.height(16.dp))
                        Text("查找手机里的书", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                        Spacer(Modifier.height(10.dp))
                        Text(
                            "全机扫描会查找手机共享存储和存储卡中的书籍，自动去除重复文件。也可只扫描指定文件夹。\n\n扫描结果仅在本机显示，选中并确认后才会导入。",
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            fontSize = 14.sp, lineHeight = 22.sp,
                        )
                    }
                }
            }

            if (isImporting) {
                Dialog(onDismissRequest = {}) {
                    Card(shape = RoundedCornerShape(16.dp)) {
                        Row(modifier = Modifier.padding(20.dp), verticalAlignment = Alignment.CenterVertically) {
                            CircularProgressIndicator(modifier = Modifier.size(24.dp))
                            Spacer(Modifier.width(14.dp))
                            Text(importProgressText, fontSize = 13.sp)
                        }
                    }
                }
            }
        }
    }

    if (pendingImport.isNotEmpty()) {
        val batch = pendingImport
        val matches = batch.count { it.matchedBookId != null }
        val visibleUris = filteredCandidates.mapTo(hashSetOf()) { it.uri }
        val hidden = batch.count { it.uri !in visibleUris }
        AlertDialog(
            onDismissRequest = { pendingImport = emptyList() },
            title = { Text("确认导入 ${batch.size} 个文件？") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    batch.take(6).forEach { Text("《${it.detectedTitle}》", maxLines = 1, overflow = TextOverflow.Ellipsis) }
                    if (batch.size > 6) Text("另有 ${batch.size - 6} 个文件")
                    if (hidden > 0) Text("其中 $hidden 个不在当前筛选结果内。")
                    if (matches > 0) Text("其中 $matches 个匹配书架已有书籍，导入可能更新同一章节的内容。", color = MaterialTheme.colorScheme.primary)
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    pendingImport = emptyList()
                    importCandidates(batch)
                }) { Text("确认导入") }
            },
            dismissButton = { TextButton(onClick = { pendingImport = emptyList() }) { Text("取消") } },
        )
    }

    categoryDialogCandidate?.let { item ->
        val key = item.uri.toString()
        var customText by remember { mutableStateOf(categoryOverrides[key] ?: item.suggestedCategory) }
        val presets = remember(existingBooks) {
            (BookCategoryGuesser.presetCategories + existingBooks.map { it.category }).distinct()
        }
        AlertDialog(
            onDismissRequest = { categoryDialogCandidate = null },
            title = { Text("设置导入分类") },
            text = {
                Column {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        presets.forEach { cat ->
                            FilterChip(
                                selected = customText == cat,
                                onClick = { customText = cat },
                                label = { Text(cat, fontSize = 12.sp) },
                            )
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    OutlinedTextField(
                        value = customText,
                        onValueChange = { customText = it },
                        label = { Text("自定义分类") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    categoryOverrides[key] = customText.trim().ifBlank { "未分类" }
                    categoryDialogCandidate = null
                }) { Text("确定") }
            },
            dismissButton = {
                TextButton(onClick = { categoryDialogCandidate = null }) { Text("取消") }
            },
        )
    }

    resultMessage?.let { msg ->
        AlertDialog(
            onDismissRequest = { resultMessage = null },
            title = { Text("导入结果") },
            text = { Text(msg, fontSize = 13.sp) },
            confirmButton = {
                TextButton(onClick = { resultMessage = null }) { Text("好的") }
            },
        )
    }
}

@Composable
private fun CandidateCard(
    candidate: LocalBookCandidate,
    targetBookId: String?,
    selected: Boolean,
    category: String,
    onToggleSelect: (Boolean) -> Unit,
    onEditCategory: () -> Unit,
    onImportSingle: () -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    val isMatchTarget = targetBookId != null && candidate.matchedBookId == targetBookId
    val canMerge = candidate.matchedBookId != null && candidate.kind == LocalFileKind.ABK

    Card(
        shape = RoundedCornerShape(14.dp),
        elevation = CardDefaults.cardElevation(defaultElevation = 1.dp),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Row(verticalAlignment = Alignment.Top) {
                Checkbox(
                    checked = selected,
                    enabled = candidate.error == null,
                    onCheckedChange = onToggleSelect,
                    modifier = Modifier.size(28.dp),
                )
                Spacer(Modifier.width(6.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        SmallPill(
                            text = if (candidate.kind == LocalFileKind.ABK) "ABK" else "TXT",
                            bg = if (candidate.kind == LocalFileKind.ABK) Color(0xFF1D3B2B) else Color(0xFF2D333D),
                            fg = if (candidate.kind == LocalFileKind.ABK) Color(0xFF7BE8AC) else Color(0xFFD5DCE6),
                        )
                        when {
                            candidate.error != null -> SmallPill("解析失败", Color(0xFF4A2020), Color(0xFFFF9A9A))
                            isMatchTarget -> SmallPill("匹配当前书", Color(0xFF1D3B56), Color(0xFF8CC8FF))
                            candidate.matchedBookId != null -> SmallPill("书架已有", Color(0xFF3E3520), Color(0xFFFFD67E))
                            else -> SmallPill("新书籍", Color(0xFF273447), Color(0xFFB5D2FF))
                        }
                        if (candidate.error == null) {
                            Box(
                                modifier = Modifier
                                    .clip(RoundedCornerShape(999.dp))
                                    .background(MaterialTheme.colorScheme.secondaryContainer)
                                    .clickable(onClick = onEditCategory)
                                    .padding(horizontal = 7.dp, vertical = 2.dp),
                            ) {
                                Text("分类: $category", fontSize = 10.sp, color = MaterialTheme.colorScheme.onSecondaryContainer)
                            }
                        }
                    }

                    Spacer(Modifier.height(4.dp))
                    Text(
                        candidate.detectedTitle,
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (candidate.error != null) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 4.dp)) {
                            Icon(Icons.Default.ErrorOutline, null, tint = MaterialTheme.colorScheme.error, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(4.dp))
                            Text(candidate.error, fontSize = 12.sp, color = MaterialTheme.colorScheme.error)
                        }
                    } else {
                        val metaParts = buildList {
                            if (candidate.detectedAuthor.isNotBlank()) add(candidate.detectedAuthor)
                            if (candidate.previewOnly) add("导入后统计章节") else add("${candidate.chapterCount} 章")
                            if (candidate.isIncremental) add("增量包")
                            if (candidate.voicedChapterCount > 0) add("含配音 ${candidate.voicedChapterCount} 章")
                            if (candidate.wordCount > 0) add(formatWordCount(candidate.wordCount))
                            if (candidate.durationMs > 0L) add(formatDurationMinutes(candidate.durationMs))
                            add(candidate.detectedEncoding)
                            add(formatFileSize(candidate.sizeBytes))
                        }
                        Text(
                            metaParts.joinToString(" · "),
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            lineHeight = 16.sp,
                        )
                        if (candidate.matchedBookTitle != null) {
                            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 2.dp)) {
                                Icon(Icons.Default.CheckCircle, null, tint = Color(0xFF2FA86B), modifier = Modifier.size(13.dp))
                                Spacer(Modifier.width(4.dp))
                                Text(
                                    if (canMerge) "可合并增量更新至《${candidate.matchedBookTitle}》"
                                    else "对应书架：《${candidate.matchedBookTitle}》",
                                    fontSize = 11.sp,
                                    color = Color(0xFF2FA86B),
                                )
                            }
                        }
                    }
                }
            }

            if (candidate.error == null) {
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    TextButton(
                        onClick = { expanded = !expanded },
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp),
                    ) {
                        Icon(
                            if (expanded) Icons.Default.ExpandLess else Icons.Default.ExpandMore,
                            null,
                            modifier = Modifier.size(16.dp),
                        )
                        Text(if (expanded) "收起详情" else "预览与路径", fontSize = 12.sp)
                    }
                    Button(
                        onClick = onImportSingle,
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 4.dp),
                    ) {
                        Text(if (canMerge || isMatchTarget) "合并导入" else "导入", fontSize = 12.sp)
                    }
                }

                if (expanded) {
                    HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                    Text(
                        "路径：${candidate.relativePath}",
                        fontSize = 11.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (candidate.detectedDescription.isNotBlank()) {
                        Spacer(Modifier.height(4.dp))
                        Text(
                            "简介：${candidate.detectedDescription.take(120)}",
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 3,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    if (candidate.sampleChapters.isNotEmpty()) {
                        Spacer(Modifier.height(4.dp))
                        candidate.sampleChapters.forEach { title ->
                            Text("· $title", fontSize = 11.sp, color = MaterialTheme.colorScheme.onSurface)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SmallPill(text: String, bg: Color, fg: Color) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(999.dp))
            .background(bg)
            .padding(horizontal = 7.dp, vertical = 2.dp)
    ) {
        Text(text, fontSize = 10.sp, color = fg, fontWeight = FontWeight.SemiBold)
    }
}

private fun decodeTreeLabel(uri: Uri): String {
    val raw = uri.lastPathSegment ?: return uri.toString()
    return raw.substringAfter(':', raw)
}

private fun formatFileSize(bytes: Long): String = when {
    bytes <= 0L -> "未知大小"
    bytes < 1024L -> "${bytes}B"
    bytes < 1024L * 1024L -> "%.1fKB".format(bytes / 1024.0)
    else -> "%.1fMB".format(bytes / (1024.0 * 1024.0))
}

private fun formatWordCount(words: Int): String =
    if (words >= 10000) "%.1f万字".format(words / 10000.0) else "${words}字"

private fun formatDurationMinutes(ms: Long): String {
    val min = (ms / 60000L).coerceAtLeast(1L)
    return if (min >= 60L) "${min / 60}小时${min % 60}分" else "${min}分钟"
}
