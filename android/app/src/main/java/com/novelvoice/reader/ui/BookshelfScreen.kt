package com.novelvoice.reader.ui

import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.MenuBook
import androidx.compose.material.icons.automirrored.filled.FormatListBulleted
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Headphones
import androidx.compose.material.icons.automirrored.filled.Label
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.automirrored.filled.Sort
import androidx.compose.material.icons.filled.Sync
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExtendedFloatingActionButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.novelvoice.reader.data.AppDatabase
import com.novelvoice.reader.data.BookCategoryGuesser
import com.novelvoice.reader.data.BookEntity
import com.novelvoice.reader.data.BookStats

private enum class BookshelfSort(val label: String) {
    RECENT("最近阅读"),
    TITLE("按书名"),
    PROGRESS("阅读进度"),
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun BookshelfScreen(
    db: AppDatabase,
    isBusy: Boolean,
    statusMessage: String?,
    onOpenBook: (BookEntity) -> Unit,
    onImportNewFile: () -> Unit,
    onImportAudioPackForBook: (BookEntity) -> Unit,
    onOpenLocalScan: () -> Unit,
    onOpenLocalScanForBook: (BookEntity) -> Unit,
    onUpdateBookCategory: (BookEntity, String) -> Unit,
    onOpenLanSync: () -> Unit,
    onDeleteBook: (BookEntity) -> Unit,
    onDismissStatus: () -> Unit,
) {
    val books by remember(db) { db.bookDao().observeBooks() }.collectAsState(initial = emptyList())
    val allStats by remember(db) { db.chapterDao().observeAllBookStats() }.collectAsState(initial = emptyList())
    val statsMap = remember(allStats) { allStats.associateBy { it.bookId } }

    var searchQuery by remember { mutableStateOf("") }
    var selectedFilter by remember { mutableStateOf("全部") }
    var sortMode by remember { mutableStateOf(BookshelfSort.RECENT) }
    var sortMenuOpen by remember { mutableStateOf(false) }

    var confirmDelete by remember { mutableStateOf<BookEntity?>(null) }
    var repairTarget by remember { mutableStateOf<BookEntity?>(null) }
    var categoryEditTarget by remember { mutableStateOf<BookEntity?>(null) }

    val customCategories = remember(books) {
        books.map { it.category.ifBlank { "未分类" } }
            .distinct()
            .sortedWith(compareBy<String> { if (it == "未分类") 1 else 0 }.thenBy { it })
    }

    val filterChips = remember(customCategories) {
        listOf("全部", "有声书", "纯文字") + customCategories
    }

    val displayedBooks = remember(books, statsMap, searchQuery, selectedFilter, sortMode) {
        val q = searchQuery.trim()
        val filtered = books.filter { book ->
            val st = statsMap[book.bookId]
            val voiced = st?.voicedCount ?: 0
            val catOk = when (selectedFilter) {
                "全部" -> true
                "有声书" -> voiced > 0
                "纯文字" -> voiced == 0
                else -> book.category.ifBlank { "未分类" } == selectedFilter
            }
            val queryOk = q.isEmpty() ||
                book.title.contains(q, ignoreCase = true) ||
                book.author.contains(q, ignoreCase = true) ||
                book.category.contains(q, ignoreCase = true) ||
                book.description.contains(q, ignoreCase = true)
            catOk && queryOk
        }
        when (sortMode) {
            BookshelfSort.RECENT -> filtered.sortedByDescending { it.updatedAt }
            BookshelfSort.TITLE -> filtered.sortedBy { it.title.lowercase() }
            BookshelfSort.PROGRESS -> filtered.sortedByDescending { b ->
                val r = statsMap[b.bookId]?.readCount ?: 0
                if (b.totalChapters > 0) r.toFloat() / b.totalChapters.toFloat() else 0f
            }
        }
    }

    Scaffold(
        modifier = Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding(),
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("NovelVoice 听读", fontWeight = FontWeight.Bold, fontSize = 20.sp)
                        Text(
                            "离线多角色有声书 · 覆盖翻页 · 护眼精读",
                            fontSize = 11.sp,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                actions = {
                    TextButton(onClick = onOpenLocalScan) {
                        Text("扫描书籍", fontSize = 14.sp)
                    }
                    IconButton(onClick = onOpenLanSync) {
                        Icon(Icons.Default.Sync, contentDescription = "局域网同步")
                    }
                },
            )
        },
        floatingActionButton = {
            ExtendedFloatingActionButton(
                onClick = onImportNewFile,
                icon = { Icon(Icons.Default.Add, contentDescription = null) },
                text = { Text("导入书包/TXT") },
            )
        },
    ) { padding ->
        Box(modifier = Modifier.fillMaxSize().padding(padding)) {
            if (books.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize().padding(32.dp),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Icon(
                        Icons.AutoMirrored.Filled.MenuBook,
                        contentDescription = null,
                        modifier = Modifier.size(64.dp),
                        tint = MaterialTheme.colorScheme.primary.copy(alpha = 0.6f),
                    )
                    Spacer(Modifier.height(16.dp))
                    Text("书架还是空的", fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
                    Spacer(Modifier.height(8.dp))
                    Text(
                        "扫描手机里的 TXT 小说和 ABK 听读书包，选好后添加到书架。也可以从电脑同步。",
                        fontSize = 14.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(20.dp))
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        TextButton(onClick = onOpenLocalScan) { Text("扫描手机书籍") }
                        TextButton(onClick = onImportNewFile) { Text("选择单个文件") }
                        TextButton(onClick = onOpenLanSync) { Text("局域网从电脑同步") }
                    }
                }
            } else {
                Column(modifier = Modifier.fillMaxSize()) {
                    // Search bar + sort menu
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 16.dp, end = 8.dp, top = 4.dp, bottom = 2.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OutlinedTextField(
                            value = searchQuery,
                            onValueChange = { searchQuery = it },
                            placeholder = { Text("搜索书名、作者或分类…", fontSize = 13.sp) },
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
                            modifier = Modifier.weight(1f),
                        )
                        Box {
                            IconButton(onClick = { sortMenuOpen = true }) {
                                Icon(Icons.AutoMirrored.Filled.Sort, contentDescription = "排序")
                            }
                            DropdownMenu(expanded = sortMenuOpen, onDismissRequest = { sortMenuOpen = false }) {
                                BookshelfSort.entries.forEach { sm ->
                                    DropdownMenuItem(
                                        text = {
                                            Text(
                                                if (sortMode == sm) "✓ ${sm.label}" else sm.label,
                                                fontWeight = if (sortMode == sm) FontWeight.SemiBold else FontWeight.Normal,
                                            )
                                        },
                                        onClick = {
                                            sortMode = sm
                                            sortMenuOpen = false
                                        },
                                    )
                                }
                            }
                        }
                    }

                    // Category & type filter row
                    LazyRow(
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        items(filterChips, key = { it }) { chip ->
                            FilterChip(
                                selected = selectedFilter == chip,
                                onClick = { selectedFilter = chip },
                                label = { Text(chip, fontSize = 12.sp) },
                            )
                        }
                    }

                    if (displayedBooks.isEmpty()) {
                        Box(modifier = Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Text("没有找到匹配的书籍", fontSize = 14.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                TextButton(onClick = { searchQuery = ""; selectedFilter = "全部" }) {
                                    Text("重置筛选")
                                }
                            }
                        }
                    } else {
                        LazyColumn(
                            modifier = Modifier.weight(1f),
                            contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 6.dp, bottom = 92.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                        ) {
                            items(displayedBooks, key = { it.bookId }) { book ->
                                val st: BookStats? = statsMap[book.bookId]
                                BookCard(
                                    book = book,
                                    voicedCount = st?.voicedCount ?: 0,
                                    readCount = st?.readCount ?: 0,
                                    onOpen = { onOpenBook(book) },
                                    onLongPressCategory = { categoryEditTarget = book },
                                    onRepair = { repairTarget = book },
                                    onScanAudioForBook = { onOpenLocalScanForBook(book) },
                                    onImportAudio = { onImportAudioPackForBook(book) },
                                    onDelete = { confirmDelete = book },
                                )
                            }
                        }
                    }
                }
            }

            if (isBusy) {
                Box(
                    modifier = Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.45f)),
                    contentAlignment = Alignment.Center,
                ) {
                    Card(shape = RoundedCornerShape(16.dp)) {
                        Row(
                            modifier = Modifier.padding(20.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            CircularProgressIndicator(modifier = Modifier.size(24.dp))
                            Spacer(Modifier.width(14.dp))
                            Text(statusMessage ?: "正在导入书包…")
                        }
                    }
                }
            }
        }
    }

    if (!isBusy && statusMessage != null) {
        AlertDialog(
            onDismissRequest = onDismissStatus,
            title = { Text("提示") },
            text = { Text(statusMessage) },
            confirmButton = {
                TextButton(onClick = onDismissStatus) { Text("好的") }
            },
        )
    }

    repairTarget?.let { target ->
        ChapterRepairDialog(target, db, onDismiss = { repairTarget = null }, onOpen = onOpenBook)
    }

    categoryEditTarget?.let { target ->
        var draftCategory by remember(target.bookId) { mutableStateOf(target.category.ifBlank { "未分类" }) }
        val allCategoryChoices = remember(customCategories) {
            (BookCategoryGuesser.presetCategories + customCategories).distinct()
        }
        AlertDialog(
            onDismissRequest = { categoryEditTarget = null },
            title = { Text("设置《${target.title}》分类", fontSize = 17.sp) },
            text = {
                Column {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        allCategoryChoices.forEach { cat ->
                            FilterChip(
                                selected = draftCategory == cat,
                                onClick = { draftCategory = cat },
                                label = { Text(cat, fontSize = 12.sp) },
                            )
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    OutlinedTextField(
                        value = draftCategory,
                        onValueChange = { draftCategory = it },
                        label = { Text("自定义分类名") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            },
            confirmButton = {
                TextButton(onClick = {
                    val finalCat = draftCategory.trim().ifBlank { "未分类" }
                    onUpdateBookCategory(target, finalCat)
                    categoryEditTarget = null
                }) { Text("保存") }
            },
            dismissButton = {
                TextButton(onClick = { categoryEditTarget = null }) { Text("取消") }
            },
        )
    }

    confirmDelete?.let { target ->
        AlertDialog(
            onDismissRequest = { confirmDelete = null },
            title = { Text("删除书籍") },
            text = { Text("确定要从书架删除《${target.title}》及其本地音频吗？") },
            confirmButton = {
                TextButton(onClick = {
                    onDeleteBook(target)
                    confirmDelete = null
                }) { Text("删除", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = {
                TextButton(onClick = { confirmDelete = null }) { Text("取消") }
            },
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun BookCard(
    book: BookEntity,
    voicedCount: Int,
    readCount: Int,
    onOpen: () -> Unit,
    onLongPressCategory: () -> Unit,
    onRepair: () -> Unit,
    onScanAudioForBook: () -> Unit,
    onImportAudio: () -> Unit,
    onDelete: () -> Unit,
) {
    var menuExpanded by remember { mutableStateOf(false) }
    val progress = if (book.totalChapters > 0) (readCount.toFloat() / book.totalChapters.toFloat()).coerceIn(0f, 1f) else 0f
    val catLabel = book.category.ifBlank { "未分类" }

    Card(
        modifier = Modifier
            .fillMaxWidth()
            .combinedClickable(
                onClick = onOpen,
                onLongClick = onLongPressCategory,
            ),
        shape = RoundedCornerShape(14.dp),
        elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
    ) {
        Row(
            modifier = Modifier.padding(14.dp).fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(
                modifier = Modifier
                    .size(58.dp, 78.dp)
                    .clip(RoundedCornerShape(8.dp))
                    .background(
                        Brush.verticalGradient(
                            if (voicedCount > 0) listOf(Color(0xFF1F3656), Color(0xFF142136))
                            else listOf(Color(0xFF343B48), Color(0xFF21262E))
                        )
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        book.title.take(1).ifBlank { "书" },
                        color = Color(0xFFF0F4FA),
                        fontWeight = FontWeight.Bold,
                        fontSize = 22.sp,
                    )
                    if (voicedCount > 0) {
                        Spacer(Modifier.height(2.dp))
                        Icon(
                            Icons.Default.Headphones,
                            contentDescription = null,
                            tint = Color(0xFF7BE8AC),
                            modifier = Modifier.size(14.dp),
                        )
                    }
                }
            }
            Spacer(Modifier.width(14.dp))
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    book.title,
                    fontWeight = FontWeight.Bold,
                    fontSize = 16.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                if (book.author.isNotBlank()) {
                    Text(
                        book.author,
                        fontSize = 13.sp,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Spacer(Modifier.height(6.dp))
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .background(if (voicedCount > 0) Color(0xFF1D3B2B) else Color(0xFF2D333D))
                            .padding(horizontal = 8.dp, vertical = 2.dp)
                    ) {
                        Text(
                            if (voicedCount > 0) "🎧 有声 $voicedCount/${book.totalChapters}"
                            else "📖 纯文字 ${book.totalChapters}章",
                            fontSize = 10.sp,
                            color = if (voicedCount > 0) Color(0xFF7BE8AC) else Color(0xFFB5BDC9),
                        )
                    }
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .background(MaterialTheme.colorScheme.secondaryContainer)
                            .clickable(onClick = onLongPressCategory)
                            .padding(horizontal = 7.dp, vertical = 2.dp)
                    ) {
                        Text(
                            catLabel,
                            fontSize = 10.sp,
                            color = MaterialTheme.colorScheme.onSecondaryContainer,
                        )
                    }
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    "已读 $readCount 章 · 上次看到第 ${book.lastChapterId} 章",
                    fontSize = 11.sp,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(5.dp))
                LinearProgressIndicator(
                    progress = { progress },
                    modifier = Modifier.fillMaxWidth().height(3.dp).clip(RoundedCornerShape(999.dp)),
                )
            }
            Box {
                IconButton(onClick = { menuExpanded = true }) {
                    Icon(Icons.Default.MoreVert, contentDescription = "更多操作")
                }
                DropdownMenu(expanded = menuExpanded, onDismissRequest = { menuExpanded = false }) {
                    DropdownMenuItem(
                        text = { Text("设置分类") },
                        leadingIcon = { Icon(Icons.AutoMirrored.Filled.Label, null) },
                        onClick = {
                            menuExpanded = false
                            onLongPressCategory()
                        },
                    )
                    DropdownMenuItem(
                        text = { Text("重新分章") },
                        leadingIcon = { Icon(Icons.AutoMirrored.Filled.FormatListBulleted, null) },
                        onClick = {
                            menuExpanded = false
                            onRepair()
                        },
                    )
                    DropdownMenuItem(
                        text = { Text("扫描本地音频包") },
                        leadingIcon = { Icon(Icons.Default.FolderOpen, null) },
                        onClick = {
                            menuExpanded = false
                            onScanAudioForBook()
                        },
                    )
                    DropdownMenuItem(
                        text = { Text("选择单个音频包 (.abk)") },
                        leadingIcon = { Icon(Icons.Default.Headphones, null) },
                        onClick = {
                            menuExpanded = false
                            onImportAudio()
                        },
                    )
                    DropdownMenuItem(
                        text = { Text("删除书籍") },
                        leadingIcon = { Icon(Icons.Default.Delete, null) },
                        onClick = {
                            menuExpanded = false
                            onDelete()
                        },
                    )
                }
            }
        }
    }
}
