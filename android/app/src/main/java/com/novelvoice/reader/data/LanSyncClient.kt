package com.novelvoice.reader.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.InputStream
import java.util.concurrent.TimeUnit

class LanSyncClient {
    private val json = Json { ignoreUnknownKeys = true }
    private val client = OkHttpClient.Builder()
        .connectTimeout(6, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .build()

    private fun normalizeUrl(baseUrl: String): String {
        var u = baseUrl.trim().trimEnd('/')
        if (!u.startsWith("http://") && !u.startsWith("https://")) {
            u = "http://$u"
        }
        return u
    }

    suspend fun ping(baseUrl: String): SyncPingResponse = withContext(Dispatchers.IO) {
        val req = Request.Builder().url("${normalizeUrl(baseUrl)}/api/sync/ping").build()
        client.newCall(req).execute().use { resp ->
            check(resp.isSuccessful) { "连接失败: HTTP ${resp.code}" }
            json.decodeFromString(resp.body?.string() ?: error("空响应"))
        }
    }

    suspend fun fetchBooks(baseUrl: String): List<SyncBookItem> = withContext(Dispatchers.IO) {
        val req = Request.Builder().url("${normalizeUrl(baseUrl)}/api/sync/books").build()
        client.newCall(req).execute().use { resp ->
            check(resp.isSuccessful) { "获取书库失败: HTTP ${resp.code}" }
            json.decodeFromString(resp.body?.string() ?: "[]")
        }
    }

    suspend fun downloadAndImport(
        baseUrl: String,
        bookId: String,
        chapterIds: List<Int>?,
        includeTextOnly: Boolean,
        importer: AbkImporter,
        targetBookId: String? = null,
    ): ImportResult = withContext(Dispatchers.IO) {
        val base = normalizeUrl(baseUrl)
        val chParam = if (!chapterIds.isNullOrEmpty()) "chapters=${chapterIds.joinToString(",")}&" else ""
        val url = "$base/api/sync/books/$bookId/abk?${chParam}include_text_only=$includeTextOnly"
        val req = Request.Builder().url(url).build()
        client.newCall(req).execute().use { resp ->
            check(resp.isSuccessful) { "下载书包失败: HTTP ${resp.code}" }
            val stream: InputStream = resp.body?.byteStream() ?: error("响应流为空")
            importer.importAbk(stream, targetBookId = targetBookId)
        }
    }
}
