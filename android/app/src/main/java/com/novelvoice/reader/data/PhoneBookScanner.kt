package com.novelvoice.reader.data

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.storage.StorageManager
import androidx.core.content.ContextCompat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.attribute.BasicFileAttributes
import java.security.MessageDigest
import java.util.ArrayDeque

internal data class StorageRoot(val directory: File, val label: String)
internal data class PhoneScanResult(
    val documents: List<ScannedDocument>,
    val duplicateCount: Int,
    val unreadableCount: Int,
)

internal object PhoneBookScanner {
    fun hasAccess(context: Context): Boolean =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val volume = context.applicationContext.getSystemService(StorageManager::class.java)
                .storageVolumes.firstOrNull { it.isPrimary }?.directory
            if (volume != null) Environment.isExternalStorageManager(volume)
            else runCatching { Environment.isExternalStorageManager() }.getOrDefault(false)
        }
        else ContextCompat.checkSelfPermission(context, Manifest.permission.READ_EXTERNAL_STORAGE) ==
            PackageManager.PERMISSION_GRANTED

    @Suppress("DEPRECATION")
    private fun sharedRoots(context: Context): List<StorageRoot> {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val manager = context.applicationContext.getSystemService(StorageManager::class.java)
            return manager.storageVolumes.mapNotNull { volume ->
                if (volume.state != Environment.MEDIA_MOUNTED && volume.state != Environment.MEDIA_MOUNTED_READ_ONLY) {
                    return@mapNotNull null
                }
                volume.directory?.let { StorageRoot(it, volume.getDescription(context)) }
            }
        }
        val primary = Environment.getExternalStorageDirectory()
        // Before API 30 a volume exposes no directory accessor. Each mounted
        // volume has a corresponding Android/data/<package>/files directory.
        val secondary = context.getExternalFilesDirs(null).mapNotNull { files ->
            val android = files?.parentFile?.parentFile?.parentFile
            if (android?.name == "Android") android.parentFile else null
        }
        return (listOf(primary) + secondary).distinct().map {
            StorageRoot(it, if (it == primary) "手机存储" else "存储卡 ${it.name}")
        }
    }

    suspend fun scan(
        context: Context,
        audioOnly: Boolean,
        onProgress: suspend (directories: Int, books: Int) -> Unit,
    ): PhoneScanResult = withContext(Dispatchers.IO) {
        check(hasAccess(context)) { "未获得全机扫描权限，可改用选择文件夹" }
        val roots = sharedRoots(context)
        check(roots.isNotEmpty()) { "没有找到已挂载的存储空间" }
        discover(roots, audioOnly, onProgress)
    }

    // Iterative walk so a deeply nested book does not require a recursion limit.
    internal suspend fun discover(
        roots: List<StorageRoot>,
        audioOnly: Boolean = false,
        onProgress: suspend (Int, Int) -> Unit = { _, _ -> },
    ): PhoneScanResult {
        val work = ArrayDeque<StorageRoot>()
        val seen = hashSetOf<String>()
        val found = mutableListOf<ScannedDocument>()
        var unreadable = 0
        val job = currentCoroutineContext()
        roots.forEach { root ->
            try {
                work.add(root.copy(directory = root.directory.canonicalFile))
            } catch (_: IOException) {
                unreadable++
            }
        }
        while (work.isNotEmpty()) {
            job.ensureActive()
            val (folder, path) = work.removeFirst()
            if (!seen.add(folder.path)) continue
            if (seen.size % 64 == 1) onProgress(seen.size, found.size)
            val entries = try { folder.listFiles() } catch (_: SecurityException) { null }
            if (entries == null) {
                unreadable++
                continue
            }
            for (file in entries) {
                job.ensureActive()
                val name = file.name
                if (name.startsWith(".")) continue
                if (folder.name.equals("Android", true) && (name.equals("data", true) || name.equals("obb", true))) continue
                try {
                    val attrs = Files.readAttributes(file.toPath(), BasicFileAttributes::class.java, LinkOption.NOFOLLOW_LINKS)
                    if (attrs.isDirectory) {
                        work.add(StorageRoot(file, "$path/$name"))
                        continue
                    }
                    val kind = LocalFileKind.fromName(name) ?: continue
                    if (audioOnly && kind != LocalFileKind.ABK) continue
                    if (!attrs.isRegularFile || !file.canRead()) {
                        unreadable++
                        continue
                    }
                    val size = attrs.size()
                    if (size == 0L) continue
                    found.add(ScannedDocument(Uri.fromFile(file), name, "$path/$name", size, kind))
                } catch (_: IOException) {
                    unreadable++
                } catch (_: SecurityException) {
                    unreadable++
                }
            }
        }

        // Only read full bytes to disambiguate equal-sized files of the same
        // format. A full book and an incremental pack can share the same title.
        val sizes = found.groupingBy { it.kind to it.sizeBytes }.eachCount()
        val fingerprints = hashSetOf<Pair<LocalFileKind, List<Byte>>>()
        val unique = found.sortedBy { it.relativePath }.filter { doc ->
            job.ensureActive()
            if (sizes[doc.kind to doc.sizeBytes] == 1) return@filter true
            try {
                val digest = MessageDigest.getInstance("SHA-256")
                File(requireNotNull(doc.uri.path)).inputStream().use { stream ->
                    val buffer = ByteArray(64 * 1024)
                    while (true) {
                        job.ensureActive()
                        val n = stream.read(buffer)
                        if (n < 0) break
                        digest.update(buffer, 0, n)
                    }
                }
                fingerprints.add(doc.kind to digest.digest().toList())
            } catch (_: IOException) {
                true // Analysis will report the unreadable file separately.
            } catch (_: SecurityException) {
                true
            }
        }
        return PhoneScanResult(unique, found.size - unique.size, unreadable)
    }
}
