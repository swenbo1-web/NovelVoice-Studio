package com.novelvoice.reader.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import com.novelvoice.reader.data.PhoneBookScanner

/** Only a press on the device scan action can open the permission request. */
@Composable
internal fun rememberPhoneScanLauncher(
    onGranted: () -> Unit,
    onUnavailable: (String) -> Unit,
): () -> Unit {
    val context = LocalContext.current
    var explain by rememberSaveable { mutableStateOf(false) }
    val denied = "未开启全机扫描权限，仍可选择文件夹扫描"
    val legacy = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) onGranted() else onUnavailable(denied)
    }
    val settings = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        // The Settings activity may report RESULT_CANCELED even when access was granted.
        if (PhoneBookScanner.hasAccess(context)) onGranted() else onUnavailable(denied)
    }

    if (explain) {
        val modern = Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
        AlertDialog(
            onDismissRequest = { explain = false },
            title = { Text("允许扫描手机书籍？") },
            text = {
                val permission = if (modern) "「管理所有文件」" else "读取存储空间"
                Text("全机扫描需要${permission}权限，用于在手机和存储卡的共享目录中查找 TXT 小说与 ABK 书包。扫描只在本机读取，不上传、不改动原文件。确认导入后才会添加到书架。\n\n也可以取消后选择单个文件夹。")
            },
            confirmButton = {
                TextButton(onClick = {
                    explain = false
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        val app = Intent(
                            Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                            Uri.fromParts("package", context.packageName, null),
                        )
                        runCatching { settings.launch(app) }.recoverCatching {
                            settings.launch(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
                        }.onFailure { onUnavailable("系统没有提供授权入口，请使用选择文件夹") }
                    } else {
                        legacy.launch(Manifest.permission.READ_EXTERNAL_STORAGE)
                    }
                }) { Text(if (modern) "前往设置" else "继续授权") }
            },
            dismissButton = { TextButton(onClick = { explain = false }) { Text("取消") } },
        )
    }
    return {
        if (PhoneBookScanner.hasAccess(context)) onGranted() else explain = true
    }
}
