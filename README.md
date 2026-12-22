# NovelVoice Studio

**完全离线 · 长篇小说多角色有声书生产工作台 + Android 同步跟读听书 App**

一套专为单卡消费级显卡（实测 **RTX 3060 12 GB**）打造的本地大模型 + 离线语音大模型端到端有声书工作流：从 TXT / EPUB 小说导入、场景优先多角色剧本标注、声纹防撞音角色捏声、纯净原声情感合成，到带毫秒级逐句高亮时间轴的 `.abk` 离线书包与 Android 局域网同步听读。

---

## 核心特性

### 1. PC 端生产流水线 (`studio/`)
- **场景优先（`SC|` → `NC|` → `S|`）剧本标注导演**：基于 **Qwen4-35B-A3B-Unbound（Strata）** 与确定性引号预切分，先划分戏剧场景，再结合人物关系与潜台词标注说话人及情绪，保证 **100% 原文零丢失**（`coverage = 1.0000`）。
- **零显存 SQLite 跨章角色记忆 + 防撞音铁律**：跨章自动维护最多 60 名活跃角色与上章衔接上下文，结合 **CPU CAMPPlus 192 维声纹余弦校验**，彻底避免旁白与主角、同性别配角之间“撞音”。
- **纯原声 + 分轴收放单主轴情绪控制**：基于 **IndexTTS-2.5 BF16**，默认关闭外部混音与 `0.6B` 小模型误判，按最终生效值（post-bias）对 15 档无冲突情绪做分轴标定（日常对白 `0.26–0.33` 鲜活有戏，爆发冲突高敏轴硬限幅 `<= 0.35–0.37` 防偏尖，旁白 85%+ 零向量沉稳打底），配合**句内收放起伏**（短促 `！？` 峰值 `×1.18`、长句回落 `×0.88`）、语速微联动、`env_config.json` 全局 `emo_gain` 旋钮，并自动修复 `IndexTTS-2.5` 上游 `！`（`token_id=0`）静默吞字缺陷。
- **语义断句无缝长对白 + 源头去吸气 (`studio/voice_cleaner.py`)**：捏音色阶段自动静音参考音频句间棚录重吸气（不伤人声、保留 100% 音色）；合成阶段对对白按 `！？…` 独立语义拆块并精准匹配停顿（逗号 `105ms` / 句号 `230ms` / 感叹 `260ms` / 问号 `300ms` / 省略号 `400ms`），彻底消除 120+ 字长对白句中“翻页式断档”，同时对输出孤立长吸气做轻柔衰减。
- **三层确定性多音字 & 专有名词防线 (`studio/pronunciation.py`)**：永久禁用大模型幻觉注音，采用“本书专属词典 `pronunciation.json` → 内置 260+ 现代小说精选词库 → 离线 `jieba + pypinyin` 高危次读音精准消歧（含小说防误伤白名单）”三层架构，纯 CPU `<0.5ms/句`，自动注入 IndexTTS-2.5 原生 `<字|PINYIN>` 标签，配合均衡解码参数（`temperature=0.66, top_p=0.76, top_k=25, repetition_penalty=8.0, num_beams=3`）兼顾准确吐字与灵动语调。
- **高保真后处理与场景呼吸感**：FFmpeg Kaiser Sinc 抗混叠重采样（24 kHz 单声道）、语义停顿（同人 `150ms` / 换人 `300ms` / 换段 `550ms` / **换场景 `1100ms`**）、EBU R128 `-16 LUFS` 响度归一、AAC `96 kbps` 封装与精确到毫秒的时间轴 `ch_XXXX.json`。
- **零音质损失 Tier 1–3 推理加速引擎 (`studio/itts_accel.py`)**：非侵入式挂载于 IndexTTS-2.5（**零修改上游仓库**），完整保留 `num_beams=3`、`diffusion_steps=25` 与 `BigVGAN` 纯 FP32：
  - **GPT-2**：24 层原生 `CUDAGraph` 分档静态图池（`256/512` 零额外显存、浮点 SDPA 掩码、`kv_cap=512` 动态溢出保底）+ `B=8` + 12 章滑动窗口合批 + 跨角色尾桶合批；
  - **S2Mel CFM**：`CAMPPlus` 声纹保留完整原始干音，仅对 `S2Mel ref_mel` 在内存压缩长静音并按句边界截取干净 `7.5s` 提示段 + 折叠 19 层 `weight_norm` + 1D 浮点广播 SDPA 掩码 + 25 步循环外静态投影提炼 + 跨角色同定长 `CFM<=4` 微批持久化 `torch.compile`；
  - **BigVGAN & 封装**：纯 FP32 `B=1` 持久化 `torch.compile` 算子融合 + 后台异步 CPU FFmpeg 封装。
  - 在 RTX 3060 12 GB 上将稳态 RTF 从基线 `1.39` 压至 **`0.22–0.29`（满桶 `B=8` 达 `0.22–0.26`，累计提速 4.8×–6.3×）**，峰值显存仅 **`~7.7–8.8 GB`**。
- **企业级断点续传 & 严格质检**：全链路单句 SHA1 输入哈希缓存、逐句实时落盘提交、每章完成后即时封装、任意时刻安全暂停释放显存；严格语速/静音质检，异常单句标记 `needs_review` 绝不静默放行。
- **Web 工作台 & 全局跨书音色库**：内置 FastAPI + 单页 Web UI（`http://127.0.0.1:7860`），支持 3 选 1 抽卡试听、真人干音上传入库（自动归一化 24 kHz 单声道 WAV）、单句剧本精修与重录、结构化性能指标留档。

### 2. Android 端跟读听书 App (`android/`)
- **Jetpack Compose + Material 3 + Media3 ExoPlayer + Room DB**，纯离线运行。
- **深色高亮逐句跟随**、点句定位听读、护眼模式、底部抽屉目录、翻页/滚动切换、书签与已读状态区分、后台播放与锁屏控制。
- 支持 **`.abk` 离线书包导入**（支持全本及增量章节音频包）与 **局域网直连 PC 工作台一键同步**。

---

## 系统架构（单卡串行独占显存）

```mermaid
flowchart LR
    A["TXT / EPUB 小说<br/>自动识别 GB18030/UTF-8"] --> B["Stage 1: 剧本解析<br/>Strata · Qwen4-35B-A3B<br/>SC场景 + NC角色 + S情绪"]
    B -->|"释放显存"| C["Stage 2: 角色捏音色<br/>Qwen3-TTS-1.7B-VoiceDesign<br/>+ CPU CAMPPlus 防撞音"]
    C -->|"释放显存"| D["Stage 3: 离线语音合成<br/>IndexTTS-2.5 BF16<br/>+ pronunciation.py 多音字保护"]
    D --> E["Stage 4: CPU 后处理封装<br/>Kaiser重采样 + 1100ms转场停顿<br/>-16 LUFS AAC + 时间轴JSON"]
    E --> F[".abk 离线书包 / LAN 同步<br/>Android 跟读听书 App"]
```

---

## 硬件建议与实测基准

| 组件 | 实测配置（已验证） |
| :--- | :--- |
| CPU / 内存 | Intel Core i7-10700 (8C/16T) · 32 GB RAM |
| GPU | NVIDIA GeForce RTX 3060 12 GB (`sm_86`, CUDA 12.8+) |
| 存储 | NVMe SSD（存放模型权重、缓存与中间 WAV） |
| **剧本解析速度** | **~16–28 秒 / 章**（`coverage = 1.0000`, `0` 回退） |
| **语音合成速度** | **零损 Tier 1–3 (`CUDAGraph B=8` + S2Mel 7.5s 去静音/常量提炼/编译 + BigVGAN FP32 编译)：稳态 RTF `0.22–0.29`（满桶 `0.22–0.26`，提速 4.8×–6.3×）**，峰值显存 **`~7.7–8.8 GB`**（基线为 `1.39`） |
| **捏音色显存** | 峰值 **~4.7 GB**（CAMPPlus 声纹校验纯 CPU 0 显存） |

---

## 快速开始（Windows）

### 1. 准备前置工具
确保系统已安装：
- [Git](https://git-scm.com/)
- [uv](https://docs.astral.sh/uv/)（`winget install --id=astral-sh.uv -e`）
- [FFmpeg](https://ffmpeg.org/)（确保 `ffmpeg` 与 `ffprobe` 在 `PATH` 中，或放在 `tools\ffmpeg\bin\`）
- [Strata](https://strata.ai/)（用于本地运行 `Qwen4-35B-A3B-Unbound`）
- NVIDIA 显卡驱动（支持 CUDA 12.8）

### 2. 一键初始化环境
```powershell
git clone https://github.com/swenbo1-web/NovelVoice-Studio.git
cd NovelVoice-Studio
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```
> 提示：如果只想先搭建虚拟环境、稍后手动下载模型权重，可附加 `-SkipModels` 参数。
> 安装脚本会自动生成本机专属的 `env_config.json`（已被 `.gitignore` 忽略）并运行 `scripts/doctor.py` 体检。

### 3. 启动工作台
双击根目录 `start_studio.bat`，或在终端执行：
```powershell
.\envs\app-venv\Scripts\python.exe scripts\doctor.py
.\start_studio.bat
```
浏览器自动打开 `http://127.0.0.1:7860`，即可导入小说、管理音色、分批生产并导出 `.abk` 或通过顶部显示的局域网地址同步到 Android 端。

---

## 每本书专属发音词典（可选）

对于小说里容易读偏的人名、地名或专有名词，在 `projects/<book_id>/pronunciation.json` 中添加映射即可永久生效（支持 IndexTTS-2.5 原生 `<字|PINYIN>` 语法）：

```json
{
  "主角名": "主<角|JUE2>名",
  "罗密欧": "<罗|LUO2><密|MI4>欧"
}
```

---

## 构建 Android 听读端 (`android/`)

1. 使用 Android Studio 打开 `android/` 目录，或配置 `android/local.properties` 指向本机 Android SDK。
2. 如需正式签名发布，复制 `android/keystore.properties.example` 为 `android/keystore.properties` 并填入您自己的签名库信息（如不配置，Release 构建会自动回退为 debug 签名方便本地测试）。
3. 执行 Gradle 构建（`assembleRelease` 或 `assembleDebug`）。

---

## 目录说明

```text
NovelVoice-Studio/
├── studio/                  # PC 端 FastAPI 工作台与 4 阶段串行流水线
│   ├── server.py            # Web UI + Android 局域网同步 API
│   ├── pipeline.py          # 串行显存调度、断点续传、结构化指标
│   ├── novel_parser.py      # 场景优先 (SC/NC/S) 剧本解析与纯净情绪映射
│   ├── pronunciation.py     # 确定性多音字 & 专有名词发音保护
│   ├── voice_blueprint.py   # 6 维生活化音色提示词蓝图
│   ├── voice_cleaner.py     # 参考音色去吸气、输出柔化与语义断句无缝拼接
│   ├── voice_worker.py      # Qwen3-TTS-VoiceDesign + CPU CAMPPlus 防撞音
│   ├── voice_library.py     # 全局跨书音色库（支持真人干音上传）
│   ├── itts_accel.py        # IndexTTS-2.5 非侵入式零音质损失加速与同角色分桶批处理引擎
│   ├── tts_worker.py        # IndexTTS-2.5 BF16 合成、异步落盘与严格质检
│   ├── audio_post.py        # Kaiser 重采样、场景停顿、-16 LUFS、时间轴
│   └── static/index.html    # 工作台前端单页应用
├── android/                 # Android 离线跟读听书 App (Kotlin + Compose + Media3)
├── scripts/
│   ├── setup_windows.ps1    # Windows 一键环境初始化脚本
│   └── doctor.py            # 环境、依赖、数据库与显存健康检查
├── env_config.example.json  # 配置文件模板
├── requirements-studio.txt  # 工作台主进程 Python 依赖
├── start_studio.bat         # 可移植一键启动器
└── LICENSE                  # MIT 开源协议
```

---

## 版权与开源协议

- 本项目源码采用 [MIT License](LICENSE) 开源。
- 本仓库**不包含**任何受版权保护的小说文本、生成音频、模型权重或签名密钥；使用第三方开源模型（Qwen、IndexTTS 等）时请遵循对应模型的原始许可协议，并仅处理您拥有合法使用权的文本内容。
