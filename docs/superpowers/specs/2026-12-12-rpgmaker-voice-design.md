# RPG Maker AI 配音公式化流水线（RPGMaker-Voice）设计规格

- **日期**：2026-12-12
- **项目路径**：`<repo_root>`
- **配套 Skill**：`~/.agents/skills/rpgmaker-voice/SKILL.md`
- **核心 TTS 模型**：`Aratako/Irodori-TTS-v5-Small`（角色定声 / 精修） + `Aratako/Irodori-TTS-v5-Small-MF`（4 步 MeanFlow 极速批合成） + `Aratako/Semantic-DACVAE-Japanese-32dim`（48kHz 声码器）
- **云端推理架构**：Google Colab（免费 CPU 预缓存模型至 Google Drive；NVIDIA L4 24GB 运行官方 `Aratako/Irodori-TTS-Server` + `cloudflared --protocol http2` 隧道）

---

## 1. 背景与目标

绝大多数 RPG Maker 游戏（XP / VX / VX Ace / MV / MZ）缺乏角色配音，且玩家本机算力有限，而游戏台词常包含日语原版、中/英汉化版以及 R18 情绪与演出内容。本系统构建一套**可复用、公式化、断点续传、不污染游戏原目录、零 R18 内容落云盘**的端到端 AI 配音流水线，并沉淀为 Antigravity 全局 Skill，使后续任意 RPG Maker 游戏均可按统一 6 步 SOP 高效完成配音。

### 核心非功能约束
1. **隐私与云盘安全**：Google Drive 仅缓存公开 Hugging Face 模型权重（`MyDrive/Irodori-TTS/hf_cache`）；游戏剧本、角色参考音与生成的 R18 语音全程仅保存在本机磁盘与 Colab 临时内存/本地 SSD（`/tmp/tts_work`），绝不落盘 Google Drive。
2. **游戏目录无损性**：解包、提取、编剧、合成全在隔离工作区 `workspaces\<game_slug>\` 完成；仅在显式执行 `inject` 时投放独立播放器插件与外部语音包，并自动生成 `.rpgv.bak` 备份，保证 `uninstall` 可字节级还原游戏目录。
3. **跨会话断点续传**：所有台词、角色卡、合成状态与批次运行记录实时落库至本地 SQLite（`project.db`），任意中断、Colab 掉线或切换账号后重新执行即可无缝续跑。
4. **成本控制**：先在免费 Colab CPU 会话完成模型下载与依赖校验，仅在角色定声与批量合成时按需启动 L4（原生 BF16 + MeanFlow 4 步蒸馏 + Server 动态批处理），任务结束提供一键关机脚本停止计费。

---

## 2. 项目目录结构与模块边界

```text

├── pyproject.toml                   # Python 3.11+ 包配置与 CLI 入口（rpgv）
├── docs\
│   └── superpowers\
│       └── specs\
│           └── 2026-12-12-rpgmaker-voice-design.md
├── rpgv\                            # 本地核心 Python 包
│   ├── __init__.py
│   ├── cli.py                       # Click 主命令行入口（6 阶段子命令）
│   ├── config.py                    # 全局/单工作区配置模型（Pydantic）
│   ├── db.py                        # SQLite 状态机与查询封装（project.db）
│   ├── detect.py                    # 引擎探测 + LynxShu/uuksu 解包器路由
│   ├── extract\
│   │   ├── __init__.py
│   │   ├── common.py                # 文本归一化、控制符清洗、双键生成、跳过规则
│   │   ├── mv_mz.py                 # RPG Maker MV/MZ JSON 只读提取器
│   │   └── rgss.py                  # RPG Maker XP/VX/VX Ace Ruby Marshal 4.8 只读提取器
│   ├── script\
│   │   ├── __init__.py
│   │   ├── speaker.py               # 说话人提取、头像指纹聚类与 cast.json 生成
│   │   ├── jp_resolver.py           # 原生日语检测、MTool JSON / 日文原版反查
│   │   └── chunks.py                # AI 回译+语气标注分片导出/校验/回填
│   ├── cloud\
│   │   ├── __init__.py
│   │   ├── colab_ctl.py             # 调用本机 colab CLI 编排 CPU 预热 / L4 启停
│   │   ├── tts_client.py            # 异步并发 HTTP/2 客户端、角色上传、质量门禁与重试
│   │   └── audio_post.py            # 本机 ffmpeg 静音裁剪、响度归一化与 Ogg/M4A 编码
│   └── inject\
│       ├── __init__.py
│       ├── manifest.py              # 生成按 loc_key 与 text_hash 索引的 voice_manifest.json
│       ├── mv_mz_inject.py          # MV/MZ 插件注入、plugins.js 注册与回滚
│       └── vxace_inject.py          # VX Ace Scripts.rvdata2 纯原语读写注入与回滚
├── colab\                           # 推送至 Colab VM 执行的脚本
│   ├── cache_models_cpu.py          # 免费 CPU 会话：下载模型权重至 Google Drive 并检验依赖
│   ├── install_server.py            # 安装 uv / Irodori-TTS-Server / cloudflared 并软链 HF 缓存
│   ├── start_tts_server.py          # 启动 Irodori-TTS-Server + Bearer Token + cloudflared HTTP/2
│   └── stop_tts_server.py           # 停止服务、清理 /tmp/tts_work
├── templates\                       # 游戏内播放注入模板
│   ├── RPGVoicePlayer.js            # RPG Maker MV / MZ 独立 WebAudio 语音播放插件
│   └── RPGVoicePlayer.rb            # RPG Maker VX Ace 纯 Ruby Hook 语音播放脚本
├── tools\                           # 外部解包器存放目录（按需下载）
│   ├── lynxshu\                     # LynxShu/RPGMakerDecrypter（MV/MZ）
│   └── uuksu\                       # uuksu/RPGMakerDecrypter（XP/VX/VX Ace）
├── tests\                           # pytest 单元与集成测试套件
└── workspaces\                      # 按游戏隔离的工作区（gitignored）
    └── <game_slug>\
        ├── workspace.json           # 游戏路径、引擎类型、主角名、过滤配置
        ├── project.db               # SQLite 核心状态库
        ├── decrypted\               # 加密游戏解包副本（若原游戏未加密则为空）
        ├── cast\                    # 角色定声配置 cast.json 及锁定参考音 <speaker_id>.wav
        ├── chunks\                  # AI 回译与语气标注分片（in/*.jsonl, out/*.jsonl）
        └── audio\                   # 本机转码完成的语音文件（<speaker_id>/<audio_key>.ogg）
```

每个模块保持单一职责：
- `extract/` 只读取游戏数据并输出标准 `ExtractedLine` 列表，不关心数据库或 TTS。
- `script/` 只处理语言识别、反查、说话人聚类与 JSONL 分片校验，不调用云端。
- `cloud/` 只消费待合成任务并产出本地 `.ogg` 音频，支持 `--dry-run` 本地 Mock 实现零 GPU 测试。
- `inject/` 只根据 `project.db` 中 `status='done'` 的记录生成 Manifest 并执行幂等注入/卸载。

---

## 3. 六阶段公式化流水线与 CLI 契约

统一命令行入口：`python -m rpgv <command>`（安装 editable 包后亦可直接 `rpgv <command>`）。

| 阶段 | 命令 | 输入 | 产物与状态跃迁 |
| --- | --- | --- | --- |
| 1. 识别与解包 | `rpgv init <game_dir> [--slug S] [--jp-source DIR] [--mtool-json FILE]` | 游戏目录 | 生成 `workspace.json` 与 `project.db`；加密游戏按需调用解包器至 `decrypted/` |
| 2. 无损提取 | `rpgv extract <slug> [--include-troops]` | `workspace.json` + 游戏数据 | 写入 `lines`（`status='pending'`）与初版 `speakers`，输出规模诊断报告 |
| 3. 剧本与选角 | `rpgv prepare resolve <slug>`<br>`rpgv prepare export-chunks <slug>`<br>`rpgv prepare import-chunks <slug>` | `project.db` + 可选 MTool/日文源 | 自动反查日语 + 说话人聚类 + 生成 `cast/cast.json`；未命中项导出分片供 AI 回译与标注语气/标签，校验回填后将有效台词置为 `status='prepared'` |
| 4. 云端定声 | `rpgv cloud cache-models`（CPU）<br>`rpgv cloud start --mode cast`（L4）<br>`rpgv cast generate <slug> [--candidates 2]`<br>`rpgv cast lock <slug>` | `cast/cast.json` + Colab L4 | 使用 `v5-Small` + `voice_caption` 生成角色候选音；挑选锁定为 `cast/<speaker_id>.wav` |
| 5. 云端批合成 | `rpgv cloud start --mode synth`（L4）<br>`rpgv synth <slug> [--limit N] [--speaker ID] [--file PAT] [--concurrency 4] [--dry-run]`<br>`rpgv cloud stop` | `lines(status='prepared')` + `cast/*.wav` | 使用 `v5-Small-MF`（4 步）+ `ref_audio` + `style_caption` + 行内标签批量合成，本机 `ffmpeg` 转 `.ogg`，逐句落库 `status='done'` |
| 6. 无损注入 | `rpgv inject <slug> [--m4a]`<br>`rpgv uninstall <slug>` | `lines(status='done')` + `audio/` | 写入播放器插件、`voice_manifest.json` 与 `audio/voice/`；`uninstall` 字节级恢复 |

辅助诊断命令：`rpgv status <slug>`（展示各状态计数、说话人分布、去重后唯一合成句数、预估 L4 耗时与 CU 成本）。

---

## 4. 核心 SQLite 数据模型（`project.db`）

```sql
CREATE TABLE speakers (
    speaker_id     TEXT PRIMARY KEY,          -- 规范化 ID，如 "alice", "slime", "narrator"
    display_name   TEXT NOT NULL,             -- 显示名（原始或规范名）
    aliases_json   TEXT NOT NULL DEFAULT '[]',-- 合并的原始称呼/头像指纹列表
    face_key       TEXT,                      -- 主要头像指纹 "FaceName:Index"
    voice_caption  TEXT NOT NULL DEFAULT '',  -- Irodori v5 音色描述（<=200字符，日语/英语）
    sample_text    TEXT NOT NULL DEFAULT '',  -- 定声试听台词（约 15-35 字自然日语）
    ref_audio_path TEXT,                      -- 相对工作区的锁定参考音路径 "cast/alice.wav"
    ref_text       TEXT,                      -- 参考音对应文本
    line_count     INTEGER NOT NULL DEFAULT 0,
    enabled        INTEGER NOT NULL DEFAULT 1 -- 0 表示该角色不配音（如 narrator 默认 0）
);

CREATE TABLE lines (
    line_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    loc_key        TEXT NOT NULL UNIQUE,      -- 精确事件坐标，如 "map:001:ev:12:pg:0:idx:4"
    source_file    TEXT NOT NULL,             -- 相对数据文件路径，如 "Map/Map001.rvdata2"
    map_id         INTEGER,                   -- Map 编号（CommonEvent/Troop 为 NULL）
    event_id       INTEGER,                   -- Event / CommonEvent / Troop ID
    page_index     INTEGER NOT NULL DEFAULT 0,
    cmd_index      INTEGER NOT NULL,          -- 101 指令在 list 中的下标
    face_name      TEXT NOT NULL DEFAULT '',
    face_index     INTEGER NOT NULL DEFAULT 0,
    raw_speaker    TEXT NOT NULL DEFAULT '',  -- 从 MZ 参数或首行提取的原始说话人
    raw_text       TEXT NOT NULL,             -- 合并后的原始 Show Text 多行文本
    clean_text     TEXT NOT NULL,             -- 剥离控制符并展开 \N[n] 后的净文本
    text_hash      TEXT NOT NULL,             -- clean_text 归一化 UTF-8 字节的 16 位跨语言哈希（fnv1a32 + djb2，Python/JS/RGSS3 零依赖一致）
    alt_text_hash  TEXT,                      -- 反查命中的另一语言文本哈希（用于运行时双语兜底）
    speaker_id     TEXT REFERENCES speakers(speaker_id),
    jp_text        TEXT,                      -- 纯净日语台词
    jp_source      TEXT,                      -- 'native' | 'reverse_dict' | 'jp_mirror' | 'ai_translated'
    style_caption  TEXT NOT NULL DEFAULT '',  -- Irodori v5 整句语气/情绪描述
    tts_text       TEXT,                      -- 送入 TTS 的最终文本（可含合法行内标签）
    dedup_key      TEXT,                      -- SHA-1(speaker_id | tts_text | style_caption)
    status         TEXT NOT NULL DEFAULT 'pending',
                   -- 'pending' | 'prepared' | 'synthesizing' | 'done' | 'skipped' | 'failed'
    skip_reason    TEXT,                      -- 'system_text' | 'punctuation_only' | 'speaker_disabled' 等
    audio_relpath  TEXT,                      -- 相对工作区 audio/ 路径，如 "alice/a1b2c3d4e5f6.ogg"
    duration_ms    INTEGER,
    model_used     TEXT,                      -- 'v5-Small-MF' | 'v5-Small' | 'mock'
    attempts       INTEGER NOT NULL DEFAULT 0,
    error_msg      TEXT,
    updated_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX idx_lines_status ON lines(status);
CREATE INDEX idx_lines_speaker ON lines(speaker_id, status);
CREATE INDEX idx_lines_dedup ON lines(dedup_key);
CREATE INDEX idx_lines_text_hash ON lines(text_hash);

CREATE TABLE runs (
    run_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    phase          TEXT NOT NULL,             -- 'cast' | 'synth'
    model_name     TEXT NOT NULL,
    gpu_type       TEXT NOT NULL,             -- 'L4' | 'T4' | 'A100' | 'mock'
    started_at     TEXT NOT NULL,
    finished_at    TEXT,
    succeeded      INTEGER NOT NULL DEFAULT 0,
    failed         INTEGER NOT NULL DEFAULT 0,
    total_audio_ms INTEGER NOT NULL DEFAULT 0,
    notes          TEXT
);
```

---

## 5. 解包、提取与智能剧本编排细节

### 5.1 引擎识别与解包器路由（`detect.py`）
1. **RPG Maker MZ**：存在 `data/System.json` 且存在 `js/rmmz_core.js`（或 `System.json` 含 `advanced` 字段）。加密扩展名 `.png_` / `.ogg_`。
2. **RPG Maker MV**：存在 `www/data/System.json` 或 `data/System.json` + `js/rpg_core.js`。加密扩展名 `.rpgmvp` / `.rpgmvo` / `.rpgmvm`。
   - 若存在加密资源且需要解包，调用 `tools/lynxshu/` 中的 `LynxShu/RPGMakerDecrypter` CLI（`decode-dir <game_dir> -o <workspace>/decrypted`）。
3. **RPG Maker VX Ace / VX / XP**：存在 `Data/` 下的 `.rvdata2` / `.rvdata` / `.rxdata`，或存在 `Game.rgss3a` / `Game.rgss2a` / `Game.rgssad`。
   - 若明文 `Data/` 不存在或无地图文件且存在 `.rgss*` 归档，调用 `tools/uuksu/` 中的 `uuksu/RPGMakerDecrypter` CLI 解包至 `<workspace>/decrypted/`。
   - **子目录地图兼容**：递归扫描 `Data/**/Map*.rvdata2`（完整覆盖《勇战 RPG 终章》的 `Data/Map/` 与 `Data/Map2/` 结构），并额外提取 `CommonEvents.rvdata2`、`Actors.rvdata2` 及可选 `Troops.rvdata2`。

### 5.2 只读提取与 Ruby Marshal 容错（`extract/`）
- **MV/MZ**：标准 UTF-8（自动去 BOM）JSON 解析，读取 `Actors.json`、`Map*.json`（排除 `MapInfos.json`）、`CommonEvents.json`、`Troops.json`。
- **VX Ace/VX/XP**：使用纯 Python `rubymarshal` 解析 Marshal 4.8 二进制，并注册宽容 `Object` 工厂以安全承载未知自定义 Ruby 类（如《勇战终章》的 `DataEx` 扩展对象）与 `UserDef` 字节块，绝不因自定义脚本类中断提取。
- **对话框聚合规则**：
  - 遇到 `code == 101` 时开启一个新对话框，记录 `cmd_index`、`face_name`、`face_index` 与 MZ `speaker_name`（第 5 参数，若有）。
  - 将紧随其后的连续 `code == 401` 的 `parameters[0]` 用 `\n` 拼接为 `raw_text`（若遇到无前置 `101` 的孤立 `401` 块，同样以首条 `401` 的 `cmd_index` 聚合为一条台词）。
- **定位键 `loc_key` 规范**：
  - 地图事件：`map:{map_id:03d}:ev:{event_id}:pg:{page_index}:idx:{cmd_index}`
  - 公共事件：`common:{event_id:03d}:idx:{cmd_index}`
  - 敌群战斗事件：`troop:{troop_id:03d}:pg:{page_index}:idx:{cmd_index}`
- **跨语言 `text_hash` 规范**：对归一化后的 `clean_text` UTF-8 字节分别计算无符号 32 位 `FNV-1a`（8 位十六进制）与 `DJB2`（8 位十六进制）拼接为 16 位十六进制串；Python、MV/MZ JavaScript（位运算 `>>> 0`）与 VX Ace RGSS3 Ruby 1.9.2（`& 0xffffffff`）无需任何标准库或外部扩展即可 100% 算出一致结果。
- **文本清洗与过滤**：
  - 从 `Actors` 加载默认角色名（支持在 `workspace.json` 的 `actor_name_overrides` 中覆盖为日语读法，如 `{"1": "ルカ"}`），展开 `\N[id]`。
  - 去除展示控制符：`\C[n]`、`\I[n]`、`\V[n]`（标记含变量）、`\.`、`\|`、`\!`、`\^`、`\{`、`\}`、`\$`、`\>`、`\<`、`\n<...>`（先提取为 `raw_speaker` 再剥离）。
  - 自动跳过（`status='skipped'`）：去除空白与标点后为空的文本（如 `……`、`！？`）、纯 ASCII 数字/符号、明确的系统提示模板（可通过 `workspace.json` 的正则列表微调）。

### 5.3 说话人识别与双轨日语还原（`script/`）
- **说话人识别优先级**：
  1. MZ 原生 `speaker_name` 或 `\n<Name>` 标签；
  2. 首行显式角色名模式：匹配 `【Name】`、`[Name]`，或“首行短名称（无句末标点）+ 次行以 `「`/`『`/`"` 开头”（精准覆盖 `monmusu_master` 的 `Slime\n"No! ..."` 格式以及各类勇战式对话）；
  3. 头像指纹 `(face_name, face_index)` 聚类：同一头像指纹映射至同一 `speaker_id`；
  4. 无头像且无名牌者归入 `narrator`（默认 `enabled=0` 跳过以节省算力，可在 `cast.json` 改为 `enabled=1` 开启旁白配音）。
- **日语双轨还原（`jp_resolver.py`）**：
  1. **原生日语检测**：若净文本中平假名+片假名占比 ≥ 15%（或含假名且无明显纯中文简体特征字），直接标记 `jp_source='native'`、`jp_text=clean_text`。
  2. **日文原版镜像对齐（`--jp-source`）**：若用户提供了同游戏的日文原版目录，按 `loc_key` 精确复制原文并记录 `alt_text_hash`。
  3. **MTool 译文表反查（`--mtool-json` 或自动探测游戏根目录下 `*_translated.json`）**：构建归一化 `译文 → 日语原文` 反向字典（支持整段匹配与逐行拆分反查；过滤掉注释/变量说明类键值），命中时写入 `jp_text`、`jp_source='reverse_dict'` 并保留中文 `text_hash` 与日文 `alt_text_hash`。
  4. **AI 分片回译与语气编剧（`chunks.py`）**：
     - 导出命令按 `source_file` + `event_id` 顺序切片（默认每片 60 句，保留前后 2 句只读上下文，便于 AI 准确判断场景情绪与 R18 氛围）。
     - 每行分片 JSONL 输入包含：`line_id`, `speaker_id`, `face_key`, `raw_text`, `clean_text`, `jp_text`（若已反查命中，则 AI 只需补 `style_caption` 和可选 `tts_text` 行内标签，**不得改写原有日语台词**；若为空，则 AI 负责回译为自然日语口语 + 填 `style_caption` + `tts_text`）。
     - 回填导入严格校验：
       - `jp_text` / `tts_text` 非空且不含未清理的 `\C[` 等 RPG Maker 控制符；
       - 作用域标签必须严格闭合且仅限 Irodori v5 支持的 7 种标签（`<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>`, `<forceful>`）；
       - 自由声效标签使用方括号 `[...]`（如 `[pause]`, `[soft breathy giggle]`, `[gasp]`）。
- **跨句语音去重**：写入 `dedup_key = sha1(f"{speaker_id}\0{tts_text}\0{style_caption}")[:16]`。合成阶段每个 `dedup_key` 仅调用云端 TTS 一次，其余相同 `dedup_key` 的台词直接复用同一 `audio_relpath`。

---

## 6. Colab 云端层与本机并发调度设计

### 6.1 两阶段算力策略（CPU 预热 + L4 推理）
沿用 `<colab_reference_dir>` 的 `colab` CLI 工作流，提供独立会话名 `rpgvoice-cpu` 与 `rpgvoice-gpu`：

1. **免费 CPU 预热（`colab/cache_models_cpu.py`）**：
   - `colab new -s rpgvoice-cpu` → `colab drivemount -s rpgvoice-cpu` → 执行 `cache_models_cpu.py`。
   - 设置 `HF_HOME=/content/drive/MyDrive/Irodori-TTS/hf_cache`，通过 `huggingface_hub.snapshot_download` 缓存以下三个仓库至 Google Drive：
     - `Aratako/Irodori-TTS-v5-Small`
     - `Aratako/Irodori-TTS-v5-Small-MF`
     - `Aratako/Semantic-DACVAE-Japanese-32dim`
   - 同时克隆 `Aratako/Irodori-TTS-Server` 并用 `uv` 验证依赖解析，打印精确 CLI 参数与版本信息；完成后立即释放 CPU 会话。
2. **L4 推理会话（`colab/install_server.py` + `colab/start_tts_server.py`）**：
   - `colab new -s rpgvoice-gpu --gpu L4` → `colab drivemount -s rpgvoice-gpu`。
   - 设置 `HF_HOME=/content/drive/MyDrive/Irodori-TTS/hf_cache`（离线优先/只读命中缓存，免重复下载），将所有运行临时目录（上传的 `cast/*.wav`、推理临时文件、日志）全部置于 `/tmp/tts_work`。
   - 生成 32 字节随机 `IRODORI_API_KEY`（Bearer Token），启动 `Aratako/Irodori-TTS-Server` 监听 `127.0.0.1:8000`：
     - `--mode cast`：加载 `Aratako/Irodori-TTS-v5-Small`（BF16），用于按 `voice_caption` 生成角色参考音候选；
     - `--mode synth`：加载 `Aratako/Irodori-TTS-v5-Small-MF`（BF16，4 步 MeanFlow，开启 `IRODORI_MAX_BATCH_SIZE=4`），用于大批量参考音克隆 + `style_caption` + 行内标签合成；
     - `--mode full`：加载 `Aratako/Irodori-TTS-v5-Small`（BF16），供对关键剧情追求最高表现力时按需选用。
   - 启动 `cloudflared tunnel --protocol http2 --url http://127.0.0.1:8000 --no-autoupdate`，输出 JSON 格式连接元数据（`url`, `token`, `mode`, `gpu`），由本机自动保存至临时运行文件（不入 git）并执行 `/health` 连通性测试。
   - **安全关机（`colab/stop_tts_server.py`）**：停止 Server 与 `cloudflared`，彻底删除 `/tmp/tts_work`，最后调用 `colab rm -s rpgvoice-gpu` 释放 GPU 停止计费。

### 6.2 本机并发调度、质检与音频后处理（`cloud/`）
- **调度策略**：从 `project.db` 拉取 `status IN ('prepared', 'failed')` 且按 `dedup_key` 去重后的任务，按 `speaker_id` 分组，确保同一批次内的并发请求共享相同说话人参数以最大化触发 Server 动态批处理。
- **角色参考音注册**：在合成某角色前，本机客户端先将该角色本地 `cast/<speaker_id>.wav` 通过 multipart 上传注册到 Colab Server（驻留于 `/tmp/tts_work`，会话销毁即清除）。
- **质量门禁与自动重试**：
  - 响应必须为 HTTP 200 且音频非空；
  - 检测输出时长合理性：设日语字数为 $L$（去除行内标签后），正常语速范围约 $0.06\text{s} \le \text{dur}/L \le 1.2\text{s}$（短叹词放宽至 $[0.25\text{s}, 4.0\text{s}]$），且峰值电平不能为全静音（`max_volume > -45 dB`）；
  - 若触发静音/截断/异常拖长幻觉，自动更换随机 `seed` 重试最多 2 次；仍失败则标 `status='failed'` 并记录 `error_msg`，绝不阻塞整批任务。
- **本机 `ffmpeg` 后处理（`audio_post.py`）**：
  - 链式滤镜：去除首尾冗余静音（`silenceremove` 保守阈值 `-50dB` 避免切掉气声） + 响度归一化（`loudnorm=I=-16:TP=-1.5:LRA=11`） + 编码为 Ogg Vorbis（`libvorbis -q:a 5 -ar 44100 -ac 1`）；MV 游戏按需附加 `--m4a` 生成 AAC 备用。
  - 写入完成后通过临时文件原子重命名落盘，立即更新 `project.db` 中同 `dedup_key` 的全部台词为 `status='done'`。
- **零 GPU 干跑模式（`--dry-run`）**：不连接 Colab，本机调用 `ffmpeg` 生成 0.4 秒轻柔正弦提示音 `.ogg` 走完完整后处理、入库与注入链路。

---

## 7. 游戏内无损注入层设计（`inject/` & `templates/`）

### 7.1 统一语音索引格式（`voice_manifest.json`）
```json
{
  "version": 1,
  "game_slug": "monmusu_master",
  "voice_dir": "voice",
  "default_volume": 90,
  "stop_previous_on_next": true,
  "by_loc": {
    "map:001:ev:12:pg:0:idx:4": "alice/a1b2c3d4e5f6"
  },
  "by_hash": {
    "9f8e7d6c5b4a": "alice/a1b2c3d4e5f6"
  }
}
```
（路径不含扩展名，由游戏引擎按原生规范自动拼接 `.ogg`/`.m4a`；支持同时登记原版与汉化版双哈希进入 `by_hash`。）

### 7.2 RPG Maker MV / MZ 注入（`RPGVoicePlayer.js`）
- **部署文件**：
  - 语音目录：`<www>/audio/voice/<speaker_id>/<audio_key>.ogg`（MV 若有 `--m4a` 同时放 `.m4a`）
  - 索引文件：`<www>/data/voice_manifest.json`
  - 插件脚本：`<www>/js/plugins/RPGVoicePlayer.js`
  - 注册配置：备份 `<www>/js/plugins.js` 为 `plugins.js.rpgv.bak`，在 `$plugins` 数组末尾幂等追加 `RPGVoicePlayer` 条目（记录标记 `"rpgv_managed": true` 便于精准卸载）。
- **播放与拦截逻辑**：
  - 游戏启动时异步加载 `data/voice_manifest.json`（容错：文件缺失时静默禁用，不影响游戏运行）。
  - Hook `Game_Interpreter.prototype.setup`、`command117`（公共事件子解释器标记 `common:{id:03d}`）与 `command101`：记录精确 `loc_key` 暂存到 `$gameTemp._rpgvPendingLocKey`。
  - Hook `Window_Message.prototype.startMessage`：读取待播放文本，按 `by_loc[locKey]` 优先、`by_hash[fnv1a_djb2(normalize(text))]` 兜底查找音频；停止前一个独立 `WebAudio` 语音通道，创建新 `WebAudio` 播放并应用独立语音音量（与 BGM/BGS/ME/SE 互不干扰）。
  - Hook `Window_Message.prototype.terminateMessage`：可选在对话窗口关闭时淡出停止当前语音；支持键盘热键 `F7` 静音切换、`F8` 循环语音音量（100%/75%/50%/25%）。

### 7.3 RPG Maker VX Ace 注入（`RPGVoicePlayer.rb`）
- **部署文件**：
  - 语音目录：`Audio/Voice/<speaker_id>/<audio_key>.ogg`
  - 索引文件：`Data/voice_manifest.json`
  - 脚本注入：首次注入前将 `Data/Scripts.rvdata2` 备份为 `Data/Scripts.rvdata2.rpgv.bak`。使用 `rubymarshal` 读取纯原语数组 `[[id, name, zlib_bytes], ...]`，幂等移除旧的 `RPGVoicePlayer` 项后，在 `Main` 条目之前插入新脚本项；写入前执行**二次解析往返校验**（确认除新插项外全部原脚本字节完全一致）。
- **播放与拦截逻辑（兼容 MTool 与重型魔改）**：
  - 内置极简纯 Ruby JSON 解析器（~60 行，仅解析 `voice_manifest.json` 的平铺键值，零外部 DLL/gem 依赖，兼容 RGSS3 Ruby 1.9.2 且支持大体积 Manifest 快速载入）。
  - Hook `Game_Interpreter#setup`、`command_117`（公共事件调用时为子解释器标记 `common:{id:03d}`）、`setup_reserved_common_event` 与 `command_101`：
    - 结合解释器作用域与当前 `@index` 构造 `loc_key` 并在 `by_loc` 中查找；**因为 `loc_key` 不依赖文本内容，即使 MTool `RGSSHook.dll` 动态翻译屏幕文本也能 100% 命中**。
    - 未命中 `loc_key` 时，采集紧随其后的 `401` 文本归一化后计算一致的 16 位 `FNV-1a + DJB2` 哈希在 `by_hash` 中兜底查找。
  - 音频播放：调用 RGSS3 原生 `Audio.se_play("Audio/Voice/#{rel}", volume, 100)`；若配置 `stop_previous_on_next` 为 `true`，在播放新语音前调用 `Audio.se_stop` 防止快进重叠（完全不干扰 BGM 与 H 场景循环 BGS）。
  - 快捷键：在 `Scene_Base#update` 中监听 `Input.trigger?(:F7)`（语音开关）与 `Input.trigger?(:F8)`（循环音量 100/75/50/25）。

### 7.4 一键卸载（`rpgv uninstall <slug>`）
- 还原 `plugins.js.rpgv.bak` 或 `Scripts.rvdata2.rpgv.bak` 并删除备份；
- 删除投放的 `RPGVoicePlayer.js`、`voice_manifest.json` 以及 `audio/voice/`（`Audio/Voice/`）目录；
- 校验恢复后的文件哈希与注入前一致。

---

## 8. 配套 Antigravity Skill（`rpgmaker-voice`）

在 `~/.agents/skills/rpgmaker-voice/SKILL.md` 固化公式化操作规范，包含：
1. 触发条件与 6 步标准命令流水线；
2. AI 剧本分片回译 + `style_caption` + Irodori v5 行内标签编剧规范（含日常/战斗/R18 场景的合法标签与风格词库，严禁输出非法标签）；
3. 角色 `voice_caption` 编写原则与定声抽卡流程；
4. Colab CPU 预热 → L4 启动 → 成本预估 → 必须执行关机的强制检查清单；
5. 常见问题排查（加密游戏自动解包、MTool 译文反查、VX Ace 未知类容错、音频幻觉重试）。

---

## 9. 渐进式实测验收计划

| 验收阶段 | 目标游戏 / 环境 | 消耗 GPU | 验收标准 |
| --- | --- | --- | --- |
| **Phase 1：本地全量提取压测** | ① `<small_mv_game_dir>`（MV 英文）<br>② `<medium_vxace_game_dir>`（VX Ace 中文）<br>③ `<mega_vxace_game_dir>`（865 文件 VX Ace + 53.5MB MTool JSON） | 0 CU | 三款游戏 0 崩溃完成 `init` + `extract` + `prepare resolve`，输出完整说话人统计、台词数、去重率、以及终章 MTool 日语反查命中率报告 |
| **Phase 2：本地 Mock 注入与回滚闭环** | ① `monmusu_master`（MV）<br>② `勇者大战魔物娘20220930`（VX Ace） | 0 CU | `--dry-run` 生成测试 `.ogg` 完成 `inject` → 检查 Manifest/JS 语法/Ruby Marshal 往返一致性 → `uninstall` 后目录哈希字节级还原 |
| **Phase 3：Colab CPU 模型预缓存** | Colab 免费 CPU + Google Drive | 0 GPU CU | 三个 Hugging Face 仓库缓存至 `MyDrive/Irodori-TTS/hf_cache`；`Irodori-TTS-Server` 依赖安装与启动命令在 CPU 环境跑通验证 |
| **Phase 4：Colab L4 短时实机抽样验证** | ① `monmusu_master` 抽样 20–30 句（英文→AI 日语回译 + R18 标签）<br>② `Monmusu Quest! RPG(3.06)` 抽样 10–15 句（MTool 反查原生日语） | 短时 L4（预计 < 0.5 CU） | 实测 `v5-Small` 定声与 `v5-Small-MF` 批量吞吐/千句成本估算；生成真实 `.ogg` 并注入两款游戏供用户进游戏实听验证（含切句打断、音量调节与 MTool 兼容）；验证后立即关机释放 L4 |
