# 🎙️ RPGMaker-Voice

**面向 RPG Maker（XP / VX / VX Ace / MV / MZ）的全流程 AI 配音工作台、CLI 与 MCP 服务。**  
基于 [Aratako/Irodori-TTS v5](https://github.com/Aratako/Irodori-TTS-Server)（`v5-Small` 选角锁声 + `v5-Small-MF` 4 步高速全量合成），**同时支持本地 NVIDIA 显卡直跑、免费 Kaggle 双卡 T4×2（每周 30h 免费）与 Google Colab 云端 GPU（L4 / A100 / G4）多节点并行加速**，提供可视化 Web Studio、场景防跳戏情感语气标注（0 Token 本地小模型 / 导演混合模式 / LLM API）、非破坏性游戏注入与 Galgame 风格主角独立静音开关。

> **End-to-end AI voice-acting studio & CLI for RPG Maker games.** Supports **Local NVIDIA GPUs (12GB+ VRAM / LAN / Docker)**, **Free Kaggle Dual-T4 (`T4×2`, 30h/week)**, and **Google Colab GPUs (L4 / A100 / G4)** running in parallel with zero duplicate synthesis via SQLite shard leasing, scene-aware emotion tagging (0-cost local ONNX small model, Hybrid Scene Director, or LLM API), non-destructive MV/MZ/VX Ace injection, and an in-game protagonist voice mute toggle (`F5` + Sound Config UI).

---

## ✨ 核心特性

- **🎮 全引擎非破坏性解包与注入**
  - 原生支持 RPG Maker **MV / MZ**（JSON）与 **VX Ace / VX / XP**（纯 Python Ruby Marshal 4.8 二进制安全读写），只读提取地图事件、公共事件、敌群战斗台词及自定义脚本台词（如 `Word#execute`）。
  - 兼容原版日文、双目录日汉对齐、以及 **MTool 汉化映射反查**（通过事件坐标 `loc_key` + 中日双语哈希 `by_hash` 双重匹配）。
  - 注入绝不修改原始地图/事件文件，首次注入自动备份 `.rpgv.bak`，随时支持字节级一键无损还原（`rpgv uninstall`）。
  - **VX Ace 超大型游戏优化**：同时生成 C 原生秒载索引 `Data/voice_manifest.rvdata2`（25 万句加载 < 0.5s，彻底避免 RGSS3 解析大 JSON 卡死），自动识别自定义 `rgss_main` 启动入口（兼容 WF-RGSS Exit-EX 等魔改 `×Main` 框架）。
- **🖥️ 三算力后端 + 多节点无重复并行（本地显卡 / 免费 Kaggle T4×2 / Google Colab）**
  - **本地 GPU（无需云端）**：内置 `rpgv local` 管理器，自动检测本机 NVIDIA 显卡与显存并匹配最优 `max_batch` / 并发数（支持 RTX 20/30/40/50 系列等），默认启用 `fast_runtime_patch` 零损加速（Turing 显卡自动启用原生 `FP16/FP16` Tensor Core），并支持 `--tts-url` / `rpgv local connect` 直连局域网 / Docker / RunPod / Vast.ai 服务。
  - **Kaggle 免费双卡 T4×2（推荐免费主力，每周 30h 免费）**：通过官方 `Kaggle CLI` 推送私密 Dataset + 私密 `--accelerator NvidiaTeslaT4` Kernel，自动在双卡 T4 上启用 `4×12` 原生 **`FP16` DiT + `FP16` DACVAE**（实测 **`5.88 句/秒` / `34.1× RTF`**，单周 30h 免费额度即可合成约 **60 万句**！离线/合盖也不中断，11h 自动安全存盘）。
  - **Google Colab 云端 GPU（L4 / A100 / G4）**：L4 经 11 轮实测调优至 **`6.58 句/秒` / `38.0× RTF`**（`3×12` 多实例 + `fast_runtime_patch` 批量时长预测 + `128`-frame `ref_latent` 分桶消抖 + `60 dB SNR` `fp16` DACVAE，较上游基线提速 **2.79×**），并支持无状态 HTTPS-REST 流式微分片并发下载与 `G4 → A100-80GB → A100-40GB` 自动抢卡。
  - **多节点协同零重复（SQLite `synth_leases` 分片租约）**：可同时开启 **Colab 1–2 实例 + Kaggle T4×2 + 本地 GPU** 并行合成同一游戏，SQLite 租约自动隔离各节点分片，零重复浪费、异常中断自动回滚释放。
- **🎭 两阶段音色锁定 + 三档场景级防跳戏语气标注**
  - **两阶段一致性**：先用 `v5-Small` 生成多候选试听并锁定角色参考 WAV，再用 `v5-Small-MF`（4-step MeanFlow）全量克隆合成，确保数万句长篇 RPG 音色不漂移。
  - **台词加语气三模式可选**：
    1. **蒸馏场景导演小模型 + 云端/本地一键跑（强烈推荐 · 0 API Token）**：基于 2,519 组 Thinking-Teacher 蒸馏数据在 RTX 5090 上训练的专用日语剧情导演 LoRA（胜出模型 **`Qwen/Qwen3.5-4B` LoRA**，Apache 2.0，248 MB），支持 **免费 Kaggle 双卡 T4×2 / Colab / 本地 GPU** 一键批量生成场景级 Beat Map 并联动 `ModernBERT-30m` INT8 ONNX 情感分布，彻底消除外接 LLM API 费用（仅需上传几 MB 压缩文本）。
    2. **本地内置小模型（0 Token · 纯 CPU 极速）**：CPU 运行 `ModernBERT-30m` INT8 ONNX + 场景平滑与日语韵律规则，无 GPU 也能秒级标注万句台词。
    3. **外部 LLM API 模式**：支持任意 OpenAI 兼容接口或 Gemini（含多模态立绘分析），适合对重点剧情/主角台词做更细腻的上下文润色。
- **🔇 Galgame 风格游戏内控制与主角独立静音**
  - **`F5`**：单独开关**主角配音**（关闭主角语音以提升代入感，且翻到主角台词时自动打断上一角色余音）。
  - **`F7`**：一键静音 / 恢复全部 AI 语音。
  - **`F8`**：循环调节语音音量（`100% / 75% / 50% / 25%`）。
  - VX Ace 内置右上角悬浮提示条、偏好持久化（`Data/rpgvoice_prefs.txt`），并自动无缝集成到游戏内 `Window_SoundConfig` 音量设置菜单。
- **🌐 三合一交互：Web Studio + CLI + MCP Server**
  - 可视化 5 阶段 React Web Studio（`rpgv ui`，`http://127.0.0.1:8765`），支持立绘预览、智能相似角色合并、在线试听锁音色与实时合成进度。
  - 完整 Click 命令行（`rpgv`）与 11 工具 `FastMCP` 协议服务（`rpgv mcp`），方便与 AI Coding Agent 协同完成全流程配音。

---

## 📊 实战验证规模

已在 **25 万+ 句对话、1,444 位角色**的超重型 RPG Maker VX Ace 长篇 RPG 上完成端到端全量配音与实机通关级测试：
- 成功合成 **`252,147` 句**（去重 **`213,949` 组**独立语音，整体成功率 **99.965%**），总音频体量约 **`9.40 GB`**（`-16 LUFS` 响度均衡 Ogg Vorbis）。
- 双卡逆向并行（`A100-80GB` + `L4`）稳态吞吐约 **`6.4–7.5 句/秒`**，零重复合龙；实机播放、MTool 兼容及主角 `F5` 独立开关均验证通过。

---

## 🚀 快速开始

### 1. 环境准备

- **Python 3.11+**
- **FFmpeg**（已加入系统 `PATH`，用于静音裁剪、`-16 LUFS` 响度标准化与 `.ogg` 转码）
- **Node.js 20+**（仅构建 Web Studio 前端时需要）
- **uv**（使用本地 GPU 自动安装 `Irodori-TTS-Server` 时推荐安装：[docs.astral.sh/uv](https://docs.astral.sh/uv/)）

```bash
git clone https://github.com/polybeta2/RPGMaker-Voice.git
cd RPGMaker-Voice

# 安装核心依赖
pip install -e .

# （推荐）安装本地 0-Token 语气小模型运行时依赖
pip install -e ".[local-style]"

# （可选）如需使用免费 Kaggle 双卡 T4×2 或 Google Colab 云端算力
pip install -e ".[kaggle]"
pip install -e ".[colab]"

# 构建 Web Studio 前端
cd web && npm install && npm run build && cd ..

# 复制环境变量模板（按需填写 HF_TOKEN 或 LLM API Key，本地小模型无需 Key）
cp .env.example .env
```

### 2. 启动可视化工作台（推荐）

```bash
python -m rpgv ui
# 浏览器自动打开 http://127.0.0.1:8765
```

按顶部 5 个阶段依次操作即可：**① 解包与资产 → ② 角色分析 → ③ 角色筛选 → ④ 试听锁音色 → ⑤ 语气标注、全量合成与注入**。

---

## ⚡ 算力方案选择：本地 GPU vs 免费 Kaggle T4×2 vs Google Colab

| 算力方案 | 费用 | 实测吞吐（759 句基准） | 加速引擎与精度 | 特点 |
| :--- | :--- | :---: | :--- | :--- |
| **本地 NVIDIA 显卡** | 免费 | 随显卡而定 | `fast_runtime_patch` + `fp16` DACVAE（Turing 自动 `fp16/fp16`） | 零网络传输、支持局域网/Docker |
| **Kaggle 双卡 T4×2** | **每周 30h 免费** | **`5.88 句/秒`（34.1× RTF）** | `4×12` 双卡 `fp16` DiT + `fp16` DACVAE | 电脑合盖也能后台跑、100% 官方 API 零封号风险 |
| **Colab L4 (24GB)** | ~1.7 CU/hr | **`6.58 句/秒`（38.0× RTF）** | `3×12` + `bf16` DiT + `fp16` DACVAE（较基线 **2.79×**） | 实时流式微分片下载、适合交互选角 + 批量合成 |
| **Colab + Kaggle 并行** | 混合最省 | **`12–25+ 句/秒`** | SQLite `synth_leases` 自动分片隔离 | 可同时跑 Colab 1–2 卡 + Kaggle T4×2，零重复合龙 |

### 方案 A：本地 NVIDIA 显卡直跑（推荐有 12GB+ 显存用户，完全免费）

| 显存档位 | 代表显卡 | 自动推荐 `max_batch` | 推荐并发 `concurrency` |
| :--- | :--- | :---: | :---: |
| **12 GB** | RTX 3060 12G / 3080 / 4070 | `3` | `6` |
| **16 GB** | RTX 4070 Ti Super / 4080 / 5080 | `6` | `12` |
| **24 GB** | RTX 3090 / 4090 / 5090 / L4 | `12` | `24` |
| **48 GB+** | RTX 6000 Ada / A6000 / A100 | `32` | `64` |

```bash
# 1. 检测本机显卡与推荐配置
rpgv local status

# 2. 一键克隆并安装 Aratako/Irodori-TTS-Server 到 tools/Irodori-TTS-Server
rpgv local install

# 3. 阶段 4：启动本地 Cast 模式（v5-Small）生成试听候选并锁定角色参考音
rpgv local start --mode cast
rpgv cast generate my_game --candidates 2
# 在 Web Studio (rpgv ui) 试听并锁定满意的候选，或用 CLI 锁定：
rpgv cast lock my_game --speaker spk_xxxx --candidate 1

# 4. 阶段 5：切换本地 Synth 模式（v5-Small-MF 4步高速模型）全量批量合成
rpgv local start --mode synth
rpgv synth my_game --concurrency 24

# 5. 完成后关闭本地服务释放显存
rpgv local stop
```

> **已有自建 / Docker / 局域网 / RunPod / Vast.ai 服务？**  
> 无需重复安装，直接连接即可：
> ```bash
> rpgv local connect --url http://127.0.0.1:8088 --mode synth
> # 或在单条命令中直连：
> rpgv synth my_game --tts-url http://127.0.0.1:8088 --concurrency 24
> ```

### 方案 B：Kaggle 免费双卡 T4×2（强烈推荐 · 每周 30 小时免费 · 可与 Colab 并行）

1. 安装并登录 Kaggle CLI（`pip install kaggle` 或 `uv tool install kaggle`，确保 `kaggle config view` 显示已认证用户名）。
2. 在 Web Studio（第 5 步「Kaggle 免费双卡 T4×2 算力节点」）或命令行一键提交分片：

```bash
# 查看 Kaggle CLI 认证、远端任务状态与当前 SQLite 分片租约
rpgv kaggle status my_game

# 方式 1：全自动闭环（租约分片 → 上传私密数据集 → 推 T4×2 Kernel → 轮询 → 自动下载导入）
rpgv kaggle synth my_game --shard-size 4000 --loop-all --cleanup

# 方式 2：异步提交分片（适合与 1–2 个 Colab 实例同时并跑！零重复）
rpgv kaggle submit my_game --shard-size 10000 --order desc
# 此时可立刻在同一工作区启动 Colab（自动跳过 Kaggle 已租约的 10,000 句！）
rpgv cloud synth-remote my_game --gpu-chain L4 --order asc
# Kaggle 跑完后一键拉取 Ogg 并写入数据库（可选 --cleanup 清理远端临时私密资源）
rpgv kaggle pull my_game --cleanup
```

### 方案 C：Google Colab 云端 GPU（L4 / A100 / G4，支持自动抢卡）

1. 安装并登录 `google-colab-cli`（`colab auth login`）。
2. 在 `.env` 中填入只读权限的 `HF_TOKEN`（免 Google Drive OAuth 弹窗，直接高速拉取模型至 Colab NVMe）。
3. 启动单卡或自动抢卡并行合成：

```bash
# 阶段 4：启动 Colab L4 (Cast 模式)
rpgv cloud start --mode cast --gpu L4
rpgv cast generate my_game --candidates 2

# 阶段 5：复用 L4 切 Synth 模式，或使用自动抢卡器 (G4 -> A100-80GB -> A100-40GB)
rpgv cloud start --mode synth --gpu L4 --reuse
rpgv synth my_game --concurrency 24

# 务必确认停机停止计费
rpgv cloud stop
```

---

## 🎭 台词情感/语气标注：蒸馏场景导演 SLM vs 本地小模型 vs AI API

在进入全量合成前，你可以按需选择以下三种场景级防跳戏语气标注方案：

| 方案 | 命令 / Web UI 入口 | 费用 | 速度 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **① 蒸馏场景导演 SLM（推荐 · 0 API 费）** | `rpgv kaggle director <slug>` / `rpgv cloud director` / `rpgv local director` | **0 Token**（Kaggle 免费 T4×2 / 本地 GPU） | `~218 tok/s`（5090） | 全量万句级 RPG 场景级导演防跳戏 + R18 无拒答 |
| **② 本地内置小模型（纯 CPU）** | `rpgv prepare auto-style <slug>` / Web UI「本地小模型加语气」 | **0 Token** | 极速（纯 CPU） | 无 GPU 环境快速批量加语气 |
| **③ 外部 LLM API（混合/全量）** | `rpgv prepare direct-scenes <slug>` / Web UI「AI API 导演」 | 按 Token 计费 | 取决于并发 | 重点主线剧情精细化上下文润色 |

### 🎬 蒸馏场景导演 SLM 实测战报（RTX 5090 BF16 LoRA，95 场景留出评测集）

训练集为 Thinking-Teacher 蒸馏剧情窗口（`max_seq_len=6144` 零截断，`r=32, α=64` 纯 BF16 LoRA）；**v2 正式版**引入 **P0（`max_new_tokens=2048` + 截断 JSON Beat 抢救 + R18 ONNX 软校准）** 与 **P1（因果 Mood-First Micro-CoT 键序 + R18 稀有情绪均衡过采样）**，在 R18 评测集上**全面反超外部 `DeepSeek-V4.1-Flash` API**：

| 模型 | 协议 / LoRA 体积 | JSON 有效率 (SFW / NSFW) | 零中文泄漏 | 节拍边界 F1 | 总 Mood F1 / 准确率 | R18 (`NSFW`) Mood F1 / 准确率 | 5090 吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *DeepSeek-V4.1-Flash (关思考天花板)* | *API* | *98.9% (100% / 97.9%)* | *100.0%* | *0.7864* | *0.4965 / 60.8%* | *0.4187 / 59.2%* | *外接 API* |
| **🏆 `Qwen/Qwen3.5-4B v2` (P0+P1 · 默认)** | Apache 2.0 / 248 MB | **100.0% (100% / 100%)** | **99.0%** | **0.7704** *(98% 天花板)* | **0.4099 / 54.1%** *(89% 天花板)* | **0.4290 / 58.0%** *(反超 API!)* | **204 tok/s** |
| `Qwen/Qwen3.5-4B v1 + P0` (纯推理修复) | Apache 2.0 / 248 MB | 100.0% (100% / 100%) | 99.0% | 0.7526 | 0.3793 / 49.6% | 0.3757 / 52.8% | 198 tok/s |
| `Qwen/Qwen3.5-4B v1` (初版) | Apache 2.0 / 248 MB | 94.7% (100% / 89.4%) | 98.9% | 0.7480 | 0.3606 / 49.0% | 0.3107 / 50.7% | 218 tok/s |
| `Qwen/Qwen3-4B-Instruct-2507` (1 ep) | Apache 2.0 / 252 MB | 75.8% (79.2% / 72.3%) | 100.0% | 0.7687 | 0.3464 / 48.5% | 0.2931 / 49.2% | 260 tok/s |

```bash
# （可选）一键从 GitHub Releases 下载并校验预训练好的 Qwen3.5-4B v2 导演 LoRA（233 MB，Apache 2.0）
# 注：使用 Kaggle/Colab 云端模式时即使本地未下载，云端也会自动从 Release 直链拉取！
rpgv prepare download-director

# 使用免费 Kaggle 双卡 T4×2 一键跑完「蒸馏场景导演 SLM + 情感模型」并自动写回数据库（仅上传几 MB 文本！）
rpgv kaggle director my_game --cleanup

# 若本地有 NVIDIA GPU（8GB+ 自动 4-bit / 12GB+ 原生 BF16/FP16）也可直接本地跑：
rpgv local director my_game
```

- 预训练 LoRA 权重已发布在 [GitHub Releases (`models-director-v2`)](https://github.com/polybeta2/RPGMaker-Voice/releases/tag/models-director-v2)（SHA256 校验，免费直链分发），默认安装目录为 `models/scene_director_lora/`（附带 `director_meta.json` 自动识别底座模型）；训练与对比脚本位于 [kaggle/train_scene_director/train_director.py](kaggle/train_scene_director/train_director.py) 与 [scripts/run_autodl_director_bakeoff.py](scripts/run_autodl_director_bakeoff.py)。
- 本地小模型无需 PyTorch/GPU，默认内置日语韵律规则引擎即可直接运行；若安装 `pip install -e ".[local-style]"` 并放入 `models/universal_style_ja/model_int8.onnx`（训练脚本见 [kaggle/train_universal_style/train.py](kaggle/train_universal_style/train.py)），会自动启用 **ModernBERT-30m INT8 ONNX** 神经情感分类器。

---

## 🎮 注入游戏与主角独立静音开关

```bash
# 注入语音包，并为主角指定独立静音开关（支持传 speaker_id 或角色名）
rpgv inject my_game --protagonist "鲁卡"

# 如希望进游戏默认静音主角（增强代入感），追加 --mute-protagonist
rpgv inject my_game --protagonist "鲁卡" --mute-protagonist

# 随时一键无损卸载并字节级还原原版脚本
rpgv uninstall my_game
```

**游戏内快捷键**：
- **`F5`**：单独开关主角语音（开启 / 关闭）
- **`F7`**：全局静音 / 恢复全部 AI 语音
- **`F8`**：循环切换语音音量（`100% / 75% / 50% / 25%`）
- VX Ace 游戏还可在 **系统设置 → 音量设置** 中直接可视化调整 `AI语音` 音量与 `主角语音` 开关。

---

## 🤖 MCP Server（与 AI Agent 协同）

在任意支持 MCP 的客户端中配置 stdio 服务即可让 AI 协助完成解包、角色分析、试听与合成：

```json
{
  "mcpServers": {
    "rpgmaker-voice": {
      "command": "python",
      "args": ["-m", "rpgv", "mcp"],
      "cwd": "<path-to-RPGMaker-Voice>"
    }
  }
}
```

---

## 🧪 运行测试

```bash
pip install -e ".[dev]"
pytest -q
```

---

## 📄 开源协议与致谢

- 本项目基于 [MIT License](LICENSE) 开源。
- 语音合成引擎基于 [Aratako/Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server) 与 Irodori-TTS v5 模型。
- 游戏资源解密可选集成 [LynxShu/RPGMakerDecrypter](https://github.com/LynxShu/RPGMakerDecrypter)（MV/MZ）与 [uuksu/RPGMakerDecrypter](https://github.com/uuksu/RPGMakerDecrypter)（XP/VX/VXAce）。
- 请仅将本项目用于你合法拥有的游戏副本的个人体验增强，遵守原游戏与模型许可协议。
