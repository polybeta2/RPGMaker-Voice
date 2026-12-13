# 🎙️ RPGMaker-Voice

**面向 RPG Maker（XP / VX / VX Ace / MV / MZ）的全流程 AI 配音工作台、CLI 与 MCP 服务。**  
基于 [Aratako/Irodori-TTS v5](https://github.com/Aratako/Irodori-TTS-Server)（`v5-Small` 选角锁声 + `v5-Small-MF` 4 步高速全量合成），**同时支持本地 NVIDIA 显卡直跑与 Google Colab 云端 GPU 加速**，提供可视化 Web Studio、0 Token 本地情感语气小模型、非破坏性游戏注入与 Galgame 风格主角独立静音开关。

> **End-to-end AI voice-acting studio & CLI for RPG Maker games.** Supports **both local NVIDIA GPUs (12GB+ VRAM / LAN / Docker)** and **Google Colab GPUs (L4 / A100 / G4)**, dual-mode emotion tagging (0-cost local ONNX small model or LLM API), non-destructive MV/MZ/VX Ace injection, and an in-game protagonist voice mute toggle (`F5` + Sound Config UI).

---

## ✨ 核心特性

- **🎮 全引擎非破坏性解包与注入**
  - 原生支持 RPG Maker **MV / MZ**（JSON）与 **VX Ace / VX / XP**（纯 Python Ruby Marshal 4.8 二进制安全读写），只读提取地图事件、公共事件、敌群战斗台词及自定义脚本台词（如 `Word#execute`）。
  - 兼容原版日文、双目录日汉对齐、以及 **MTool 汉化映射反查**（通过事件坐标 `loc_key` + 中日双语哈希 `by_hash` 双重匹配）。
  - 注入绝不修改原始地图/事件文件，首次注入自动备份 `.rpgv.bak`，随时支持字节级一键无损还原（`rpgv uninstall`）。
  - **VX Ace 超大型游戏优化**：同时生成 C 原生秒载索引 `Data/voice_manifest.rvdata2`（25 万句加载 < 0.5s，彻底避免 RGSS3 解析大 JSON 卡死），自动识别自定义 `rgss_main` 启动入口（兼容 WF-RGSS Exit-EX 等魔改 `×Main` 框架）。
- **🖥️ 双算力后端：本地显卡直跑 & Google Colab 云端加速**
  - **本地 GPU（无需 Colab）**：内置 `rpgv local` 管理器，自动检测本机 NVIDIA 显卡与显存并匹配最优 `max_batch` / 并发数（支持 RTX 3060 12GB / 3090 / 4080 / 4090 / 5090 / A6000 等），支持一键安装/启停本地 `Irodori-TTS-Server`，也支持 `--tts-url` 或 `rpgv local connect` 直连局域网 / Docker / RunPod / Vast.ai 服务。
  - **Google Colab 云端 GPU**：面向无高端显卡用户，支持无状态 HTTPS-REST 分块守护进程、双缓冲流水线重叠下载、`/files/` 原始二进制分片直传、12 分钟防回收保活、以及 `G4 → A100-80GB → A100-40GB` 自动抢卡与双卡首尾相向零重复并行合成。
- **🎭 两阶段音色锁定 + 语气情感标注双方案**
  - **两阶段一致性**：先用 `v5-Small` 生成多候选试听并锁定角色参考 WAV，再用 `v5-Small-MF`（4-step MeanFlow）全量克隆合成，确保数万句长篇 RPG 音色不漂移。
  - **台词加语气双模式可选**：
    1. **本地内置小模型（0 Token · 极速）**：CPU 运行日语情感小模型（`ModernBERT-30m` INT8 ONNX）+ 日语韵律结构规则 + 可选蒸馏模型，无需 API Key 即可秒级为万句台词自动生成 `style_caption` 与 Irodori-TTS 情感标签，且 100% 严格保留日文原文。
    2. **LLM API 模式**：支持任意 OpenAI 兼容接口或 Gemini（含多模态立绘分析），适合对重点剧情/主角台词做更细腻的上下文润色。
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

# （可选）如需使用 Google Colab 云端算力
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

## ⚡ 算力方案选择：本地 GPU vs Google Colab

### 方案 A：本地 NVIDIA 显卡直跑（推荐有 12GB+ 显存用户，完全免费无需 Colab）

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

### 方案 B：Google Colab 云端 GPU（适合轻薄本 / 无独显用户）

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

## 🎭 台词情感/语气标注：本地小模型 vs AI API

在进入全量合成前，你可以自由选择是否为台词添加语气描述与 Irodori-TTS 情感标签：

| 方案 | 命令 / Web UI 入口 | 费用 | 速度 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **① 本地内置小模型（推荐）** | `rpgv style local <slug>` / Web UI「本地小模型加语气」 | **0 Token** | 极速（纯 CPU） | 全量万句级 RPG 批量加语气、R18 无审查拒答风险 |
| **② LLM API** | `rpgv script <slug> --mode annotate_style` / Web UI「AI API 加情感标签」 | 按 Token 计费 | 取决于并发 | 重点主线/主角台词精细化上下文润色 |

- 本地小模型无需 PyTorch/GPU，默认内置日语韵律规则引擎即可直接运行；若安装 `pip install -e ".[local-style]"` 并放入训练好的 `models/universal_style_ja/model_int8.onnx`（训练脚本见 [kaggle/train_universal_style/train.py](kaggle/train_universal_style/train.py)），会自动启用 **ModernBERT-30m INT8 ONNX** 神经情感分类器。
- 你也可以从已有标注蒸馏出轻量级专属小模型：`rpgv style train <slug>`。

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
