# 🎙️ RPGMaker-Voice

**面向 RPG Maker（XP / VX / VX Ace / MV / MZ）的全流程 AI 配音工作台、CLI 与 MCP 服务。**  
基于 [Aratako/Irodori-TTS v5](https://github.com/Aratako/Irodori-TTS-Server)（`v5-Small` 选角锁声 + `v5-Small-MF` 4 步高速全量合成），**原生支持五大算力渠道并可多节点零重复并行**：**本地 NVIDIA 显卡**、**AutoDL / 任意 SSH 云端高速显卡（RTX 4090 实测 115×–169× RTF，~¥2/小时）**、**免费 Kaggle 双卡 T4×2（每周 30h 免费）**、**Google Colab CLI（L4 / A100 / G4）**、以及 **Google Colab Web 高速桥接 + Drive 算传解耦（A100-80GB `8×32 + BDec=1` 满血实测提速 +24%）**；配套可视化 Web Studio、0-Token 蒸馏场景导演防跳戏语气标注、非破坏性游戏注入与 Galgame 风格主角独立静音开关。

> **End-to-end AI voice-acting studio, CLI & MCP server for RPG Maker games.** Supports **Local NVIDIA GPUs (12GB+ VRAM)**, **AutoDL / Generic SSH Linux GPUs (RTX 4090 empirically 115×–169× RTF, ~¥2/hr)**, **Free Kaggle Dual-T4 (`T4×2`, 30h/week)**, and **Google Colab GPUs (L4 / A100 / G4)** running concurrently with zero duplicate synthesis via SQLite shard leasing, distilled 0-Token Scene Director emotion tagging, non-destructive MV/MZ/VX Ace injection, and an in-game protagonist voice mute toggle (`F5` + Sound Config UI).

> [!TIP]
> ### 🤖 强烈建议与 AI Coding Agent 协作使用！
> 无论你是用 **Claude Code、Antigravity、Cursor、Windsurf** 还是任意支持 **MCP (`rpgv mcp`)** 的 Agent，都**强烈建议让 AI Agent 协同托管本工作流**：
> 1. **极低 Token 快速接手**：本项目自带 `GEMINI.md` 工程地图与 11 工具轻量化 MCP 服务，Agent 仅需极少 Token 就能读懂你的游戏进度、角色台词统计、立绘预览与算力配置，免去手动查文档和记命令。
> 2. **多节点编排与自动排障**：遇到 SSH 断连续传、多卡分片均衡、远端依赖/权重镜像切换或大游戏异常行补漏时，Agent 可直接监控日志并自动处理。
> 3. **核心价值——按量计费“看门狗”防超限**：使用 **AutoDL / Colab** 等按时计费 GPU 时，跑完后哪怕忘关几小时就会白白烧钱（尤其 AutoDL 容器内 `shutdown` **不会**停止宿主机计费，必须手动去控制台点关机）。让 Agent 定时巡检进度并在完工瞬间第一时间提醒/停机，能把几十万句重型 RPG 的云端算力费压到几块钱以内、杜绝超限风险！

---

## ✨ 核心特性

- **🎮 全引擎非破坏性解包与注入**
  - 原生支持 RPG Maker **MV / MZ**（JSON）与 **VX Ace / VX / XP**（纯 Python Ruby Marshal 4.8 二进制安全读写），只读提取地图事件、公共事件、敌群战斗台词及自定义脚本台词（如 `Word#execute`）。
  - 兼容原版日文、双目录日汉对齐、以及 **MTool 汉化映射反查**（通过事件坐标 `loc_key` + 中日双语哈希 `by_hash` 双重匹配）。
  - 注入绝不修改原始地图/事件文件，首次注入自动备份 `.rpgv.bak`，随时支持字节级一键无损还原（`rpgv uninstall`）。
  - **VX Ace 超大型游戏优化**：同时生成 C 原生秒载索引 `Data/voice_manifest.rvdata2`（25 万句加载 < 0.5s，彻底避免 RGSS3 解析大 JSON 卡死），自动识别自定义 `rgss_main` 启动入口（兼容 WF-RGSS Exit-EX 等魔改 `×Main` 框架）。
- **🖥️ 四算力渠道 + SQLite 分片租约零重复并行**
  - **本地 NVIDIA 显卡直跑（免费 · 零传输）**：内置 `rpgv local` 管理器，自动检测显存并匹配最优 `max_batch` / 并发数，默认启用 `fast_runtime_patch` 零损加速（Turing 显卡自动启用原生 `FP16/FP16` Tensor Core），并支持 `--tts-url` / `rpgv local connect` 直连局域网 / Docker / RunPod / Vast.ai 服务。
  - **AutoDL / 通用 SSH 云端高速显卡（🔥 大型 RPG 性价比之王）**：内置 `rpgv autodl` 与 Web Studio 可视化面板，直接粘贴 AutoDL SSH 指令即可全自动跑完。采用 **4 路并行 128kbps Opus 音色秒传**（1,444 个参考音色从 `657 MiB / 22 分钟` 压到 **`117 MiB / 51 秒`**，续跑零重传）、`HF_XET_HIGH_PERFORMANCE` 权重缓存直用、以及 **每 2,000 句边算边拉入本地 SQLite**。RTX 4090 (`4×12`) 实测 **`115×–169× RTF`（25–33 句/秒）**，17.2 万句（~250 小时语音）仅需 **~2 小时 / ~¥4**！
  - **Kaggle 免费双卡 T4×2（免费主力 · 每周 30h 免费）**：通过官方 `Kaggle CLI` 推送私密 Dataset + 私密 `--accelerator NvidiaTeslaT4` Kernel。配音启用 `4×12` 原生 **`FP16/FP16`**（实测 **`5.88 句/秒` / `34.1× RTF`**）；场景导演采用 **多卡 `llama.cpp` GGUF + CUDA ONNX 加速（较初版提速 3.2×）**。离线/合盖不中断。
  - **Google Colab 云端 GPU（L4 / A100 / G4）**：L4 经 11 轮实测调优至 **`6.58 句/秒` / `38.0× RTF`**（`3×12` + `fast_runtime_patch` + `128`-frame 分桶 + `60 dB SNR` `fp16` DACVAE，较上游基线提速 **2.79×**），支持自动抢卡与停机保护。
  - **多节点协同零重复（SQLite `synth_leases`）**：可同时开启 **AutoDL + Kaggle T4×2 + Colab + 本地 GPU** 并行合成同一游戏，SQLite 租约自动隔离各节点分片，零重复浪费、异常中断自动回滚。
- **🎭 两阶段音色锁定 + 四档场景级防跳戏语气标注**
  - **两阶段一致性**：先用 `v5-Small` 生成多候选试听并锁定角色参考 WAV，再用 `v5-Small-MF`（4-step MeanFlow）全量克隆合成，确保数万句长篇 RPG 音色不漂移。
  - **台词加语气四模式可选**：
    1. **蒸馏场景导演 SLM + CUDA ONNX（强烈推荐 · 0 API Token）**：基于 2,519 组 Thinking-Teacher 蒸馏数据在 RTX 5090 上训练的专用日语剧情导演 LoRA（胜出模型 **`Qwen/Qwen3.5-4B v2` LoRA**，Apache 2.0，248 MB），支持 **免费 Kaggle 双卡 T4×2（GGUF 3.2× 加速）/ Colab / 本地 GPU** 一键批量生成场景级 Beat Map，彻底消除外接 LLM API 费用（仅需上传几 MB 压缩文本）。
    2. **本地内置小模型（0 Token · 纯 CPU 极速）**：CPU 运行 `ModernBERT-30m` INT8 ONNX + 场景平滑与日语韵律规则，无 GPU 也能秒级标注万句台词。
    3. **外部 LLM 场景导演混合模式**：Token 省 10–20 倍。
    4. **外部 LLM API 全量精标**：支持任意 OpenAI 兼容接口或 Gemini（含多模态立绘分析）。
- **🔇 Galgame 风格游戏内控制与主角独立静音**
  - **`F5`**：单独开关**主角配音**（关闭主角语音以提升代入感，且翻到主角台词时自动打断上一角色余音）。
  - **`F7`**：一键静音 / 恢复全部 AI 语音；**`F8`**：循环调节语音音量（`100% / 75% / 50% / 25%`）。
  - VX Ace 内置右上角悬浮提示条、偏好持久化（`Data/rpgvoice_prefs.txt`），并自动无缝集成到游戏内 `Window_SoundConfig` 音量设置菜单。
- **🌐 三合一交互：Web Studio + CLI + MCP Server**
  - 可视化 5 阶段 React Web Studio（`rpgv ui`，`http://127.0.0.1:8765`），内置本地 GPU / AutoDL SSH / Kaggle T4×2 / Colab 全部算力面板与实时进度。
  - 完整 Click 命令行（`rpgv`）与 11 工具 `FastMCP` 协议服务（`rpgv mcp`），开箱即连 AI Coding Agent。

---

## 📊 实战验证规模

已在 **25 万+ 句对话、1,444 位角色**的超重型 RPG Maker VX Ace 长篇 RPG 上完成**两代全流程实战验证**：
- **全量蒸馏场景导演标注（0 API 费主力）**：完成 **`9,706` 场戏**（`8,372` 独立场景 + `1,334` 零成本复用）、**`39,008` 条场景节拍（Beats）** 与 **`252,242` 句 CUDA ONNX 情感分布**，本地 71 秒极速融合（`3,551 句/秒`），产出 **`79,898` 种不重复日语场景语气标签**（`0` 空标签、`0` 简体中文泄漏）。
- **AutoDL RTX 4090 全量重配实测**：针对语气升级后的 **`172,862` 组唯一台词（~250 小时语音）**，单张 RTX 4090（`4×12` 实例）在 Wave 1（85,000 句）跑出 **`32.75 句/秒` / `115.3× RTF`**（`43 分 16 秒` 产出 `83.1 小时` 音频，成功率 **`99.998%`**），Wave 2 长台词段稳态飙至 **`137×–169.4× RTF`**，全程显存稳定在 `18.4 / 24.5 GB`、温度 `51–52°C`，总耗时仅约 **2 小时**、云算力花费仅约 **4 元人民币**。
- **实机验证**：总音频体量约 `9.4+ GB`（`-16 LUFS` 响度均衡 Ogg Vorbis），实机秒载（`<0.5s`）、MTool 兼容及主角 `F5` 独立开关均验证通过。

---

## 🚀 快速开始

### 1. 环境准备

- **Python 3.11+**
- **FFmpeg**（已加入系统 `PATH`，用于静音裁剪、`-16 LUFS` 响度标准化、Opus 音色快传与 `.ogg` 转码）
- **Node.js 20+**（仅构建 Web Studio 前端时需要）
- **uv**（使用本地 GPU 自动安装 `Irodori-TTS-Server` 时推荐安装：[docs.astral.sh/uv](https://docs.astral.sh/uv/)）

```bash
git clone https://github.com/polybeta2/RPGMaker-Voice.git
cd RPGMaker-Voice

# 安装核心依赖
pip install -e .

# （推荐）安装本地 0-Token 语气小模型运行时依赖
pip install -e ".[local-style]"

# （按需安装算力后端依赖）
pip install -e ".[ssh]"     # AutoDL / 任意 SSH Linux GPU 高速流式节点 (paramiko)
pip install -e ".[kaggle]"  # 免费 Kaggle 双卡 T4×2 (每周 30h 免费)
pip install -e ".[colab]"   # Google Colab GPU (L4 / A100 / G4)

# 构建 Web Studio 前端
cd web && npm install && npm run build && cd ..

# 复制环境变量模板（按需填写 HF_TOKEN 或 LLM API Key，本地小模型无需 Key）
cp .env.example .env
```

### 2. 启动可视化工作台（或交由 AI Agent 协作托管）

```bash
python -m rpgv ui
# 浏览器自动打开 http://127.0.0.1:8765
```

按顶部 5 个阶段依次操作即可：**① 解包与资产 → ② 角色分析 → ③ 角色筛选 → ④ 试听锁音色 → ⑤ 语气标注、全量合成与注入**。

---

## ⚡ 算力方案与消费级显卡配音速度参考

### 四大云端 / 本地算力方案对比（`v5-Small-MF` + `fast_runtime_patch` + `fp16` DACVAE）

| 算力方案 | 费用参考 | 实测吞吐与 RTF | 加速引擎与实例配置 | 适用场景 |
| :--- | :--- | :---: | :--- | :--- |
| **本地 NVIDIA 显卡** | **免费** | 见下方消费级显卡表 | `fast_runtime_patch` + `fp16` DACVAE（Turing 自动 `fp16/fp16`） | 有 12GB+ 独显首选，零网络传输 |
| **AutoDL / SSH RTX 4090** | **~¥2.0 / 小时** | **`25–33 句/秒`（`115×–169× RTF`）** | `4×12` 多实例 + `bf16/fp16` + 4 路 Opus 快传 + 流式拉包 | **🔥 万句~数十万句重型 RPG 首选（17万句≈2h / ¥4）** |
| **Kaggle 双卡 T4×2** | **每周 30h 免费** | **`5.88 句/秒`（`34.1× RTF`）** | `4×12` 双卡原生 `fp16/fp16` Tensor Core | 零成本主力、合盖离线跑、免费场景导演 |
| **Colab L4 (24GB)** | ~1.7 CU/hr | **`6.58 句/秒`（`38.0× RTF`）** | `3×12` + `bf16/fp16`（较上游基线 **2.79×**） | 交互式选角试听 + 中等规模合成 |
| **Colab A100-80GB** | ~10–15 CU/hr | **`14–19 句/秒`（`93×–115× RTF`）** | `8×32` + `BDec=1`（39.9GB 显存，较 `4×16` **+24%**） | 3.6万句实测 `93.3×` (`4×16`)；推荐「GPU 写 Drive → 秒关机 → 本地/低价 CPU 拉回」绕开隧道限速 |

> [!TIP]
> **Colab 高卡实用技巧（实测经验）**：
> 1. **算传解耦省点数**：Colab Web 端的 Cloudflare 免费隧道出口限速 ~`0.11 MB/s`，切勿让昂贵的 A100 空等下载！推荐 **GPU 算完每片直接写入 Google Drive → 完工立刻断连 A100**，再由本地浏览器或并行挂载一个极低价 Colab CPU 实例（~`0.07 CU/hr`）同步拉回。
> 2. **为什么 RTX 4090（`115–169×`）实测快过 A100-80GB（`93–115×`）？** `v5-Small-MF` 仅 0.5B 参数（`4×16` 只占 `15.4 GB`），Diffusion 多步小矩阵推理更吃高主频（4090 Ada `2.52 GHz` + `72 MB` L2 vs A100 Ampere `1.41 GHz` + `40 MB` L2）；开启 **`8×32 + IRODORI_FAST_BATCH_DECODE=1`** 可将 A100-80GB 显存利用推至 `39.9 GB` 并提速 **`+24%`**。

### 🎮 消费级显卡配音速度对照表（以 RTX 4090 实测为锚点）

> 下表中 **RTX 4090 / Colab L4 / Kaggle T4×2** 为本项目大规模真实游戏台词实测数据；其余消费级显卡为基于同引擎（`v5-Small-MF` + `fast_runtime_patch` + `fp16` DACVAE）的显存与算力推算参考，实际句/秒会随台词平均时长浮动（短句句/秒更高，长句 RTF 更高）。

| 消费级显卡 | 显存 | 推荐配置（单卡实例×Batch） | 吞吐参考（句/秒） | 实时倍率（RTF） | 1 万句预估 | 10 万句预估 | 数据来源 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 5090** | 32 GB | `4×16` (`bf16/fp16`) | `~35–45 句/秒` | `~155×–210×` | `~4 分钟` | `~42 分钟` | 架构推算 |
| **🏆 RTX 4090** | **24 GB** | **`4×12` (`bf16/fp16`)** | **`25–33 句/秒`** | **`115×–169×`** | **`~5–6 分钟`** | **`~55–65 分钟`** | **✅ 17.2万句实测** |
| **RTX 4080 / 5080** | 16 GB | `2×12` (`bf16/fp16`) | `~18–24 句/秒` | `~85×–115×` | `~8 分钟` | `~1.3 小时` | 算力推算 |
| **RTX 3090 / 3090 Ti** | 24 GB | `4×12` (`bf16/fp16`) | `~15–20 句/秒` | `~70×–95×` | `~9 分钟` | `~1.5 小时` | 算力推算 |
| **RTX 4070 Ti / 4070 Super** | 12 GB | `2×10` (`bf16/fp16`) | `~12–16 句/秒` | `~55×–75×` | `~12 分钟` | `~2.0 小时` | 算力推算 |
| **RTX 3080 Ti / 4070** | 12 GB | `2×10` (`bf16/fp16`) | `~10–14 句/秒` | `~48×–65×` | `~14 分钟` | `~2.3 小时` | 算力推算 |
| **RTX 3060 12G** | 12 GB | `1×6` / `2×6` (`bf16/fp16`) | `~5–7 句/秒` | `~25×–35×` | `~28 分钟` | `~4.6 小时` | 算力推算 |

---

### 方案 A：本地 NVIDIA 显卡直跑（推荐有 12GB+ 显存用户，完全免费）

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
> ```bash
> rpgv local connect --url http://127.0.0.1:8088 --mode synth
> # 或在单条命令中直连：
> rpgv synth my_game --tts-url http://127.0.0.1:8088 --concurrency 24
> ```

### 方案 B：AutoDL / 通用 SSH 云端高速显卡（🔥 重型 RPG 最快最省心 · RTX 4090 ~¥2/h）

租用一台 **AutoDL RTX 4090（推荐基础镜像 `PyTorch 2.8.0 / Python 3.12 / CUDA 12.8`）** 后，无需手工配置任何环境，直接粘贴控制台里的 SSH 登录指令即可：

1. 安装 SSH 后端依赖：`pip install -e ".[ssh]"`（可选在 `.env` 填入只读 `HF_TOKEN` 以防止匿名拉取权重限速）。
2. 在 **Web Studio（第 5 步「AutoDL / SSH 云端高速显卡节点」）** 或命令行一键探测并流式合成：

```bash
# 推荐把密码放入当前终端临时环境变量（不会写入任何日志或状态文件）
# PowerShell: $env:AUTODL_SSH_PASSWORD = "你的SSH密码"
# Bash:       export AUTODL_SSH_PASSWORD="你的SSH密码"

# 1. 探测远端显卡、显存、已缓存音色数与推荐并发
rpgv autodl probe --ssh "ssh -p 12345 root@connect.example.seetacloud.com"

# 2. 一键全量流式合成（shard-size 0 = 自动认领全部剩余未租约台词；4路 Opus 秒传音色；每 2000 句边算边入库）
rpgv autodl synth my_game --ssh "ssh -p 12345 root@connect.example.seetacloud.com" --shard-size 0 --order asc

# 如中途本地断网，随时一键断点续传（不重传音色与权重）
rpgv autodl synth my_game --ssh "ssh -p 12345 root@connect.example.seetacloud.com" --resume

# 如需中途手动中止并释放 SQLite 租约
rpgv autodl stop my_game --ssh "ssh -p 12345 root@connect.example.seetacloud.com"
```

> [!WARNING]
> **AutoDL 停机计费关键提醒**：在 AutoDL 等 Docker 容器算力平台上，容器内关闭进程或执行 `shutdown` **不会停止宿主机按时计费**！全部合成完成后，**请务必立即前往 AutoDL 网页控制台手动点击【关机】**（或交由 AI Agent 托管巡检，完工第一时间提醒你关机）。

### 方案 C：Kaggle 免费双卡 T4×2（免费主力 · 每周 30 小时免费 · 可多节点并行）

1. 安装并登录 Kaggle CLI（`pip install -e ".[kaggle]"`，确保 `kaggle config view` 显示已认证用户名）。
2. 在 Web Studio（第 5 步「Kaggle 免费双卡 T4×2 算力节点」）或命令行一键提交分片：

```bash
# 查看 Kaggle CLI 认证、远端任务状态与当前 SQLite 分片租约
rpgv kaggle status my_game

# 方式 1：全自动闭环（租约分片 → 上传私密数据集 → 推 T4×2 Kernel → 轮询 → 自动下载导入）
rpgv kaggle synth my_game --shard-size 4000 --loop-all --cleanup

# 方式 2：异步提交分片（可与 AutoDL / Colab / 本地 GPU 同时并跑！SQLite 租约自动隔离零重复）
rpgv kaggle submit my_game --shard-size 10000 --order desc
rpgv autodl synth my_game --ssh "ssh -p ... root@..." --order asc
rpgv kaggle pull my_game --cleanup
```

### 方案 D：Google Colab 云端 GPU（L4 / A100 / G4，支持自动抢卡）

1. 安装并登录 `google-colab-cli`（`pip install -e ".[colab]"` && `colab auth login`）。
2. 在 `.env` 中填入只读权限的 `HF_TOKEN`（免 Google Drive OAuth 弹窗，直接高速拉取模型至 Colab NVMe）。

```bash
# 阶段 4：启动 Colab L4 (Cast 模式)
rpgv cloud start --mode cast --gpu L4
rpgv cast generate my_game --candidates 2

# 阶段 5：复用 L4 切 Synth 模式，或使用远程分片合成 (G4 -> A100-80GB -> A100-40GB -> L4)
rpgv cloud synth-remote my_game --gpu-chain L4 --order asc

# 务必确认停机停止计费
rpgv cloud stop
```

### 方案 E：Google Colab Web 高速桥接 + Drive 算传解耦（🔥 网页端高优抢 A100 / G4 主力方案 · 全栈接入 CLI / REST / Web UI / MCP）

网页端 Colab Web 抢 A100 / G4 的优先级显著高于 `colab-cli`（**实战技巧：选 G4 常自动回退到 A100 而非 L4**），但裸用单条 `trycloudflare.com` 上传原始 WAV 会撞 100 MB 上限，且回传 GB 级音频会被 Cloudflare 限速在 ~`0.11 MB/s` 导致昂贵 GPU 空转烧 CU。内置的 **`rpgv colab-web`**（方案 E）已实现 **CLI + REST + Web Studio UI + MCP 全栈打通**，彻底解决上传、算力与回传三大瓶颈：
- **满血 GPU 自动调优**：检测到 A100-80GB / G4 自动启 **`8×32 conc=256 + IRODORI_FAST_BATCH_DECODE=1`**（实测 `39.9 GB` 显存、较 `4×16` 再提速 **`+24%`**）；A100-40GB 自动启 **`4×32 + BDec=1`**（配合长度分桶 LPT 排序实测 **`90×+ RTF`**）；L4/T4 保持 Pareto 最优配比。
- **上传体积骤降 5.6×–10× + 浏览器直传兜底 (`browser-drop`)**：仅编码当前分片缺失的角色参考音为 48kHz 128kbps Opus（`<spk>_<sha12>` 哈希去重零重传）+ gzip 台词，经 **N 路 `cloudflared --protocol http2`** 4 MiB SHA256 分片断点续传；若隧道仍慢，可切 `--upload-mode browser-drop` 拖 1 个紧凑 `.tar` 进 `/content/rpgv_drop/` 直走 Google GCP 边缘。
- **🔥 Google Drive 算传解耦（`--download-mode drive`，大任务强烈推荐省 CU）**：GPU 合成完毕后 **~15 秒直接打包成 `rpgv_export_<job_id>.tar` 写入 Google Drive → 立刻断开并删除 Colab 运行时停计费** → 本机浏览器满速拉回 → `rpgv colab-web import-bundle`（或 Web Studio / MCP）一键校验导入本地数据库与 `audio/`！
- **📊 三端实时进度可视化（不再只能靠 AI Agent 查询）**：
  - **Web Studio 实时合成监控台 (`rpgv ui`)**：第 5 步顶部与全局 TopBar 自动展示进度条、成功/失败数、实时速率（句/秒）、RTF 倍率、预计剩余时间（ETA）、已产分片体积与 **SVG 吞吐趋势折线图**；**即使任务由命令行或 AI Agent 发起，打开 `http://127.0.0.1:8765` 也会自动同步实时进度**，Drive 打包完成后弹出绿色停计费提示。
  - **Colab Notebook 单元格直显**：桥接脚本每 15 秒在 Colab 单元格内打印进度条、速率、RTF、分片数与 ETA，完工输出醒目的 `DRIVE_EXPORT_OK` 与停计费提醒。
  - **CLI 终端实时刷新**：`rpgv colab-web synth` 终端同步滚动输出进度条与 ETA。

```bash
# 1. 打印（或在 Web Studio 一键复制）单单元格 Colab Web 启动代码（大任务推荐加 --drive-offload 自动挂载 Drive）
rpgv colab-web cell --tunnels 3 --protocol http2 --drive-offload

# 2. 把 Colab 输出的 COLAB_WEB_TOKEN 写入当前终端环境变量（不落盘）
# PowerShell: $env:COLAB_WEB_TOKEN = "粘贴Token"
# Bash:       export COLAB_WEB_TOKEN="粘贴Token"

# 3. 探测 GPU、BDec 加速、Drive 挂载、缓存音色数与每条隧道延迟
rpgv colab-web probe --urls "https://a.trycloudflare.com,https://b.trycloudflare.com,https://c.trycloudflare.com"

# 4. 启动合成：
#    方式 A（大任务省 CU 推荐）：--download-mode drive，GPU 算完即打包进 Drive 并提示立即关机
rpgv colab-web synth my_game --urls "https://a.trycloudflare.com,https://b.trycloudflare.com,https://c.trycloudflare.com" --download-mode drive --shard-size 0 --order asc
#    方式 B（中小任务全自动流式回传）：--download-mode tunnel（支持 Range 206 断点续传；如需浏览器直传上传加 --upload-mode browser-drop）
rpgv colab-web synth my_game --urls "https://a.trycloudflare.com,https://b.trycloudflare.com,https://c.trycloudflare.com" --download-mode tunnel --shard-size 0 --order asc

# 5. （可选应急逃生）若以 tunnel 模式启动但回传过慢，随时将远端已完成分片一键转存至 Drive 并关机
rpgv colab-web export-drive my_game

# 6. 从 Google Drive 浏览器高速下载 rpgv_export_xxx.tar 到本地后，一键校验导入数据库与 audio/（自动释放租约）
rpgv colab-web import-bundle my_game "E:\Downloads\rpgv_export_xxx.tar"

# 7. 中途安全停止（先确认杀死远端进程再释放租约；完成后务必在 Colab 网页断开并删除运行时停计费）
rpgv colab-web stop my_game
```

> **全栈入口一览**：
> - **Web Studio**：第 5 步「方案 E · Colab Web 高速桥接」卡片（一键复制带 Drive 挂载的 Cell、探测隧道、切换隧道/Drive 解耦回传、紧急转存 Drive、以及底部「离线包一键导入」）。
> - **REST API**：`GET /api/colab-web/cell`、`GET /api/colab-web/status`、`POST /api/colab-web/probe`、`POST /api/workspaces/{slug}/colab-web/{pack,synth,export-drive,import-bundle,stop}`。
> - **MCP (`cloud_control`)**：`colab_web_cell`、`colab_web_probe`、`colab_web_pack`、`colab_web_status`、`colab_web_export_drive`、`colab_web_import_bundle`、`colab_web_stop`。

---

## 🎭 台词情感/语气标注：蒸馏场景导演 SLM vs 本地小模型 vs AI API

在进入全量合成前，你可以按需选择以下四种场景级防跳戏语气标注方案：

| 方案 | 命令 / Web UI 入口 | 费用 | 速度 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **① 蒸馏场景导演 SLM（推荐 · 0 API 费）** | `rpgv kaggle direct <slug>` / `rpgv cloud director` / `rpgv local director` | **0 Token**（Kaggle 免费 T4×2 / 本地 GPU） | **3.2× T4×2 GGUF 加速** / `204 tok/s`（5090） | 全量万句级 RPG 场景级导演防跳戏 + R18 无拒答 |
| **② 本地内置小模型（纯 CPU）** | `rpgv prepare auto-style <slug>` / Web UI「本地小模型加语气」 | **0 Token** | 极速（纯 CPU） | 无 GPU 环境快速批量加语气 |
| **③ 外部 LLM 导演混合模式** | `rpgv prepare hybrid-style <slug>` / Web UI「场景导演混合加语气」 | 省 10–20× Token | 取决于并发 | 兼顾质量与成本的 API 方案 |
| **④ 外部 LLM API 全量精标** | `rpgv prepare annotate <slug>` / Web UI「AI 场景精标」 | 按 Token 计费 | 取决于并发 | 重点主线剧情精细化上下文润色 |

### 🎬 蒸馏场景导演 SLM 实测战报（RTX 5090 BF16 LoRA，95 场景留出评测集）

训练集为 Thinking-Teacher 蒸馏剧情窗口（`max_seq_len=6144` 零截断，`r=32, α=64` 纯 BF16 LoRA）；**v2 正式版**引入 **P0（`max_new_tokens=2048` + 截断 JSON Beat 抢救 + R18 ONNX 软校准）** 与 **P1（因果 Mood-First Micro-CoT 键序 + R18 稀有情绪均衡过采样）**，在 R18 评测集上**全面反超外部 `DeepSeek-V4.1-Flash` API**；云端推理采用 **多 GPU `llama.cpp` GGUF + CUDA ONNX** 实测在 Kaggle 双 T4 上再提速 **3.2×**：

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

# 使用免费 Kaggle 双卡 T4×2（llama.cpp GGUF + CUDA ONNX 3.2x 加速）一键跑完导演+情感并自动写回数据库
rpgv kaggle direct my_game --cleanup

# 若本地有 NVIDIA GPU（8GB+ 自动 4-bit / 12GB+ 原生 BF16/FP16）也可直接本地跑：
rpgv local director my_game
```

- 预训练 LoRA 权重已发布在 [GitHub Releases (`models-director-v2`)](https://github.com/polybeta2/RPGMaker-Voice/releases/tag/models-director-v2)（SHA256 校验，免费直链分发），默认安装目录为 `models/scene_director_lora/`；训练与对比脚本位于 [kaggle/train_scene_director/train_director.py](kaggle/train_scene_director/train_director.py) 与 [scripts/run_autodl_director_bakeoff.py](scripts/run_autodl_director_bakeoff.py)。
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

## 🤖 与 AI Agent 协作（MCP Server 配置）

强烈建议把本仓库交给支持 MCP 的 AI Coding Agent（Claude Code / Antigravity / Cursor 等）协助推进。Agent 不仅能直接看立绘帮主角定声线、自动编排 AutoDL + Kaggle 多卡并行，还能充当**云端计费看门狗**，防止按时计费的 GPU 忘记关机或超限：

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

> **推荐对 Agent 说的第一句话**：  
> *“请先读一下项目根目录的 `GEMINI.md`，帮我为 `<游戏目录>` 初始化 RPGMaker-Voice 工作区、开一下 Web Studio，然后全程帮我盯住云端算力进度并在跑完时第一时间提醒我关机。”*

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
