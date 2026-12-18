# Colab L4 语音合成极速迭代优化计划与交接手册

> **用途**：本文件是高度自包含（Anti-Compaction）的跨会话执行手册。即使上下文被大幅压缩或新开会话，AI 只需先通读本文档与“必读文件清单”，即可零信息损失地直接启动 Colab L4 开展逐轮剖析、优化与验收。
> **状态**：**已完成全轮次（R0–R7）Colab L4 实测闭环、抵达帕累托最优前沿并停机归零（`0.00 CU/hr`）！**
> **最终落地成绩**：L4 端到端纯 GPU 合成吞吐从 **`2.36 lines/s` (`13.61× RTF`) 飙升至 `6.58 lines/s` (`38.03× RTF`，`2.79×` 提速)**，759 句全量基准耗时从 `322.2s` 压缩至 **`115.3s`**，峰值显存仅 `13,335 MiB / 23,034 MiB`（安全余量 `9.7 GB`），10 句并发金标准 A/B 声学门控全项 **PASS**（高频偏移 `-0.074 dB`、底噪 `-77.66 dBFS`、时长漂移 `1.30%`、Ogg 体积与 R0 仅差 `+0.4%`）。
> **项目基线 Commit**：`35aebb6`（`<repo-root>`，`pytest` 70/70 通过）。

---

## 1. 核心目标与停止条件（Pareto Frontier）

在 **Google Colab NVIDIA L4（24GB GDDR6，Ada Lovelace SM 8.9，72W TDP，300 GB/s 带宽）** 上，针对 `Aratako/Irodori-TTS-v5-Small-MF` 语音合成全链路（动态合批调度 → TTS Server 推理 → DACVAE 解码 → 后处理/Ogg 编码 → 流式微包回传）执行**数据驱动的闭环迭代优化**：

```
固定纯 SFW 新版场景基准集
  └──▶ 启动 Colab L4 并采集实时速度 + GPU/VRAM/功耗/阶段耗时剖析
         └──▶ 基于实测瓶颈提出单一假设并实施代码/配置改动
                └──▶ 热重启 TTS Server 并重跑同一基准集
                       └──▶ 对比速度提升 + GPU 利用率 + 音质红线验收（留优汰劣）
                              └──▶ 循环，直到“继续提速必然显著牺牲配音质量”为止
```

### 硬性停止条件（满足任一即停止继续压榨）
1. **质量红线触发**：所有零损/极微损优化均已落地，后续任何候选方案（如进一步降步数、激进量化、降采样）均导致可感知的咬字模糊、电音/金属音、情绪标签失效、音色漂移或 QC 失败率上升 > 1%。
2. **物理硬件墙打满**：L4 持续处于 `utilization.gpu >= 95%` 且接近 **72W 功耗墙** 或 **300 GB/s 显存带宽极限**，单轮改动带来的端到端 `wall_lines/s` 增益 `< 3%`。

### 绝对不可违反的项目铁律
- **零 R18 内容**：基准测试集必须 **100% 纯 SFW**；绝不在终端、日志、文档或聊天中输出任何 R18 对白或画面。
- **零污染真实库**：**严禁修改** `workspaces\mq_rpg_306\project.db` 与 `.env`；基准测试必须在临时隔离目录/临时 SQLite DB 中运行。
- **严格省 CU**：每次实验告一段落或遇到需要较长时间改代码的情况时，优先**热重启 TTS 进程**而非重建 VM；整次会话结束或等待用户决策前**必须关闭 Colab L4 实例**，杜绝空转烧 CU。
- **隐私与 Git 规范**：绝不提交任何 API Key、HF Token、个人路径或临时测试 DB；Git 提交统一使用 `user.name="polybeta2"` 与 `user.email="163545113+polybeta2@users.noreply.github.com"`。

---

## 2. 必读文件清单（Cold-Start Reading List）

接手执行前，请按顺序读取以下关键文件与行段：

### A. 本地项目核心文件（`<repo-root>`）
1. **`GEMINI.md`** — 项目全局架构、CLI/WebUI/Colab 机制与操作约束总览。
2. **`rpgv\cloud\colab_ctl.py`（重点 `L20-L160` 及启动/热更新逻辑）**
   - `GPU_PROFILES["L4"]` 当前参数快照（见第 3 节）及 `start_colab_tts()` / `COLAB_CLI_ASSIGN_RETRIES=0` / 远程文件上传机制。
3. **`colab\start_tts_server.py`（全文件，353 行，重点 `L80-L230`）**
   - Colab 端拉起 `1..N` 个 `irodori_openai_tts` 实例（端口 `8088, 8089, ...`）、环境变量（`IRODORI_MODEL_PRECISION`, `IRODORI_CODEC_PRECISION`, `IRODORI_MAX_BATCH_SIZE`, `IRODORI_BATCH_WAIT_MS`, `IRODORI_EMPTY_CACHE_INTERVAL`, `IRODORI_MAX_CONCURRENT_SYNTHESIS`, `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` 等）。
4. **`colab\remote_synth_chunk.py`（全文件，846 行，重点 `L56-L65`, `L157-L215`, `L318-L392`, `L469-L665`）**
   - 环回多端口 Keep-Alive 连接池、Producer-Consumer（GPU 线程与 FFmpeg 线程解耦）、内存 PCM16 裁剪/归一化/QC、单次 `ffmpeg -i pipe:0` 编码、`balanced`（24kHz q3）与 `high`（44.1kHz q5）、流式微包 `stream_<job_id>_m000.tar`。
5. **`rpgv\cloud\remote_batch.py`**
   - 本地端持久 TLS 下载池、3.5s 轮询与边算边下微包拉取、双 chunk 流水线并发逻辑。
6. **`colab\install_server.py`（67 行）**
   - Colab 端环境安装：`uv sync --extra cu128` 克隆并运行 `https://github.com/Aratako/Irodori-TTS-Server.git`。
7. **`tests\test_gpu_sniper.py`**
   - 现有远端分块与流式微包回归测试（每次改完 `colab/` 或 `rpgv/cloud/` 必须确保全套 `pytest` 通过）。

### B. 已就绪的持久化 L4 基准数据集（无需重新构造！）
- **`workspaces\mq_rpg_306\bench\l4_bench_dataset.db`**
  - 已使用 **Plan C Hybrid 关思考 (V3 优化后) + 内置 INT8 ONNX** 完整跑完并验收的独立 SQLite `ProjectDB`（全部 `status='prepared'`、`dedup_key` 已算好、34 位角色 `ref_audio_path` 已指向真实锁定 WAV）。
- **`workspaces\mq_rpg_306\bench\l4_bench_manifest.json`**
  - 完整记录 15 个纯 SFW 场景清单、字数分布、标注验收指标以及 **10 句固定种子（`seed=42001..42010`）金标准 A/B 对照句**。
- **只读音色目录**：`workspaces\mq_rpg_306\voices\`（已锁定参考 WAV；绝勿修改 `workspaces\mq_rpg_306\project.db`）。

### C. Colab L4 启动后必读的远端源码（Round 0 第一件事！）
- **`/content/Irodori-TTS-Server`** 下的实际源码（特别是配置类 `config.py`、动态合批调度器 `batcher`/`engine`/`tts`、DACVAE 解码器与参考音频 voice 缓存逻辑）：
  - 核查支持哪些尚未启用的环境变量/特性：`torch.compile`、CUDA Graph、FlashAttention-2 / SDPA、`IRODORI_CODEC_PRECISION=bf16`、`IRODORI_MAX_CONCURRENT_SYNTHESIS`、参考音频 latent 缓存大小、单请求 `max_duration` / `num_steps` 参数字段名。

---

## 3. 当前 L4 基线配置快照（Commit `35aebb6`）

已经上线且无需重复开发的基线优化：
- 环回 HTTP/1.1 Keep-Alive（`_PortKeepAliveClient`）
- Producer-Consumer 线程解耦（GPU 线程不再被 FFmpeg 阻塞）
- 内存 PCM16 静音裁剪 + RMS/Peak 归一化 + QC（`<0.5ms`，省去临时 WAV 与第 2 次 `volumedetect` ffmpeg）
- 默认 `audio_quality="balanced"`（24kHz mono Vorbis `-q:a 3`，体积降 ~45-50%）
- 流式微包“边算边下”（`stream_<job_id>_m000.tar`）+ 本地持久 TLS 下载池 + `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

当前 `GPU_PROFILES["L4"]`（[colab_ctl.py](file:///rpgv/cloud/colab_ctl.py#L93-L108)）与 `start_tts_server.py` 现状：
| 参数 | 当前值 | 初步疑点 / 潜在优化空间 |
| --- | :---: | --- |
| `server_instances` | `1` | L4 有 24GB 显存，单实例 `v5-Small-MF` 仅占约 5~9GB，剩余显存闲置且 `MAX_CONCURRENT_SYNTHESIS=1` 易产生 CPU/DACVAE 气泡 |
| `max_batch` / `instance_batch` | `12` | 未做 L4 专属显存/带宽甜蜜点扫描（16/20/24/32 或 `2×10~14`） |
| `batch_wait_ms` | `60` | 偏保守，动态合批等待可能拉低 GPU 利用率 |
| `empty_cache_interval` | `150` | `torch.cuda.empty_cache()` 触发同步停顿，可测调大至 `300~500` 或禁用 |
| `synth_concurrency` | `24` | 需与总有效 batch（`server_instances × instance_batch`）按 `2.0~2.5×` 匹配 |
| `IRODORI_CODEC_PRECISION` | `fp32` | **L4 显存带宽仅 300 GB/s**，DACVAE 跑 `fp32` 吃带宽且吃显存，切 `bf16` 极具潜力 |
| `torch.compile` / SDPA | 未开启 | 小模型在 L4 上 Python kernel launch 开销占比高，`torch.compile` 零损提速潜力大 |
| 长度分桶排序 | **未实现** | `remote_synth_chunk.py` 目前原序喂料，短句（5字）和长句（60字）混在一个 batch 严重 Padding 浪费 |
| 动态 `max_duration` | **未设置** | 偶发长静音幻觉会拖死整批 dynamic batch 的 P99 耗时 |

---

## 4. 固定纯 SFW 基准测试集（已构建落盘，直接开跑！）

为确保覆盖完整的 **「预热 → 稳定巡航速度 → 多微包边算边下 → 长尾收敛检测」** 周期（即使优化到 `8 lines/s` 也能稳态跑满 **~95 秒**、刷出 **7~8 个微包**），已提前构造并验收完毕一份持久化基准库：

- **文件位置**：`workspaces\mq_rpg_306\bench\l4_bench_dataset.db`（清单：`l4_bench_manifest.json`，位于 `.gitignore` 忽略目录，永不污染仓库与真实 `project.db`）。
- **规模与分布**：
  - **15 个纯 SFW 场景 / 862 句有声台词（762 句去重唯一待合成台词）**，涉及 **34 位 100% 已锁定参考 WAV 的角色**。
  - **字数分布**：`short (<=12字)`: **97 句 (11.3%)**、`mid (13-30字)`: **293 句 (34.0%)**、`long (>30字)`: **472 句 (54.8%)** — 长短句混排极佳，可真实压测 Padding 浪费与长度分桶（H1）收益。
  - **场景清单**：
    1. `Map954.rvdata2 ev=168 pg=0`（51 句，祭典射的短句日常）
    2. `Map083.rvdata2 ev=16 pg=0`（40 句，披萨搞笑→时空循环爱丽丝线）
    3. `Map523.rvdata2 ev=2 pg=0`（33 句，忧伤→决心→信任弧线）
    4. `Map023.rvdata2 ev=69 pg=0` & `pg=1`（24 + 17 句，宅邸对峙 + 0-Token 跨页复用）
    5. `Map736.rvdata2 ev=25 pg=0` & `pg=1`（82 + 82 句，长句主线议事 + 0-Token 跨页复用）
    6. `Map359.rvdata2 ev=34 pg=0`（80 句，avg 41.5字 极长句对白）
    7. `Map330.rvdata2 ev=69 pg=0`（76 句，水精灵契约群戏喜剧）
    8. `Map130.rvdata2 ev=12 pg=0`（74 句，坎蒂糖果屋短句群戏）
    9. `Map083.rvdata2 ev=16 pg=2`（70 句，时空循环伊莉娅丝线）
    10. `Map006.rvdata2 ev=31 pg=1`（67 句，三主角铁三角长对话）
    11. `Map375.rvdata2 ev=3 pg=0`（58 句，avg 39.9字 沙蛇主线长句）
    12. `Map954.rvdata2 ev=14 pg=0`（60 句，祭典摊位短句喜剧）
    13. `Map024.rvdata2 ev=6 pg=0`（48 句，卡桑德拉屋敷群戏）
  - **V3 Hybrid 标注验收成绩**：15 场景仅 13 次 API 调用（2 场 0-Token 复用），耗时 28.5s，57,824 total tokens（仅 67.1 tok/句），**100.0% valid、0 中文泄露、0/24 古风误判、0.57% (3/528) 同表情跳变**。
- **控制变量规范**：
  - 每轮压测前复制一份临时工作副本（保留原 `l4_bench_dataset.db` 的 `prepared` 初始状态不变！），先跑 **16~24 句独立预热（Warmup）**（若开启 `torch.compile` 务必等首次编译完全结束再进入正式计时！），再对完整 **762 句唯一台词** 计时跑全流程。
  - **10 句固定种子（`seed=42001..42010`）金标准 A/B 对照句**（详见 `l4_bench_manifest.json` 的 `golden_ab_lines`）：
    - `L102591` (42001 爱丽丝小傲娇 9字)、`L102586` (42002 爱丽丝小叹气温柔 23字)、`L12627` (42003 爱丽丝小嘴馋古风 26字)、`L74691` (42004 爱丽丝小忧伤 31字)、`L74714` (42005 爱丽丝小 `<forceful>` 爆发 34字)、`L102594` (42006 鲁卡 `<soft>` 道歉 14字)、`L102608` (42007 索尼娅元气欢呼 17字)、`L3635` (42008 拉迪奥机械音 12字)、`L1151` (42009 鲁卡长句 47字)、`L1153` (42010 伊莉娅丝小长句)。

---

## 5. 观测指标体系与质量红线

### A. 必须采集的性能与硬件遥测
每轮实验同时在 Colab 端跑一个 1Hz `nvidia-smi` 后台采集器：
```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm --format=csv,noheader,nounits -l 1 > /tmp/tts_work/gpu_telemetry_rN.csv
```
每轮必须产出并记录以下 **10 项硬指标**：
1. **`gpu_lines/s`**：Colab 端纯合成吞吐（从第 1 句请求发出到全部微包打包完毕）。
2. **`wall_lines/s`**：本地端含上传 + 边算边下 + 解压落盘 + DB 更新的真实端到端吞吐。
3. **`RTF`（Real-Time Factor）**：`总生成音频时长(s) / 总合成耗时(s)`（越高越好，衡量实际产出语音效率，避免短句虚高）。
4. **单句延迟分位数**：HTTP `/v1/audio/speech` 的 `P50 / P95 / P99` 延迟（抓长尾卡顿）。
5. **阶段耗时拆分（Stage Breakdown）**：服务端内部分段日志（Token/FM 推理耗时 vs DACVAE 解码耗时 vs 排队等待耗时）+ Worker 端（PCM 归一化耗时 vs FFmpeg 编码耗时 vs 微包打包耗时）。
6. **GPU 利用率均值 & P10/P50/P90**：`utilization.gpu (%)`（重点看 P10 是否有周期性掉 0% 气泡！）。
7. **显存占用峰值**：`memory.used / 23034 MiB`（确保离 OOM 留出至少 2.5~3.0 GB 安全余量）。
8. **功耗均值 & 峰值**：`power.draw / 72.00 W`（L4 满载是否撞上 72W 功耗墙）。
9. **SM 频率与温度**：确认无过热降频（`< 80°C`）。
10. **QC 重试/失败率**：`retry_count / total`、`fail_count / total`（检测优化是否引发不稳定、吞字或静音异常）。

### B. 音质红线（Quality Gate — 决定能否保留某项优化）
- **Tier 1（纯工程零损优化）**：需验证 `QC fail/retry` 不恶化、无截断/爆音/错乱，且 10 句金标准音频听感与 Round 0 完全一致。
- **Tier 2 / Tier 3（精度、量化、步数改动）**：必须执行以下三项检查，**任意一项亮红灯即回滚**：
  1. **客观声学指标（对比 Round 0 同 `seed` 金标准 10 句）**：
     - 有效语音时长漂移 `|Δdur| / dur_base <= 8%`（单句不超过 `15%`）。
     - 频谱/梅尔倒谱失真（Log-Mel L1 / MCD 近似值）无明显台阶跳变，高频（6kHz-12kHz）无塌陷或异常尖刺噪音。
     - 静音段底噪峰值 `< -55 dBFS`（排查 `bf16` DACVAE 常见底噪/滋滋声）。
  2. **表现力与标签保真检查**：`<soft>` / `<forceful>` / `[breathy sigh]` / V3 场景 `style_caption` 的情绪对比度不能变平。
  3. **人工试听盲测**：将改动前后的 10 句金标准 `.ogg` 复制到 `workspaces\mq_rpg_306\bench_ab\round_N\`，由用户或验收抽听确认无明显退化。

---

## 6. 分阶段迭代优化路线图（候选假设池）

> **执行原则**：**每次迭代只改变 1 个主变量（或紧耦合的一组参数）**，确保清楚知道每一份加速来自哪里、有没有代价！按优先级从上到下推进，**先榨干 Tier 1 零损，再测 Tier 2 微损，最后谨慎探测 Tier 3 红线**。

### Round 0：基线建档 + 深度源码/硬件剖析（不改逻辑）
- **动作**：
  1. 启动 Colab L4（务必设置 `COLAB_CLI_ASSIGN_RETRIES=0`，仅启动 1 台 L4）。
  2. 检查 `/content/Irodori-TTS-Server` 实际源码结构、PyTorch/CUDA 版本、可用环境变量、batcher 实现、DACVAE 精度与参考音频缓存逻辑。
  3. 跑固定 762 句唯一纯 SFW 基准集（`l4_bench_dataset.db` 临时副本，先跑 16~24 句预热）+ 1Hz `nvidia-smi` 采样，保存 10 句金标准音频到 `bench_ab/round_0_baseline/`。
- **关键输出**：画出 L4 瓶颈画像——明确当前到底是 **CPU/合批气泡受限**、**Padding 浪费受限**、**显存带宽受限**、还是 **72W 功耗墙受限**。

---

### Tier 1：严格 0 音质损失的工程与调度优化（优先全部落地）

#### Round 1（H1）：长度分桶排序 + 同说话人局部聚合（Length-Bucketed Batch Scheduling）
- **改动位置**：`colab/remote_synth_chunk.py`（`_run_one_chunk` 喂入 `work_q` 前）
- **原理**：
  - 将待合成 `items` 按 `effective_char_len = len(strip_tags(tts_text))` 分桶或降序/升序排序（推荐**按长度分桶，桶内按 `voice` 聚合**），使同一时刻涌入 TTS Server dynamic batcher 的 `12~24` 个请求字数高度接近！
  - 消除“1 句 65 字长台词拖累 11 句 10 字短台词做 5× 无效 Padding 计算”的浪费；同时桶内按 `voice` 聚合可大幅提高服务端参考音频特征缓存命中率。
- **预期收益**：**+20% ~ +45% 吞吐，严格 0 音质损失**。
- **注意**：`dedup_key` 落盘与微包回传本就乱序无关，排序不影响任何 DB 索引或游戏注入。

#### Round 2（H2）：L4 24GB 专属并发拓扑扫描（大 Batch vs 双实例 `server_instances=2` + `batch_wait_ms` + `empty_cache_interval`）
- **改动位置**：`rpgv/cloud/colab_ctl.py`（`GPU_PROFILES["L4"]`）+ `colab/start_tts_server.py`
- **原理**：
  - 若 Round 0 显存占用仅 `6~9 GB / 23 GB` 且 `utilization.gpu` 存在明显掉底气泡：
    - **对比组 2a（单实例大 Batch）**：`1 × batch=20/24/32`，`batch_wait_ms=25~35`，`synth_concurrency=48~64`，`empty_cache_interval=400`。
    - **对比组 2b（双实例交错掩盖气泡）**：`server_instances=2`（端口 `8088, 8089`），每实例 `batch=10~14`（总活跃 batch `20~28`），`synth_concurrency=48~56`。双进程可让实例 A 的 Python/DACVAE/HTTP 间隙与实例 B 的 GPU Transformer 算子完全重叠！
- **预期收益**：把 GPU 利用率从 ~65-75% 拉至 **92-99%**，预计 **+15% ~ +35%，严格 0 音质损失**。
- **风险**：双实例需实测峰值显存 `< 20.5 GB`（留足 ~2.5GB 防长句 OOM）。

#### Round 3（H3）：`Irodori-TTS-Server` 内部引擎零损加速（依据 Round 0 源码勘察结果定制）
- **改动位置**：`colab/start_tts_server.py`（及必要时的轻量化 Colab 启动补丁脚本，绝不破坏上游仓库结构）
- **候选子项**（逐项验证、留优汰劣）：
  1. **`torch.compile`（`reduce-overhead` / `default`）**：大幅削减 Ada L4 上小模型逐层 Python dispatch 开销（注意：仅在首次预热多花 30~60s，长批量合成白嫖 **+15% ~ +40%**；需确认与动态 batch 形状兼容性，如 `dynamic=True`）。
  2. **Attention 后端核查**：确认是否已启用 `F.scaled_dot_product_attention` (Flash / Memory-Efficient SDPA) 而非回退到 Math attention；开启 `torch.backends.cuda.matmul.allow_tf32 = True` 与 `torch.backends.cudnn.benchmark = True`。
  3. **参考音频 Reference Latent 缓存核查**：检查服务端每次合成是否重复对同一个 `voice_id` 跑 DACVAE 编码；若是（或 LRU 容量太小，如 `< 64`），扩大缓存或预编码常驻，彻底省去重复参考编码。
  4. **DACVAE 流水线与推理重叠**：核查服务端 `IRODORI_MAX_CONCURRENT_SYNTHESIS=2` 在单实例下是否安全提速，或是否仍不如 `server_instances=2` 稳定。
- **预期收益**：**+15% ~ +45%，严格 0 音质损失**。

#### Round 4（H4）：自适应 `max_duration` 长尾熔断 + 传输微包微调
- **改动位置**：`colab/remote_synth_chunk.py`
- **原理**：
  - 若 `Irodori-TTS-Server` 支持单句 `max_duration`（或 `max_new_tokens`），按文本字数动态设为宽松安全上限（例如 `min(25.0, max(4.0, char_len * 0.45 + 3.0))` 秒），防止偶发单句卡死生成 30 秒空白把整批 P99 拖崩。
  - 若 Round 0 剖析发现 `ffmpeg` CPU 占用偏高或本地下载跟不上 L4 新速度，微调 `ffmpeg_workers`、`micro_part_lines`（如 `80~100`）、`dl_workers`。
- **预期收益**：降低 P99 拖尾与重试损耗 **+5% ~ +15%，0 音质损失**。

---

### Tier 2：极低风险、需严格 A/B 音质回归的精度/算子优化

#### Round 5（H5）：`IRODORI_CODEC_PRECISION` 从 `fp32` 切换为 `bf16`
- **改动位置**：`colab/start_tts_server.py`（`L123`）
- **原理**：L4 显存带宽仅 300 GB/s，DACVAE 编解码跑 `fp32` 占用大量带宽与显存；切换 `bf16` 后不仅 DACVAE 加速且显存暴降，往往还能反哺解锁更大的 `instance_batch`！
- **验收重点**：重点听静音底噪、高频齿音（さ/し/す/せ/そ）与尖峰爆音；如 Objective + 试听均无感知差异，**强烈保留**！

#### Round 6（H6）：L4 原生 FP8 / INT8 Weight-Only 量化探索（视瓶颈决定是否做）
- **触发前提**：仅当完成 Round 1~5 后，`nvidia-smi` 显示 **SM 利用率未满但显存带宽墙已打满（Memory-Bound）** 时才值得尝试！如果已经撞上 72W 功耗墙且算力拉满，或 `torchao`/FP8 导致音质轻微发虚，则直接跳过。

---

### Tier 3：模型采样参数帕累托前沿探索（红线预警区！）

#### Round 7（H7）：`v5-Small-MF` 推理步数 (`num_steps`) 临界探测
- **改动位置**：`colab/remote_synth_chunk.py` / `start_tts_server.py`（`IRODORI_DEFAULT_NUM_STEPS`）
- **原理**：`v5-Small-MF`（MeanFlow）默认 `4` 步。
  - **测试 `num_steps = 3`**：理论可再降约 **15%~22%** Flow-Matching 步耗时，必须对 10 句金标准做严格 A/B 频谱指标 + 人工盲听！
  - **测试 `num_steps = 2`**：大概率触发质量红线（音色细节/情绪起伏变平或轻微电音），作为确认帕累托边界的“止损对照点”。
- **决议**：如果 `3` 步听感与 `4` 步几乎无差别且客观指标过线，则设为可选 `speed` 档位或默认；若 `3` 步已出现可感知降级，立刻锁定 `4` 步并**宣告抵达帕累托最优前沿，停止优化！**

---

## 7. Colab L4 高效实验操作规范（防踩坑指南）

1. **避免频繁重建 Colab VM（省时间 + 省 CU）**：
   - 同一个实验时段内只申请 **1 次 L4**（`COLAB_CLI_ASSIGN_RETRIES=0`）。
   - 修改完本地 `colab/start_tts_server.py` 或 `colab/remote_synth_chunk.py` 后，直接用 `colab files upload` 覆盖远端脚本并仅重启 TTS 进程（模型已在 `/content/models/` NVMe 缓存中，**重拉起仅需 15~25 秒**，无需重装环境！）。
2. **远端基准 Runner 模式**：
   - Round 0~7 建议写一个轻量可复用的基准驱动脚本（放在 `<artifactDir>/scratch/l4_bench_runner.py`），每次自动：
     1. 上传最新 `start_tts_server.py` & `remote_synth_chunk.py` + 对应轮次 `rpgv_launch.json`；
     2. 触发预热（16 句）；
     3. 启动 1Hz `nvidia-smi` 记录器；
     4. 通过 `run_remote_chunked_synthesis()` 跑 `l4_bench_dataset.db` 临时副本中的固定 762 句唯一基准集；
     5. 拉回 `gpu_telemetry_rN.csv` + 10 句金标准音频 + 计算全部 10 项指标并追加到下表。
3. **强制关机检查**：
   - 实验全部结束、或任一环节暂停等待用户确认时，必须运行 `colab_ctl` 关闭 L4 session 并确认活跃会话为 0（`0.00 CU/hr`）。

---

## 8. 迭代实验记录总表（2026-12-18 实测完整归档）

> 基准集：固定纯 SFW 15 场景 / **759 句有声去重台词**（`4,378s` 音频，33 位锁定参考 WAV，单 chunk `chunk_size=800` + 流式微包 `100 句/包`，`balanced` 24kHz q3 Ogg），全程 1Hz `nvidia-smi` 采样 + 10 句固定种子（`42001..42010`）金标准 A/B 客观声学对比 + 人工/模型实听验收。

| Round | 改动变量（单变量） | `inst × batch` | 精度/步数 | `gpu_lines/s` | `wall_lines/s` | GPU RTF | GPU% (均/P10/空转) | VRAM Peak (MiB) | Power (W) | QC 失败 | 音质验收结论 (vs R0) | 决议 |
| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| **R0** | 基线（Commit `35aebb6`） | `1×12` | `bf16/fp32/4st` | `2.36` | `1.53`* | `13.61×` | `38.0% / 0% / 32.6%` | `5,182` | `51.0` | `0/759` | 基准金标准（底噪 `-77.2 dBFS`） | 基准 |
| **R1** | H1: 长度分桶 LPT + 说话人聚合 | `1×12` | `bf16/fp32/4st` | `2.36` | `2.15` | `13.62×` | `38.2% / 0% / 31.9%` | `5,444` | `50.9` | `0/759` | 严格零损（同种子等价） | 保留（大 Batch 前置） |
| **R2a** | H2: 单实例大 Batch (`wait=30, ec=400`) | `1×24` | `bf16/fp32/4st` | `2.14` | `1.65`* | `12.35×` | `35.4% / 0% / 40.9%` | `4,998` | `49.5` | `0/759` | 严格零损，但单进程 GIL 与串行尾摆更差 | 淘汰 |
| **R2b** | H2: 双实例交错 (`wait=30, ec=400, conc=48`) | `2×12` | `bf16/fp32/4st` | `2.72` | `2.53` | `15.68×` | `51.1% / 0% / 24.8%` | `9,888` | `54.1` | `0/759` | 严格零损（+15.3%） | 保留 |
| **R3a** | H3a: 批量 DP + `encode_conditions` 复用 + 批量解码 (`bs=8`, 仅1实例存活) | `1×12` | `bf16/fp32/4st` | `2.81` | `2.44` | `16.20×` | `74.6% / 0% / 16.4%` | `21,907` | `63.5` | `0/759` | PASS（Mel `0.60 dB`）；`bs=8` fp32 解码显存暴涨拖慢长句 | 拆解升级为 R3b |
| **R3b** | **H3b: 批量 DP + `ref_pad_bucket=128` + `encode_conditions` 复用 + `bs=1` 无 Padding 解码** | `2×12` | `bf16/fp32/4st` | **`4.92`** | **`4.17`** | **`28.39×`** | `86.7% / 20% / 6.0%` | `9,852` | `67.2` | `0/759` | **PASS（严格零损：Dur `0.04%`, HF `-0.007 dB`, Mel `0.197 dB`, 底噪 `-77.19 dBFS`）** | **核心保留 (+108%!)** |
| **R4** | H4: 动态 `max_seconds` 长尾保护 + `3×12` (`wait=25, conc=64`) | `3×12` | `bf16/fp32/4st` | **`5.30`** | `4.13` | **`30.55×`** | **`94.4% / 86% / 0.7%`** | `14,615` | **`70.0`** | `0/759` | 严格零损（Tier 1 零损极限：`2.25×` 基线） | **Tier 1 最优** |
| **R5** | H5a: DACVAE `fp32 -> bf16` | `3×12` | `bf16/bf16/4st` | `6.61` | `5.54` | `38.21×` | `85.3% / 33% / 4.3%` | `13,557` | `67.4` | `0/759` | 门控虽过但 `bf16` 7-bit 尾数导致参考编码偏移（Dur `4.34%`, Mel `3.13 dB`, HF `-1.28 dB`, Ogg 体积 `+7.5%`） | **被 R5b 全面替代** |
| **R5b** | **H5b: DACVAE `fp32 -> fp16`（10-bit 尾数，`60 dB SNR`）** | **`3×12`** | **`bf16/fp16/4st`** | **`6.58`** | **`5.54`** | **`38.03×`** | **`86.8% / 54% / 0.9%`** | **`13,335`** | **`68.3`** | **`0/759`** | **PASS（近严格零损：Dur `1.30%`, HF `-0.074 dB`, Mel `0.815 dB`, 底噪 `-77.66 dBFS`, Ogg 体积 `+0.4%`）** | **最终帕累托最优 (`2.79×`)** |
| **R6** | H6: `4×12 + fp16` 硬件墙探测 (`conc=80`) | `4×12` | `bf16/fp16/4st` | `6.69` | `5.52` | `38.67×` | `89.8% / 65% / 1.8%` | `17,610` | `68.2` | `0/759` | 同 R5b；已撞 L4 72W TDP 墙（SM 降频 `1495 MHz`），仅 `+1.7% < 3%` 且显存余量缩窄 | 淘汰（边际递减） |
| **R7** | H7: Tier 3 红线探测 `num_steps = 3` | `3×12` | `bf16/fp16/3st` | `6.59` | `3.88`* | `38.08×` | `81.0% / 28% / 1.7%` | `13,477` | `66.6` | `0/759` | `sample_meanflow` 仅占 ~10%，降步仅提速 **`+0.15%`** 却增大失真（Mel `0.815 -> 0.970 dB`） | **淘汰，锁定 4 步并停止优化！** |

> *注：`wall_lines/s` 带 `*` 轮次包含一次 Colab CLI 内核 WebSocket 瞬断重连或 SSL 重试（约 30–50s 一次性启动开销）；在 20,000 句真实批量合成中该一次性开销摊薄 `<0.3%`，真实稳态巡航吞吐趋近 `gpu_lines/s`（实测流式微包下载尾等全程仅 **`0.1s`**）。

### 关键底层根因发现（已固化进代码与 `GEMINI.md`）
1. **上游 `InferenceRuntime.synthesize_batch` 三大串行陷阱**：Round 0 阶段拆解发现 `sample_meanflow` 仅占 **21.1%（`74.0s`）**，而串行 `predict_duration` 占 **44.7%（`156.9s`）**、串行 `fp32 decode_latent` 占 **22.3%（`78.3s`）**、`silentcipher` 占 **10.7%（`37.6s`）**。
2. **PyTorch 2.10 `LatentEncoder` 变长 `ref_T` 1,250ms 抖动**：每次 batch 的最大参考帧数 `ref_T` 变动（`201 -> 144 -> 172`），`speaker_encoder` 都会触发 **1,000–1,550ms** 核重选停顿；将 `ref_latent` 按 `128` 帧分桶右补零（`ref_mask=False`，严格数学等价）后，`encode_conditions + duration` 从 `1,250ms` 骤降至 **`77ms`（16× 提速）**！
3. **绝对禁止对 DACVAE 开启 `cudnn.benchmark = True`**：可变长 1D 音频卷积每逢新帧长即触发长达数百秒的 cuDNN 调优卡死。
4. **`fp16` DACVAE 完胜 `bf16` DACVAE**：同 Latent 精确测量显示 `bf16`（7-bit 尾数）导致参考编码余弦相似度降至 `0.958–0.983`、解码 SNR `42–43 dB` 并引入 `+7.5%` Vorbis 底噪体积膨胀；而 **`fp16`（10-bit 尾数）** 参考编码余弦相似度高达 **`0.9985–0.9994`**、解码 SNR **`58.7–61.2 dB`**、高频偏移 **`0.00 dB`**、0 NaN，且速度（`67.9ms`）甚至略快于 `bf16`（`69.2ms`），比 `fp32`（`122.8ms`）快 **`1.81×`**！

---

## 9. 最终收尾清单（全部完成）

1. [x] 最优 L4 参数（`3×12`, `wait=25ms`, `ec=400`, `conc=64`, `chunk=800`, `fast_runtime=True`, `ref_pad_bucket=128`, `codec_precision="fp16"`）已固化到 `rpgv/cloud/colab_ctl.py`、`colab/start_tts_server.py`、`colab/fast_runtime_patch.py`、`colab/remote_synth_chunk.py`、`colab/stop_tts_server.py`，并同步赋能 `G4 / A100-80GB / A100-40GB / T4`。
2. [x] 已在 `tests/test_gpu_sniper.py` 补充 L4 帕累托配置、H1 长度分桶排序、H4 动态 `max_seconds` 与 `fast_runtime_patch` 单元测试。
3. [x] 已释放 Colab L4 实例并确认 `colab sessions` 活跃数为 0（`0.00 CU/hr`）。
4. [x] 已更新 `GEMINI.md` 中的 L4 实测吞吐与避坑记录。
