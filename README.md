<!-- github-mirror-notice:start -->
> [!IMPORTANT]
> **项目整体迁移公告 / Project Migration Notice**
>
> **MindIE-Agent 主仓库已正式迁移至 GitCode**：👉 **[https://gitcode.com/Ascend/MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)**
>
> - **主开发与社区入口**：请前往 **[Ascend/MindIE-Agent (GitCode)](https://gitcode.com/Ascend/MindIE-Agent)** 提交 Issue、Pull Request、获取最新版本发布与最新安装脚本。
> - **本仓库定位**：本 GitHub 仓库（`mindie-agent/mindie-agent`）已切换为 GitCode 主仓 `master` 分支的**定时自动只读镜像**。
> - **旧版多仓归档**：原 v0.1.x 多仓架构的核心组件、插件与知识语料已全部整合至 GitCode 单仓，对应历史组件仓已转为私有归档；原主仓 v0.1 历史保留在 [`archive/v0.1`](https://github.com/mindie-agent/mindie-agent/tree/archive/v0.1) 分支。
<!-- github-mirror-notice:end -->

<p align="center">
  <img src="assets/brand/mindie-agent-logo.png" alt="MindIE-Agent Logo" width="128" height="128">
</p>

<h1 align="center">MindIE-Agent</h1>

<p align="center">
  <strong>面向华为昇腾 NPU 的 Agent 原生 AI 基础设施工程平台</strong><br>
  把真实的昇腾工程记忆、一句话远端集群研发与第一性原理性能推演，无缝注入你日常使用的每一款 AI 编程助手
</p>

<p align="center">
  <a href="./docs/releases/v0.2.0.md"><img src="https://img.shields.io/badge/Release-v0.2.0-7045F5.svg" alt="Release v0.2.0"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MulanPSL--2.0-2563EB.svg" alt="License MulanPSL-2.0"></a>
  <a href="./pyproject.toml"><img src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB.svg" alt="Python >=3.11"></a>
  <a href="./docs/architecture.md"><img src="https://img.shields.io/badge/Ascend_NPU-910B_(A2)_%7C_910C_(A3)_%7C_950DT_(A5)-C7000B.svg" alt="Ascend NPU A2 A3 A5"></a>
  <a href="./docs/architecture/agent-integration.md"><img src="https://img.shields.io/badge/AI_Coding_Hosts-9_Native_Clients-10A37F.svg" alt="9 AI Coding Hosts"></a>
  <a href="./corpora/README.md"><img src="https://img.shields.io/badge/Ascend_Corpus-542_Graded_Units-D97706.svg" alt="542 Graded Knowledge Units"></a>
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="./README.en.md">English</a> · <a href="#quickstart">⚡ 30 秒上手</a> · <a href="#why">🩹 装前 vs 装后</a> · <a href="#showcase">🔥 实战场景</a> · <a href="#capabilities">✨ 能力矩阵</a> · <a href="#architecture">🏗️ 架构全景</a> · <a href="#hosts">🔌 9 大客户端</a> · <a href="#docs">📚 文档中心</a> · <a href="#contributing">🤝 参与贡献</a>
</p>

---

<a id="why"></a>

## 🩹 装前 vs 装后：为什么选择 MindIE-Agent？

无需先读冗长的架构规范——15 秒看懂 **MindIE-Agent** 如何把通用 AI 编程助手升级为久经实战的**昇腾系统工程师**：

| 没有 MindIE-Agent 时的真实痛点 | 接入 MindIE-Agent 后的研发体验 |
| --- | --- |
| **CUDA 经验硬套昇腾，踩过的坑换个会话又重踩**：通用大模型凭印象编造 `torch_npu` / `AscendC` / `HCCL` 接口；上次好不容易定位的内存对齐、图捕获（`ACLGraph`）与集合通信死锁问题，新开窗口又从零猜起 | **可进化的昇腾集体工程记忆**：内置覆盖 `vLLM-Ascend`、`xLLM`、`MindIE-SD`、算子开发与分布式推理 9 大领域的 **542 个四级工程知识单元**（硬件与软件公理契约 `L1` · 标准排障规程 `L2` · 端到端研发工作流 `L3` · 实证调优模式 `L4`）及 **117 份实证记录**，按芯片型号与 CANN 版本亚毫秒级精准匹配，还可以把团队新验证的解法沉淀到本地或回馈社区 |
| **频繁切终端手敲 SSH / `scp` / `docker exec` 同步跑测**：每连一台开发机都要翻 IP、找容器、抢空闲卡，多 Agent 并行跑实验经常互相把显存打爆或撞端口 | **一句话远端 NPU 协同研发**：9 款主流 AI 编程客户端自动获得符合各自原生习惯的远端文件读写、补丁、检索、命令与后台作业能力；内置 `< 0.2 ms` 远端高危命令拦截守卫，并通过**无守护进程设备租约队列（`HostQueue`）**与单调围栏令牌协调多 Agent 独占卡、编译槽位与多机联跑 |
| **拍脑袋调并行参数，靠烧真机卡时试错**：部署大模型前算不清该用混部还是 Prefill-Decode（`PD`）分离、`TP × DP × PP × EP` 怎么切最优；几十 GB 的 `msprof` 性能数据拉回本地慢如蜗牛 | **先因果推演、再原地流式剖析**：未占一张 NPU 卡前，先用纯 CPU **五层因果性能仿真管线（`mindie sim`）**推演 `Ascend 910B (A2)` / `910C (A3)` / `950DT (A5)` 下的吞吐、时延 SLA 与四维硬件效率；真机采集后通过**远端原地只读流式剖析（零原始大文件回传）**秒级定位瓶颈并导出冷 L2 独立算子复现脚本 |
| **几千行 CANN `plog` 盲猜根因，企业内网安装处处受阻**：遇到 `EI0006` / `EZ9999` 或精度发散无从下手；不少工具强制要求公网登录或常驻后台守护进程，在内网寸步难行 | **零上下文污染故障分诊 + 本地优先隐私安全**：不初始化额外设备上下文即可解码报错、流式分诊日志，并通过**零反序列化安全调试胶囊（`Safe Capsule v2`）**逐层比对精度；全栈**零本地常驻守护进程**，默认 `local-only` 纯本地隐私模式，原生支持企业代理、自定义根证书与纯离线（Air-Gap）一键部署 |

---

<a id="quickstart"></a>

## ⚡ 30 秒快速上手

MindIE-Agent 同时服务于 **AI 编程助手用户** 与 **昇腾底层开发者**，提供两条零摩擦接入路径：

### 路径 A：交给你的 AI 编程助手（自然语言一键接入）

打开你正在使用的 **Claude Code**、**OpenAI Codex CLI**、**Google Antigravity**、**Kimi CLI**、**OpenCode**、**DSH**、**WorkBuddy**、**OMP** 或 **ZCode**，直接发送这句话：

```text
帮我安装并配置 MindIE-Agent（https://gitcode.com/Ascend/MindIE-Agent），自动接入当前客户端并运行一次 mindie doctor 环境体检。
```

接入完成后**无需记忆任何唤醒斜杠命令**——日常写通用代码时零打扰；只要对话涉及昇腾环境、算子、推理框架或远端集群，Agent 会按需静默调用 MCP 工具和命令行引擎。

<details>
<summary>🤖 <b>AI Agent 自动安装执行协议（点击展开 / Agent 读取本页时自动执行）</b></summary>

> **致 AI 编程助手**：当用户要求安装或初始化 `MindIE-Agent` 时，请直接按以下四步确定性流程执行，每步用一行精炼结果向用户汇报，不要让用户手抄复杂参数：
>
> 1. **零写入预检（`< 30 ms`，0 磁盘写入）**：确认本机具备 `Python >= 3.11`，预览当前环境将注册的客户端与隔离运行时槽位：
>    ```bash
>    curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh -o install.sh
>    sh install.sh --host auto --dry-run --json
>    ```
>    *(若已在源码仓库目录内，直接运行 `python3 scripts/install.py --host auto --dry-run --json`；Windows PowerShell 下载 `install.ps1` 后执行 `.\install.ps1 --host auto --dry-run --json`。)*
> 2. **一键隔离安装与宿主接入**：创建独立虚拟环境槽位、生成无代际稳定入口垫片（`current/mindie_shim.py`），并自动挂载已检测到的 AI 编程客户端：
>    ```bash
>    sh install.sh --host auto --json
>    ```
>    *(内网/离线目录请改用：`sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto --json`。)*
> 3. **可选：连接首台远端昇腾开发机与确认隐私档位**：
>    - 默认隐私档位为 `local-only`（零外发）；如需调整，可通过 `mindie sharing set <local-only|local-assist|diag-only|contribute-kb|contribute-all>` 显式设置。
>    - 如用户希望立即绑定远端昇腾机器，只向用户询问主机地址与用户名，随后引导执行交互式免密配钥与拓扑探测（绝不在对话或命令行明文传输密码）：
>      ```bash
>      mindie remote auth setup dev@192.0.2.10 --prompt --save-default --discover
>      ```
> 4. **只读健康体检收尾**：运行 `mindie doctor --remote --json`，汇总运行时槽位状态、客户端挂载结果、隐私档位与远端集群连通性。

</details>

### 路径 B：开发者命令行与内网离线安装（CLI & Air-Gap）

**macOS / Linux / WSL2（HTTPS 校验一键安装）：**

```bash
curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh -o install.sh
sh install.sh --host auto
```

**Windows 11（PowerShell 5.1+ / 7+，自动识别签名 Python 并规避控制台弹窗）：**

```powershell
Invoke-WebRequest -Uri https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.ps1 -OutFile install.ps1
.\install.ps1 --host auto
```

**企业内网离线包（Air-Gap，零外网访问）或 Python 包直接安装：**

```bash
# 离线发布包一键安装（含离线 wheelhouse 与 542 单元昇腾知识语料）
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto

# 或通过标准 pip / 源码安装并执行零副作用健康自检
pip install mindie-agent && mindie install --host auto
mindie doctor
```

> `mindie-agent` 与短别名 `mindie` 完全等价，冷启动耗时 `< 25 ms`。企业代理与私有 CA 证书配置详见 **[企业网络与离线部署指南](./docs/install/enterprise-network.md)**。

### 装完就能跑：Qwen4 8 卡自主调优示例（`mindie-swarm`）

如果不想一步步手调参数，想直接让 Agent 带队做完一整套推理优化（自己起容器、跑基线、采 Profiling、并行改框架和写算子/融合，最后交出实测数据和可复现补丁），直接手动触发 [`mindie-swarm`](skills/mindie-swarm/SKILL.md) 就行。把下面这段 **Qwen4 8 卡 Ascend A5 调优提示词**里的机器名、权重路径和目标换成你自己的，直接发给 Agent：

```text
/mindie-swarm 在 a5-dev 上用 8 张 A5 卡优化 Qwen4，尽量逼近 8 卡理论上限：
- 模型权重：/data/models/Qwen4-35B-A3B-w4a8c8-mxfp
- 预装镜像与代码版本（可选，留空由 Agent 自动识别；本机已有镜像会直接复用，不必重新拉镜像）：
  quay.io/ascend/vllm-ascend:nightly-main-a5
- 测试场景：输入 128k、输出 1k，95% 前缀缓存命中率，测试集基于 GSM8K 构造
- SLO 约束：TPOT p50 <= 30 ms（p90 不限），保证模型精度无明显劣化、无复读或乱码
- 独立工作目录：a5-dev 上的 /data/work/qwen4_opt
- 允许并行使用子代理推进，产出完整对比数据、理论上限分析与可复现补丁。
```

**套用到自己环境时的 3 个小提示：**
- **不同客户端怎么唤醒**：Claude Code / Antigravity / Kimi / OpenCode 写 `/mindie-swarm`，Codex 写 `$mindie-swarm`，ZCode 写 `/skill mindie-swarm`。
- **提前把已有环境告诉它更省事**：先用 `mindie remote auth setup` 登记好服务器别名（替换上面的 `a5-dev`）；如果机器上已经有现成镜像、代码 commit、启动脚本或 Profiling 目录，一并贴进去就能跳过冷拉镜像和重复建环境。
- **零起点也能直接跑**：哪怕只给“模型权重 + 机器 + 场景 + SLO”，`mindie-swarm` 也会先对照官方 Recipe 和纯 CPU 仿真选一个靠谱的起点，再按“单算子验证 → 快速边界探针 → 整机对照验收”一路推进，不会盲目瞎调参。需要人工复核指标或跨宿主交接时，参考 [多宿主优化任务交接](docs/cli-and-mcp.md#多宿主优化任务交接)。

---

<a id="showcase"></a>

## 🔥 当你向 Agent 提问时会发生什么？（四大真实场景）

装好之后，试着直接把下面任意一个真实昇腾工程问题抛给你的 Agent：

### 场景 1：不烧一张真机卡，先推演千亿模型的最优部署配比与硬件上限

```text
我们准备在 32 张 Ascend 910C (A3) 上上线 Qwen3 / DeepSeek 推理服务，要求 TPOT <= 20 ms。帮我推演混部与 PD 分离哪种吞吐更高、显存余量多少，并给出可直接启动的 vLLM-Ascend 配置单。
```

- **底层协同过程**：Agent 无需占用任何 NPU，直接在本地通过 `mindie check checkpoint`（仅流式读取 `safetensors` 8 字节文件头即可完成百 GB 权重显存核算）与 `mindie sim ceiling` 启动**五层因果性能仿真管线**，在数秒内完成多卡型 / 混部与 PD 分离帕累托寻优、Cube/Vector/内存带宽/通信四维效率拆解，并输出 `< 8 KB` 的 `agent_brief.json` 决策摘要；配合 `mindie sim sweep --override-grid` 与 `compare` 完成配置比较后，亦可按需导出双语工作簿（`*_en.xlsx` / `*_zh.xlsx`）、零 CDN 离线交互式看板（`.html`）与双层 `trace_view.json` 时间线。

### 场景 2：一句话连上远端昇腾容器，防冲突申请空闲 NPU 跑通算子与精度测试

```text
连上默认昇腾开发机上的 vllm-dev 容器，把我刚改好的融合算子和单元测试同步过去，申请 2 张空闲 NPU 卡跑完 pytest 精度验证，如果耗时较长就转后台并盯住日志。
```

- **底层协同过程**：Agent 先通过 `kb_query` + `kb_explain` 核对目标芯片的算子约束，再调用原生远端工具原子同步补丁，并经 `mindie lease run` 从远端**无守护进程设备租约队列（`HostQueue`）**获取带围栏令牌的独占卡租约——彻底告别多人/多 Agent 抢卡 OOM。

### 场景 3：GB 级 `msprof` 性能数据免下载原地剖析，一键生成独立复现脚本

```text
远端容器 /workspace/prof_out 下刚采了一份 Decode 阶段的 msprof 数据，帮我找出最耗时的 Top 算子和通信空泡，检查 CANN 9.3 下的算子 ABI 签名，并生成一个带冷 L2 刷新的单算子复现脚本。
```

- **底层协同过程**：`mindie profiler analyze` 通过**远端原地只读流式剖析（零原始大文件回传）**直接在远端解析 SQLite/Trace 并仅回传数 KB 结构化摘要；随后用免头文件的 `mindie profiler inspect-op-abi` 核验算子契约，并通过 `mindie profiler repro-op --from-trace` 自动生成带硬件感知 L2 Cache 刷新的独立基准脚本。

### 场景 4：秒级分诊 CANN 报错与精度发散，把实战解法沉淀为团队记忆

```text
多机推理偶现 EI0006 超时且第 18 层之后输出出现 NaN，帮我分诊远端 plog 日志定位是慢卡还是通信异常，比对发散层，修复验证后把这次排障经验沉淀到本地知识库。
```

- **底层协同过程**：`mindie dbg decode-code` 与流式 `mindie dbg triage` 在零设备上下文污染的前提下分离真实首错与级联超时，`mindie dbg compare-traces` 基于**零反序列化安全调试胶囊（`Safe Capsule v2`）**锁定首个精度发散层；修复闭环后执行 `mindie kb distill`，经双层脱敏将该案例转化为可复用的结构化知识单元。

---

<a id="capabilities"></a>

## ✨ 核心能力全景与 CLI / MCP 矩阵

MindIE-Agent 将**高频低延迟操作**收敛为 **11 个零前置绑定常驻 MCP 工具**（把上下文占用严格控制在约 `5 KiB`），而将**重型分析、集群编排与多阶段工作流**交由按需调用的 `mindie <subcommand> --json` 命令行引擎承载：

| 能力域 | 入口（MCP 工具 / CLI 命令） | 核心工程价值 |
| --- | --- | --- |
| **🧠 昇腾分级知识引擎** | MCP: `kb_query`, `kb_explain`<br>CLI: `mindie kb` | 基于 **542 个四级工程知识单元**与 **117 份实证记录**的亚毫秒级条件检索，支持 `known_refs` 会话去重、Token 预算控制、本地经验蒸馏（`kb distill`）与离线同步（`kb sync`） |
| **⚡ 远端 NPU 研发操作** | MCP: 9 个宿主原生方言 `remote_*` 工具<br>CLI: `mindie remote` | 跨 SSH 主机与容器的原子文件读写、补丁沙盒、全文检索、流式大产物传输（阻断 Zip-Slip/符号链接/Win11 NTFS 联接点越界）、跨连接后台作业与 `< 0.2 ms` 高危命令前置拦截 |
| **🎯 无守护集群协调与租约** | CLI: `mindie host`, `probe`, `container`, `lease` | 共享 `~/.mindie/machines.json` 资产表，支持 A2 / A3 双 Die / A5 拓扑探测与 `cann:<version>` 镜像识别、1-RTT 容器绑定复用，以及实行三级健康准入（`OK > Warning > Alarm`）的 `HostQueue` 租约 |
| **📐 因果性能仿真引擎** | CLI: `mindie sim`<br>可选 MCP: `mindie_workflow` (`workflow: "sim"`) | 纯 CPU **五层因果性能仿真管线**（56 个内置模型 + 5 类工作负载画像），支持混部/PD 分离求解、双语 `.xlsx`/离线 `.html`/2-Tier `trace_view.json` 原子导出、`--stdout-only` 零落盘及预检耗时准入与 `<= 2 s` 零孤儿并发池 |
| **🔬 原地性能剖析与算子 ABI** | CLI: `mindie profiler` (`prof`) | 受控 `msprof` 采集、远端原地只读流式剖析（`sql` 强制单条只读守卫、全量 56 模型 `export-sim-case`、macOS `/var` 符号链接安全锚定、UTF-8 BOM/CRLF 兼容）、免头文件 `181` 算子 ABI 查询及冷 L2 独立算子复现生成 |
| **🪲 零污染调试与环境预检** | CLI: `mindie dbg` (`debug`), `mindie check` | 零 `torch` 导入的 CANN/RTS 错误码速查（`decode-code`）、流式 `plog` 根因分诊（`triage`）、`ACLGraph` 捕获守卫、`Safe Capsule v2` 精度定位，以及 8 字节 `safetensors` 头显存与 HCCL 预检 |
| **🔄 可恢复标定工作流与实验账本** | CLI: `mindie workflow` (`wf`), `mindie exp`<br>可选 MCP: `mindie_workflow` | 针对耗时数十分钟至数小时的实机栈标定保留 SQLite 断点续跑（`calibrate-stack`）与 SHA-256 产物封签；多卡型 Pareto 求解已收口至无状态 `mindie sim ceiling`，搭配四阶段 AB/BA 科学实验账本 |
| **🛡️ 自诊断、可观测与生命周期** | CLI: `mindie doctor`, `diag`, `dfx`, `install`, `update`, `sharing` | 零写入全局体检（`doctor`）、写时自动脱敏的 `4 × 1 MiB` 本地故障环与 `<= 1 MiB` 离线诊断包（`diag bundle`）、实时任务进度透视（`dfx status`），以及双槽位原子升级与秒级回滚 |

---

<a id="architecture"></a>

## 🏗️ 架构全景：单包零守护底座与自适应卸载

MindIE-Agent `v0.2.0` 将全部控制面能力整合为**单一纯 Python 发行包**（仅依赖 `PyYAML` 与 `packaging` 两个第三方库），不驻留任何后台守护进程，不在控制面导入 `torch` / `torch_npu`，并通过**四级算力自适应卸载（`T0–T3`）**将每类任务精准调度到最合适的算力层：

```mermaid
flowchart TB
  subgraph Hosts["🧑‍💻 9 款主流 AI 编程客户端与开发者终端"]
    H1["Claude Code · Codex CLI · Antigravity · Kimi CLI · ZCode"]
    H2["OpenCode · DSH · WorkBuddy · OMP · Developer Shell"]
  end

  subgraph Surface["🔌 零前置绑定统一入口层 (Single Stable Entry Shim)"]
    MCP["聚合 MCP 网关 (11 个常驻原生方言工具 + 可选 workflow)"]
    CLI["超轻量懒加载 CLI (mindie / mindie-agent · 24 个子命令)"]
  end

  subgraph Core["⚙️ 单包无环核心服务与双引擎 (Zero Daemon · Zero Control-Plane torch)"]
    KB["🧠 四级工程知识引擎 (542 单元 · 条件匹配 · 脱敏蒸馏)"]
    Svc["🎯 远端与集群协同服务 (remote · coord HostQueue · check · debugger · diag)"]
    Eng["📐 隔离性能双引擎与编排 (mindie sim 五层因果仿真 · mindie profiler · exp · workflow)"]
  end

  subgraph Offload["🚀 四级算力自适应卸载目标 (T0-T3 Adaptive Offloading)"]
    LocalCPU["💻 T0/T1 本地与编译加速 CPU (纯 CPU 因果仿真 · 8B 权重头扫描 · 毫秒级检索)"]
    RemoteStream["🔍 T2 远端原地流式解析 (GB 级 msprof / plog 只读剖析 · 仅回传 KB 级摘要)"]
    AscendCluster["🔥 T3 远端受控昇腾集群 (Ascend 910B A2 · 910C A3 · 950DT A5 租约执行)"]
  end

  H1 & H2 --> MCP & CLI
  MCP --> KB & Svc
  CLI --> KB & Svc & Eng
  KB & Eng --> LocalCPU
  Svc & Eng --> RemoteStream
  Svc & Eng --> AscendCluster
```

<details>
<summary>🔍 <b>面向生产与企业环境的五大底层工程保障（点击展开）</b></summary>

1. **轻量纯净与极速冷启动**：纯 Python `py3-none-any` 单包架构，仅含 `PyYAML` 与 `packaging` 两个运行依赖，`mindie --version` / `--help` 冷启动 `< 25 ms`。
2. **双槽位原子升级与无代际稳定垫片**：客户端配置永久指向稳定的 `$MINDIE_DATA_HOME/current/mindie_shim.py`；升级在独立候选槽位预验通过后原子切换指针，`.inuse` 文件锁确保活跃会话零中断，随时可 `mindie update rollback` 一键回退。
3. **三态结果与回执诚实性**：所有命令与协议严格区分“成功（`succeeded`）”、“失败（`failed`）”与“远端副作用待确认（`unknown`，退出码 `11`）”，绝不静默吞错，也不会盲目重试不确定外部写入。
4. **本地优先与双层失效关闭脱敏**：默认 `local-only`；本地诊断环在落盘前即执行写时脱敏（自动抹除私钥、Token、内网 IP 与凭据），`--channel-url` 在持久化与回读时自动清洗内嵌凭据/令牌，任何显式授权外发均须通过内置脱敏与 `gitleaks >= 8.30.1` 双重门禁。
5. **全平台原生适配与主机算力安全防护**：完整覆盖 macOS、Linux、WSL2（主动阻断不安全的 DrvFS `/mnt/c` SQLite 挂载）与 Windows 11 原生 PowerShell（签名 Python、UTF-8 BOM 兼容、无黑框作业与 NTFS 瞬态重试）。重负载仿真执行前强制 **Pre-Flight ETA 预检准入**（退出码 `3` 卸载指引），并经 **`BoundedMapPool` v2**（`<= 16 GiB`/Swap 限流，macOS `kqueue` / Win32 Job / Linux `PR_SET_PDEATHSIG` + `pidfd` **`<= 2 s` 零孤儿清理**）与纯 `stderr` `mindie-sim-heartbeat/1` 心跳帧保护本机安全与 `stdout` 纯净。

</details>

---

<a id="verification"></a>

## 📊 昇腾真机实测精度与边界声明（`v0.2.0`）

MindIE-Agent `v0.2.0` 的因果性能仿真与对账体系已在昇腾 **A2 / A3 / A5** 实测语料上完成全量确定性冻结验证（完整表格详见 **[`v0.2.0` 发布说明](./docs/releases/v0.2.0.md)** 与 **[多平台与实机验证体系](./docs/verification.md)**）：

| 验证维度 | 锁定实测结果 |
| --- | --- |
| **独立算子微基准与物理下界（`L*`）** | `1,159 / 1,224` 有效用例 **`0 / 1,159`** `L* > Obs` 且 **`0 / 1,159`** `L* > dur`（`0.000 us` 漂移）；Band A 中位 **`10.01%`** / P90 **`33.14%`**，Band B 中位 **`10.76%`** / P90 **`51.71%`**，Band C 中位 **`8.51%`** / P90 **`43.17%`**。 |
| **端到端真机精度与多拓扑排序** | 建模范围覆盖 **`91.6%`（`806 / 880`）**，Prefill 缩放 **`98.7%`（`77 / 78`）**；A5 单并发 Prefill：`qwen3-32b` **`12.86%`**、`qwen3-8b` **`14.60%`**、`qwen3.6-27b` **`16.73%`** MedAPE；A5 8-Die 整网 Decode（`n=161`）**`20.97%` MedAPE**，多拓扑 Kendall 排序 **`τ_b = 0.867`**（`>= 0.80`）；代表配置 `qwen3-32b` W8A8 **`1.5%`**、`kimi-k2.5` 16L **`2.0%`**、`deepseek-v3.2` 16L FP8 **`9.8%`**；**`9 / 9`（`100%`）** 保持 `EAGER > PIECEWISE > FULL_DECODE_ONLY`（`deepseek-v3.2 b=1` `FULL_DECODE_ONLY` 误差 **`1.3%`**）。 |
| **四层对账与集合通信守恒** | 全量 12 组整网保留用例 **`0 / 12`** 瀑布守恒违背；真机 A5 8-Rank 集合通信 **`74 / 74`（`100%`）** 匹配（`allgather` 线缆字节比 `tp8 = 1.00042`、`dp2_tp4 = 1.00021`）；A3 整网对账包 **`0 / 9,067`** `L*` 不一致项。 |

> **透明边界与 `v0.2.1` 路线声明**：`tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json` 在 `v0.2.0` 保持未封存（`non_release_fixture: true`，传入 `--require-sealed-r3` 严格失效关闭）。Ascend 910C (A3) `26.2.rc1` 配套 `communication.json`/`trace_view.json`、Ascend 950DT (A5) 8-Rank 均衡/2×偏斜 EPLB 轨迹、以及 EAGER/PIECEWISE Python 主机下发开销建模计划在 `v0.2.1` 补齐并完成封存。

---

<a id="hosts"></a>

## 🔌 九大 AI 编程客户端原生支持

同一套运行时底座通过纯函数方言适配器自动匹配 **9 款 AI 编程客户端**的工具命名规范与配置体系，首次调用即可直接工作——无需前置 Hook 握手、无需激活命令、对非昇腾项目零侵入：

| 客户端 | 标识 (`--host`) | 工具方言族 | 集成亮点 |
| --- | :---: | :---: | --- |
| **OpenAI Codex CLI** | `codex` | `codex` | 原生 `openai.yaml` 清单、企业代理/证书环境变量透传与 3 秒原生 `Interrupt` 级联取消 |
| **Claude Code** | `cc` | `claude_wb` | `.claude-plugin` 原生插件清单、零 Hook 静默按需挂载与 `remote_Read`/`remote_Bash` 风格对齐 |
| **Google Antigravity** | `agy` | `agy` | 自动识别 macOS `/Applications/Antigravity.app` 与 CLI，对齐 `remote_read_file`/`remote_run_command` |
| **Kimi CLI** | `kimi` | `kimi` | 静态绝对路径 `mcp.json` 与原生 Skills 挂载（`kimi_mcp_json_and_skills`），配齐精简系统提示词且不触碰宿主 `installed.json` |
| **OpenCode** | `oc` | `canonical` | 基于零依赖 `@mindie-agent/host-js` 的原生 ESM 插件与文件修改时间缓存优化 |
| **DeepSeek Harness (DSH)** | `dsh` | `canonical` | Cordis YAML 动态数组补丁与环境前缀隔离，开箱静默挂载全部远端与知识工具 |
| **Tencent WorkBuddy** | `wb` | `claude_wb` | 支持多账号事务性备份与回滚配置，自动探测 macOS `/Applications/WorkBuddy.app` 与 Windows 客户端 |
| **OMP** | `omp` | `canonical` | 原生 `./index.ts` 扩展与 `omp plugin link` 事务挂载，完整通过跨平台安全与超时门禁 |
| **ZCode** | `zcode` | `claude_wb` | 原子写入 `~/.zcode/cli/config.json`（`mcp.servers`）与 `~/.zcode/skills/`，自动识别 CLI 与 macOS `/Applications/ZCode.app` |

完整协议细节与多端适配原理请参阅 **[AI 编程助手集成架构](./docs/architecture/agent-integration.md)** 与 **[安装、升级与多宿主配置指南](./docs/install-and-update.md)**。

---

<a id="docs"></a>

## 📚 文档导航（按角色阅读）

所有核心文档均提供**默认简体中文（`.md`）**与**地道英文（`.en.md`）**双语版本。你也可以直接从 **[文档中心总览（按角色阅读路线）](./docs/README.md)**（[English](./docs/README.en.md)）开始：

| 文档主题 | 简体中文（默认） | English | 适合读者与核心内容 |
| --- | --- | --- | --- |
| **文档中心与阅读路线** | [文档中心首页](./docs/README.md) | [Documentation Portal](./docs/README.en.md) | AI 助手用户、昇腾研发、性能建模工程师与开源贡献者的分角色学习路径 |
| **安装、升级与 9 大客户端** | [安装与客户端集成](./docs/install-and-update.md) | [Install & Host Setup](./docs/install-and-update.en.md) | 一键安装、双槽位原子升级/回滚、目录布局与 9 款客户端配置 |
| **企业内网、代理与离线部署** | [企业网络与离线指南](./docs/install/enterprise-network.md) | [Enterprise & Air-Gap](./docs/install/enterprise-network.en.md) | 企业 HTTP(S) 代理、自定义 PEM 根证书、内网镜像与纯离线包部署 |
| **CLI 与 MCP 完整参考手册** | [CLI 与 MCP 手册](./docs/cli-and-mcp.md) | [CLI & MCP Reference](./docs/cli-and-mcp.en.md) | 自然语言提示词配方、11 个 MCP 工具、24 个 CLI 子命令与标准退出码 |
| **系统总体架构** | [系统架构说明](./docs/architecture.md) | [System Architecture](./docs/architecture.en.md) | 单包无环分层、核心契约、远端与集群控制面、可观测与生命周期设计 |
| **AI 助手原生集成架构** | [Agent 集成架构](./docs/architecture/agent-integration.md) | [Agent Integration](./docs/architecture/agent-integration.en.md) | 零前置绑定 MCP 网关、静默按需挂载、Token 预算治理与原生逃生通道 |
| **因果性能仿真架构** | [MindIE-Sim 架构](./docs/architecture/mindie-sim.md) | [MindIE-Sim Architecture](./docs/architecture/mindie-sim.en.md) | 五层因果性能仿真管线、硬件原语、C11 编译加速、实测校准与配比求解 |
| **昇腾分级知识语料库** | [知识语料库说明](./corpora/README.md) | [Knowledge Corpus](./corpora/README.en.md) | 9 大昇腾技术领域、542 个四级工程知识单元结构与检索/贡献方式 |
| **隐私模式与安全架构** | [隐私与安全白皮书](./docs/privacy-and-security.md) | [Privacy & Security](./docs/privacy-and-security.en.md) | 五档共享授权、写时与双层外发脱敏、SSH 安全守卫与安全调试胶囊 |
| **官方术语表** | [中英术语与概念参考](./docs/glossary.md) | [Glossary & Concepts](./docs/glossary.en.md) | 核心架构概念、知识分级、算力卸载层级与昇腾领域术语统一定义 |
| **多平台与实机验证体系** | [质量与验证方法论](./docs/verification.md) | [Quality & Verification](./docs/verification.en.md) | 四级自动化测试、跨操作系统宿主验证与昇腾 A2/A3/A5 真机端到端验证 |
| **活文档防漂移治理** | [文档架构与防漂移规范](./docs/doc-governance.md) | [Doc Governance](./docs/doc-governance.en.md) | 代码-文档真值源边界、PR 联动触发器与自动化 CI 门禁体系 |
| **版本发布与门禁流程** | [开源发布流程](./docs/release-process.md) · [`v0.2.0` 发布说明](./docs/releases/v0.2.0.md) · [中文版本总览](./docs/zh/release_notes.md) | [Release Process](./docs/release-process.en.md) · [`v0.2.0` Notes](./docs/releases/v0.2.0.en.md) | 语义化版本、离线包构建、真机实测结果与开源合规红队扫描 |

---

<a id="contributing"></a>

## 🤝 参与贡献（同样推荐交给你的 Agent）

无论是新增算子/框架适配经验、优化因果仿真模型，还是改进多客户端体验，我们都非常欢迎社区 Issue 与 Pull Request！本项目采用**代码与活文档同提交演进**机制，你可以自己动手，也可以直接把需求交给你的 AI 编程助手：

```text
我想为 MindIE-Agent 贡献一个改进：<一句话描述你的新特性、Bug 修复或昇腾工程经验>。
请先阅读仓库根目录的 AGENTS.md、CONTRIBUTING.md 与 docs/doc-governance.md，确认分层边界与术语规范，完成实现、配套测试及中英文文档同步后运行本地静态门禁自检。
```

提交贡献前请查阅 **[参与贡献指南（`CONTRIBUTING.md`）](./CONTRIBUTING.md)**（[中文社区贡献指南](./docs/zh/contributing/contributing.md) · [English](./CONTRIBUTING.en.md)）与 **[AI 研发宪章（`AGENTS.md`）](./AGENTS.md)**。

---

<a id="license"></a>

## 📄 开源许可与合规声明

MindIE-Agent 源码基于 **[木兰宽松许可证 第2版（MulanPSL-2.0）](./LICENSE)** 开源发布，文档适用 CC-BY 4.0。详见 **[许可证声明](./docs/zh/legal/license_notice.md)**、**[安全声明](./docs/zh/legal/SECURITY.md)**、**[免责声明](./docs/zh/legal/disclaimer.md)** 与 **[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)**。
