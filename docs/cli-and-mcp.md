# CLI 与 MCP 工具使用指南

**简体中文** | [English](./cli-and-mcp.en.md) · [文档中心](./README.md) · [系统架构](./architecture.md) · [安装与升级](./install-and-update.md) · [术语表](./glossary.md)

> [!TIP]
> **10 秒速览**：MindIE-Agent 采用 **“精简常驻 MCP + 全能懒加载 CLI”** 双入口协同设计。日常编码与排障时，你只需在 AI 编程宿主中直接用自然语言提问，Agent 会零口令调用 **11 个高频 MCP 工具**完成昇腾知识检索与远端 NPU 读写执行；遇到集群编排、因果性能仿真、GB 级 `msprof` 原地流式剖析或严谨 AB/BA 实验时，人类开发者与 AI Agent 共用同一套 **`mindie`（`mindie-agent`）CLI** 按需深入。

---

## 为什么同时提供 MCP 与 CLI？

将上百个昇腾基础设施子命令全部塞进 MCP `tools/list`，不仅会每轮白白吞噬上万常驻上下文 Token，还会干扰模型的工具路由准确率。MindIE-Agent 按使用频次与交互形态将能力拆分为互补的两层：

```mermaid
flowchart LR
  User["开发者 / AI 编程宿主"]
  MCP["常驻 MCP 网关<br/>mindie-agent mcp serve<br/>(11 个核心工具 · 零前置绑定)"]
  CLI["按需懒加载 CLI<br/>mindie / mindie-agent<br/>(22 组工程子命令 · 毫秒级冷启动)"]
  KB["四级工程知识库<br/>(535 知识单元 · 9 大领域)"]
  Remote["远端昇腾集群与容器<br/>(SSH 文件/补丁/长作业/租约)"]
  Engines["性能与诊断引擎<br/>(sim · profiler · dbg · check · exp)"]

  User -- "自然语言对话" --> MCP
  User -- "终端执行 / Agent 编排调用" --> CLI
  MCP --> KB & Remote
  CLI --> KB & Remote & Engines
```

| 交互入口 | 设计定位 | 适用场景 |
| --- | --- | --- |
| **聚合 MCP 网关**（`mindie-agent mcp serve`） | **零前置绑定 MCP 调用** + **静默按需挂载（零唤醒口令）** | 跨 8 大 AI 编程宿主随时检索昇腾经验库，像操作本地目录一样读写远端 NPU 主机/容器代码、打补丁、跑测试与管理后台长作业 |
| **统一懒加载 CLI**（`mindie` / `mindie-agent`） | 22 个标准子命令 + 6 个短别名，统一支持 `--json` 与 `--schema` | 远端主机与容器开通、无守护进程设备租约队列（`HostQueue`）、五层因果性能仿真管线（`sim`）、远端原地只读流式剖析（`profiler`）、零上下文故障分诊（`dbg`）与实验账本（`exp`） |

---

## 自然语言实战：直接对 AI Agent 这样说

安装完成后无需输入任何唤醒斜杠命令。在 **Claude Code、OpenAI Codex CLI、Google Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy 或 OMP** 中，你可以直接用自然语言驱动完整的昇腾研发闭环：

| 你对 AI Agent 说的话 | Agent 在幕后执行的协同动作 | 你直接获得的交付结果 |
| --- | --- | --- |
| *“连上远端昇腾机 `dev@192.0.2.10`，看看上面有几张 NPU 卡、哪些容器空闲，把默认目标设好。”* | 引导安全输入凭据执行 `mindie host auth` / `mindie probe` → 自动识别 Ascend 910B (A2) / 910C (A3) / 950DT (A5) 拓扑与容器状态 | 完成 SSH 免密配置、落盘默认目标别名，并输出每张 NPU 的显存余量与可用容器清单 |
| *“先别占真机卡，帮我推演一下在 32 张 Ascend 910C (A3) 上跑 128K 上下文推理，Prefill/Decode 怎么配比能满足 TPOT <= 30ms？”* | 调用 `mindie sim report` / `mindie sim solve` 运行五层因果性能仿真管线，无需任何物理 NPU | 生成显存容量账本、最优并行与 PD 分离拓扑、算子级 MFU/MBU 拆解，以及可直接用 MindStudio Insight 打开的 `trace_view.json` 与 `.xlsx` 对比表 |
| *“远端容器跑 `vllm-ascend` 图捕获报了 `EZ9999` 和 `507015`，帮我定位根因并修掉。”* | `kb_query` 按芯片与框架检索四级工程知识单元 → 远端流式执行 `mindie dbg decode-code` 与 `mindie dbg triage` → 通过 `remote_*` 原语打补丁复测 | 无需拉回整包 `plog`，几秒内给出错误码解释、首个根因异常栈、匹配的历史排障规程（`L2` SOP）及验证通过的修复补丁 |
| *“远端 `/data/prof_run1` 有一份刚采完的 `msprof` 数据，帮我看看 Decode 阶段慢在通信还是算子访存。”* | 远端原地执行 `mindie profiler analyze --root /data/prof_run1 --auto-step`（零原始大文件回传） | 保持 GB 级原始 Trace 留在远端服务器，仅回传几 KB 的关键热点算子、HCCL 通信占比与流水气泡归因摘要 |
| *“这台 8 卡开发机有同事在共用，帮我安全申请 2 张空闲 NPU 跑算子基准测试，别撞卡。”* | 调用 `mindie lease run default --count 2 -- <cmd>` 接入无守护进程设备租约队列（`HostQueue`） | 自动校验每 Die 空闲 HBM、分配单调围栏令牌（Fence Token）隔离 `ASCEND_RT_VISIBLE_DEVICES`，跑完即刻释放租约 |

---

## MCP 工具目录与八端宿主方言映射

宿主插件通过无代际稳定入口垫片自动拉起聚合 MCP 网关，开发者也可在自定义客户端中手动启动：

```bash
mindie-agent mcp serve [--host <codex|cc|agy|dsh|kimi|wb|oc|omp>] [--surface <all|remote|kb|workflow>]
# 导出 CLI 参数 Schema（零副作用）
mindie-agent mcp --schema
```

### 工具面（`--surface`）按需裁剪

多个工具面可通过逗号组合（例如 `--surface all,workflow`）：

- `all`（默认）：同时挂载 **2 个四级工程知识工具** + **9 个远端 NPU 原生开发工具**（共 **11** 个常驻工具）。
- `kb`：仅暴露 `kb_query` 与 `kb_explain`（适合纯本地昇腾知识问答场景）。
- `remote`：仅暴露 9 个远端文件、搜索、命令执行与后台任务工具。
- `workflow`（按需选配，Schema 体积 `445 B`）：额外挂载 `mindie_workflow`，支持通过 MCP 启动、查询、恢复、对账或中止可恢复工程工作流（`profile-capture`、`calibrate-stack`、`model-ceiling`、`model-advisor`），以及直接调用有界因果仿真子命令与分段产物读取（`workflow: "sim"`）。
- **受限管理与中断通道**：设置 `MINDIE_MCP_EXPOSE_ADMIN=1` 时额外暴露受限 `remote_admin`（`probe`、`auth_status`、`artifact_pull`、`artifact_push`，严禁明文口令）；Codex CLI 专用 3 秒原生 `Interrupt` 钩子通过内联控制处理器 `mindie_interrupt` 级联取消在途任务，不占用 `tools/list` 上下文预算。

### 通过 `mindie_workflow` 调用因果仿真与有界产物读取

开启 `--surface workflow` 或 `--surface all,workflow` 后，AI Agent 可零前置绑定直接通过 `mindie_workflow` 调用仿真引擎（`action: "start"`、`workflow: "sim"`、不传 `campaign_id`）。支持的 `params.subcommand` 包括 `solve`、`report`、`export`、`reconcile`、`diff-trace`、`structure`（位置参数 `params.case`，可选整数数组 `params.replicas`）、`catalog`（可选位置参数 `params.name`）以及只读分段读取 `read_artifact`；其余 CLI 选项统一以 `snake_case` 标量键值传入（开关型参数设为 `true`）。

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindie_workflow","arguments":{"action":"start","workflow":"sim","params":{"subcommand":"solve","model":"qwen3-8b","hardware":"a3","budget_s":60,"allow_slow_local":true}}}}
```

- **看门狗与耗时预算**：`budget_s` 必须为正有限数且 **`<= 610 s`**（MCP 硬看门狗上限 `630 s`，默认 `300 s`，并在子进程预算后保留至少 `10 s` 清理宽限期）；`allow_slow_local` 为布尔值。若预检耗时准入判定本地算力不足，工具返回 `isError: true`、`status: "local_compute_insufficient"`、`decision: "offload_recommended"`、主机内存/Swap 遥测及精炼的 `recommended_actions`。
- **零 `_meta` 直通与可选进度流**：标准调用无需传递任何 `_meta`、会话随机数或前置钩子；如需在长耗时求解期间流式接收进度，可按需传入标准 MCP `tools/call.params._meta.progressToken`，服务端将发送 `notifications/progress` 并在 `_meta["mindie-sim-heartbeat/1"]` 中附带结构化心跳字段（已完候选数、总候选数、已耗时长、ETA、活跃工作进程数与 RSS）。
- **有界响应（`<= 8,192 B`）与 SHA-256 校验分段读取（`read_artifact`）**：完整的仿真 JSON-RPC 回复严格封顶在 **`8,192 B`**；超出上限时自动将完整结果原子落盘至受管运行目录 `$MINDIE_DATA_HOME/sim/.runs/<run_id>/` 并返回不透明产物描述符 `artifact://<run_id>/<role>`（传入 `stdout_only: true` 可关闭 MCP 溢出落盘；`report` 默认将发布产物写入该托管根目录，显式 `out_dir` 仍控制交付文件落盘位置）。随后可通过 `read_artifact` 分段读取：

```json
{"action":"start","workflow":"sim","params":{"subcommand":"read_artifact","artifact_id":"artifact://<run_id>/<role>","offset":0,"length":4096,"expected_sha256":"<64-hex-digest>"}}
```

每次 `read_artifact` 均先校验整文件 `SHA-256` 摘要，再返回最多 **`4,096 B`** 的 Base64 编码 `data` 分片与 `next_offset` / `eof`（自动拒绝符号链接、目录穿越及摘要不匹配），且路由至只读快车道 `read_pool`。

### 五族宿主原生方言映射表

不同 AI 编程宿主对本地文件与终端工具的参数命名习惯各不相同。MindIE-Agent 在 `initialize` 握手阶段自动识别宿主并冻结对应的纯函数方言适配器，让远端 NPU 工具与宿主内置本地工具保持 **1:1 同构体验**：

| 核心操作 | `canonical`<br/>(`dsh`, `oc`, `omp`) | `claude_wb`<br/>(`cc`, `wb`) | `agy`<br/>(`agy`) | `codex`<br/>(`codex`) | `kimi`<br/>(`kimi`) | 功能说明 |
| --- | --- | --- | --- | --- | --- | --- |
| **知识检索** | `kb_query` | `kb_query` | `kb_query` | `kb_query` | `kb_query` | 按芯片/CANN/框架条件检索四级工程知识导航卡片 |
| **知识精读** | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | 按引用 ID 读取完整知识正文与前置公理闭包 |
| **远端读取** | `remote_read` | `remote_Read` | `remote_read_file` | `remote_read` | `remote_Read` | 读取远端文本行范围（支持负数尾部读取）或图像 |
| **远端写入** | `remote_write` | `remote_Write` | `remote_write_file` | `remote_write` | `remote_Write` | 原子写入远端文件（`overwrite` / `create_only` / `append`） |
| **远端编辑** | `remote_edit` | `remote_Edit` | `remote_edit_file` | `remote_edit` | `remote_Edit` | 精确字符串替换或批量 `edits[]` 原子修改 |
| **远端补丁** | `remote_apply_patch` | `remote_ApplyPatch` | `remote_apply_patch` | `remote_apply_patch` | `remote_ApplyPatch` | 逐文件原子应用补丁，超时可检查 `changed_paths` |
| **文件查找** | `remote_glob` | `remote_Glob` | `remote_find_by_name` | `remote_glob` | `remote_Glob` | 按 Glob 模式检索远端主机或容器内的文件路径 |
| **内容搜索** | `remote_grep` | `remote_Grep` | `remote_grep_search` | `remote_grep` | `remote_Grep` | 正则或固定字符串搜索远端代码与日志 |
| **目录列举** | `remote_ls` | `remote_Ls` | `remote_list_dir` | `remote_ls` | `remote_Ls` | 列举远端目录结构与深度可控条目 |
| **远端命令** | `remote_bash` | `remote_Bash` | `remote_run_command` | `remote_exec_command` | `remote_Bash` | 执行远端命令，超时自动平滑转入后台长作业 |
| **后台作业** | `remote_job` | `remote_Task` | `remote_manage_task` | `remote_write_stdin` | `remote_Task` | 查询状态、增量拉取输出、写入 `stdin` 或停止作业 |
| **作业句柄键** | `job_id` | `task_id` | `TaskId` | `session_id` | `task_id` | 返回结果中标识后台长作业的原生字段名 |

> **统一 `target` 寻址语法**：所有远端 MCP 工具的 `target` 参数均为可选（省略时自动路由至默认已注册开发机/容器），支持已注册别名（如 `a3-dev`）或内联目标规格 `[user@]host:port[/container][:cwd]`（例如 `root@192.0.2.10:22/vllm-dev:/workspace`）。

---

## CLI 全命令速查手册（`mindie` / `mindie-agent`）

安装包同时注册等价命令 `mindie-agent` 与简写别名 `mindie`（以及 SSH 非交互凭据辅助器 `mindie-askpass`）。顶层路由器仅按需懒加载目标子系统，`--version`、`--help` 与 `--schema` 均保持毫秒级零副作用响应。

### 1. 生命周期、宿主集成与健康巡检

| 命令 | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie install` | `--host auto\|all\|<csv>`、`--dry-run`、`--upgrade`、`--airgap`、`--bundle-dir`、`--wheelhouse-dir`、`--corpora`、`--ca-bundle`、`--index-url`、`--no-uv`、`--skip-corpora`、`--privacy`、`--surface`、`--json` | 安装或修复隔离运行时与 8 大 AI 编程宿主垫片配置 |
| `mindie uninstall` | `--host all\|<csv>`、`--purge-data`、`--dry-run`、`--json` | 干净卸载宿主插件注册，可选连同本地配置与语料一并清理 |
| `mindie update` | `status \| check \| apply \| rollback`（支持 `--airgap`、`--bundle-dir`、`--repair`、`--force`、`--json`） | 双槽位原子升级、通道检查、就地修复与一键回滚上一槽位 |
| `mindie doctor` | `--remote`、`--network`、`--json` | **严格零磁盘写入**的本机运行时、远端 SSH 连通性与企业网络代理/CA 健康体检 |
| `mindie sharing` | `status \| set <tier> \| allow-root <path> \| revoke-root <path> \| revoke`（`--json`） | 查看或调整 5 档隐私与共享授权级别及授权项目根目录白名单 |
| `mindie mcp` | `serve [--host <id>] [--surface <csv>]`、`--schema` | 启动标准输入输出（stdio）聚合 MCP 服务网关 |
| `mindie version` | `--version`、`-V`、`--json`、`--schema` | 输出当前版本或标准 `mindie.result/1` 版本信封 |
| `mindie help` | `help [subcommand]`、`--help`、`-h` | 查看全局或指定子命令的使用说明 |

### 2. 远端开发与无守护进程集群编排

| 命令 | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie remote` | `auth (setup\|status\|forget)`、`probe`、`artifact (manifest\|pull\|push)`、`validate`、`read`、`write`、`edit`、`apply-patch`、`glob`、`grep`、`ls`、`bash`、`job` | SSH 免密配置、流式大文件产物传输及全套远端文件/命令/后台作业原语 |
| `mindie host` | `add \| list \| show \| remove \| set-default \| auth \| mesh \| migrate` | 管理远端昇腾机器清单（`machines.json`）、建立多机并行 SSH 互通网格、迁移旧版配置 |
| `mindie probe` | `[alias]`、`--all`、`--refresh`、`--timeout`、`--json` | 并发探测集群 NPU 型号（A2 / A3 双 Die / A5）、HBM 余量与驱动状态 |
| `mindie container` | `create \| bind \| inspect \| remove`（`--framework vllm-ascend\|mindie\|mindie-sd\|xllm\|generic`、`--device-ids`、`--shm-size`） | 一键创建、复用或绑定昇腾开发容器并自动写入默认路由目标 |
| `mindie lease` | `acquire \| status \| list \| heartbeat \| release \| run \| compile \| gang \| reclaim`（`--host-state-dir`） | 通过无守护进程设备租约队列（`HostQueue`）申请单机 NPU、零卡编译槽位或多机 Gang 协同租约；实行三级健康准入策略（`OK > Warning > Alarm` 优先排序准入，`Critical/Fault/Error/Offline` 强制拒收）并拦截非正 TTL |

### 3. 四级工程知识库、预检与零上下文故障诊断

| 命令（含短别名） | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie kb`<br/>*(别名 `knowledge`)* | `query \| explain \| distill \| sync \| publish \| redact \| lint \| publication-check \| doctor \| index` | 本地检索、精读、经验提炼入库、离线语料同步、双重脱敏扫描与社区 PR 发布 |
| `mindie check` | `checkpoint \| env \| preflight`（`--json`、`--schema`） | **零 NPU 占用**上线前预检：8 字节 `safetensors` 头极速扫描（断片、HBM 预算、MoE 假量化、32B 对齐）与环境变量/`/dev/shm/hccl*` 检查 |
| `mindie dbg`<br/>*(别名 `debug`, `debugger`)* | `decode-code \| triage \| slim-moe \| compare-traces \| watch` | 秒级解码 CANN/RTS 错误码、远端原地单遍 `O(1)` 内存流式分诊 `plog`、MoE 模型裁剪与精度追踪对比 |
| `mindie diag`<br/>*(别名 `diagnostics`)* | `status \| bundle \| report \| prune \| trace \| slow` | 查看本地故障环与发件箱状态、导出 `<= 1 MiB` 脱敏离线诊断包、显式上报问题或查看慢操作瀑布流 |
| `mindie dfx` | `status` | 实时查看长时间运行的仿真或剖析任务心跳、阶段进度与卡顿诊断 |

### 4. 因果性能仿真、原地流式剖析与实验编排

| 领域 | 命令（含短别名） | 子动作与核心参数 | 用途说明 |
| --- | --- | --- | --- |
| **Simulator** | `mindie sim` | `report \| solve \| export \| export-trace \| export-xlsx \| matrix \| quickstart \| catalog \| onboard-sku \| onboard-operator \| reconcile \| diff-trace \| obs \| calibrate \| accuracy \| validate \| sweep \| sla \| efficiency \| feature-tracks \| compare \| optimize \| compose \| predict \| graph \| operators \| inspect \| build-accel \| doctor \| remote-guide \| extensions` | 纯 CPU **五层因果性能仿真管线**（56 个内置目录模型 + 5 类工作负载画像）：支持 A2 / A3 / A5 部署寻优、双语导出（`--lang both\|en\|zh`）、只读零落盘（`--stdout-only`）、主机算力预检准入（`--budget-s` / `--allow-slow-local`）、`doctor --no-compile` 与四层实测对账 |
| **Profiler** | `mindie profiler`（`prof`） | `capture \| analyze \| compare \| inventory \| export-sim-case \| doctor \| correlate \| comm \| advisor \| sql \| kernels \| export-raw \| inspect-op \| inspect-op-abi \| fabric-probe \| aclgraph \| version \| bench` | 受控 `msprof` / `torch_npu` 稳态采集、**远端原地只读流式剖析**（`sql` 强制单条只读 `SELECT/WITH/EXPLAIN/VALUES` 且越限报错）、全量 56 模型 `export-sim-case`、P15/P18 与 L0 算子微基准及免头文件算子 ABI 查询 |
| **Experiment** | `mindie exp` | `init \| propose \| screen-import \| gate \| record \| status \| export \| verify \| promote-to-kb` | 科学优化实验账本：源码指纹去重、仿真预筛导入、四阶段 AB/BA 统计门禁、结构化 `EXPERIMENT_NOT_FOUND` 错误映射与一键升格知识库 |
| **Workflow** | `mindie workflow`（`wf`） | `profile-capture \| calibrate-stack \| model-advisor \| model-ceiling`（`--budget-s`、`--allow-slow-local`、`--resume`）与 `status \| list \| inspect \| resume \| reconcile \| abort` | 基于 SQLite 持久化的断点可恢复端到端工作流：`model-ceiling` 支持预算封顶与部分进度回执续跑，`model-advisor` 执行零 NPU 权重头扫描并发布规范部署方案与启动包 |

> **规范嵌套路由与兼容别名**：日常使用推荐规范嵌套 `mindie sim` 子命令：`predict (service|step|tiers|call)`、`inspect (case|structure)`、`compare (skus|study|cohorts)`、`obs (inventory|index|find|rows|validate|accuracy|scoreboard|subgraph-parity|bench-packets|diff-campaigns)`、`calibrate (record|bind-profiler)` 以及 `doctor` / `remote-guide`（`mindie sim doctor --no-compile` 支持零编译只读就绪体检）。平铺别名（`predict-step`、`predict-service`、`predict-tiers`、`compare-skus`、`compare-cohorts`、`study`、`structure`、`observations`）继续保留以兼容既有脚本。`mindie sim report --from-script` 通过 `STACK_HOOKS` 规范化 `vllm-ascend` 的 `FULL_DECODE_ONLY` 配置，并可解析用户主目录下的本地 HuggingFace 权重配置，同时在全部产物与错误路径中将私有路径脱敏为 `<redacted>`。`mindie doctor` 与 `mindie diag status` 均以纯只读方式读取 GitHub CLI `hosts.yml`（零 `gh` 子进程、零磁盘写入）。

### `mindie sim` 与工作流执行契约（双语导出、零落盘与主机算力防护）

- **双语原子导出（`--lang both|en|zh`，默认 `both`）**：`report`、`export` 与 `export-xlsx` 默认同时生成中英双语 Excel 工作簿（`*_en.xlsx` 与 `*_zh.xlsx`）、零外网依赖离线交互式看板（`.html`）、双层 `msprof` 时间线（2-Tier `trace_view.json`，`< 25 MB`）及 `< 8 KB` 的 `agent_brief.json`；所有文件先在临时目录落盘、完成 `fsync` 与 `SHA-256` 校验，再通过 `.runs/<run_id>/` 与 `artifact_manifest.json` 原子发布。
- **只读零落盘与退役参数**：`solve`、`sweep`、`sla`、`matrix`、`export`、`compose` 与 `report` 均支持 `--stdout-only`，在严格零磁盘写入、零溢出落盘的只读模式下直接返回内联 `mindie.result/1`（`<= 16,384 B`）。旧版标量 `--prefix-hit-rate` 参数已退役，请改用结构化前缀缓存与工作负载会话参数（`--workload`、`--prefix-cache-mode`、`--prefix-read-mode`、`--prefix-cache-key`）。
- **主机算力预检准入与进程安全**：大规模网格求解（`solve`、`sweep`、`sla`、`matrix`、`export`、`compare-skus` 与 `workflow model-ceiling`）执行前会自动探测本机可用 CPU/内存/Swap 压力与 C11 加速状态；当无 C11 加速或受限主机预估耗时超过 `120 s`（或内存压力进入 `critical` 态）时快速拦截并返回退出码 `3`（`status: "local_compute_insufficient"`、`decision: "offload_recommended"`），附带远端卸载（`--target auto`）、本地编译加速（`mindie sim build-accel`）、缩小搜索空间或显式放行（`--allow-slow-local` / `--budget-s <秒>` / 环境变量 `MINDIE_SIM_BUDGET_S`）四步指引。
- **零 `stdout` 污染心跳与断点续跑**：运行进度以 `mindie-sim-heartbeat/1` 帧仅输出至 `stderr`（可用 `--quiet` 关闭），严格保证 `--json` / `--stdout-only` 下标准输出 `0` 污染；收到 `SIGINT`/`SIGTERM` 时（退出码 `130`）在 **`<= 2 s`** 内清理全部子工作进程（`0` 孤儿残留）。使用 `mindie workflow model-ceiling --budget-s <秒>`（亦可用于 `--resume <campaign_id>`）可在触达时间预算时保留已完成网格单元与结构化部分回执（`partial_budget_exceeded` / `domain_outcome: "partial"`），随时无损续跑。

### 高频开发者 CLI 实战命令

```bash
# 1. 注册远端昇腾开发机、配置免密公钥并探测 NPU 与容器拓扑
mindie host add a3-dev --host 192.0.2.10 --user root --machine-type A3 --default
mindie host auth a3-dev --prompt --discover
mindie probe a3-dev --refresh

# 2. 启动模型前执行零 NPU 权重头与环境变量预检
mindie check preflight --json

# 3. 解码昇腾错误码并远端流式分诊最新 CANN plog（无需拉回日志文件）
mindie dbg decode-code EZ9999
mindie dbg triage a3-dev --root /root/ascend/log --window-sec 600 --json

# 4. 纯 CPU 一键求解最优推理部署方案并导出 Excel 与 MindStudio Insight Trace
mindie sim quickstart
mindie sim report --model qwen3-32b --hardware a3 --num-devices 8 --context 32k --deployment-mode colocated --tpot-ms 25 --out-dir ./sim_out

# 5. 免安装 CANN 头文件检索算子 C-ABI 签名，或从实测 Trace 生成冷 L2 独立算子复现脚本
mindie profiler inspect-op-abi --version 9.3 --list
mindie profiler inspect-op-abi aclnnFusedInferAttentionScoreV2 --version 9.3 --json
mindie profiler fabric-probe --world-sizes 2 --aicpu --fit-p18 --dry-run

# 6. 在设备租约保护下安全运行 4 卡基准测试，或续跑中断的工程工作流
mindie lease run a3-dev --count 4 --per-die-hbm-mb 40000 -- pytest tests/npu_smoke.py
mindie workflow list --json
mindie workflow resume <campaign_id>
```

---

## 四级工程知识库检索与沉淀指南

MindIE-Agent 内置结构化昇腾工程知识语料库（`535` 个知识单元与 `117` 份实测证据文件，覆盖 `vllm-ascend`、`operators`、`infer-core`、`infer-distributed`、`infer-observability`、`infer-ops-compat`、`mindie-sd`、`xllm` 与 `agent-engineering` 9 大技术域）。关于完整概念定义，请参阅[术语表](./glossary.md)。

### 四级工程知识单元模型

1. **硬件与软件公理契约（`L1`）**：芯片物理参数、内存对齐硬约束、框架与 CANN 版本兼容边界及可复现基准测量值。
2. **标准排障规程（`L2` SOP）**：针对特定报错签名、通信挂死、图捕获失败或精度发散的分步排查与修复手册。
3. **端到端研发工作流（`L3`）**：新模型 0-day 适配、分布式特性联调与性能剖析闭环流程。
4. **实证代码与配置调优模式（`L4`）**：附带真实硬件前后对比证据、适用前提与已排除负向尝试（`rejected_history`）的优化方案。

### 高效检索、本地提炼与安全共享

```bash
# 按观测条件检索轻量导航卡片（默认开启渐进展开，避免撑爆上下文）
mindie kb query "ACLGraph capture stream mismatch" \
  --conditions '{"soc":"Ascend910C","framework":"vllm-ascend"}' \
  --token-budget 1200 --json

# 精确读取指定知识单元正文及其前置 L1 公理（reference 模式需钉住 @修订号）
mindie kb explain mindie://vllm-ascend/aclgraph/<unit_id>@1 --intent reference --json

# 将排障或调优成果提炼至本地私有 local/ 目录（与公共 feeds/ 物理隔离，升级永不覆盖）
mindie kb distill \
  --title "Fix HCCL timeout under uneven DP batch padding" \
  --domain infer-distributed \
  --observation "Rank 0 stalls in AllReduce when decode batch=1" \
  --root-cause "Uncoordinated dummy forward graph path across DP ranks" \
  --fix "Align dummy forward token count across all DP ranks before graph replay" \
  --dry-run --json

# 从离线解压语料包同步公共 feeds/（或直接设置 MINDIE_KB_FEEDS_ROOT 免同步只读挂载）
mindie kb sync --json
```

> **安全发布边界**：执行 `mindie kb publish` 向社区仓库提交知识 PR 前，系统会强制校验 `mindie sharing` 隐私授权（需为 `contribute-kb` 或 `contribute-all` 且命中已授权项目路径），并通过本地脱敏扫描 + `gitleaks >= 8.30.1` 双重防线校验，详见[隐私与安全指南](./privacy-and-security.md)。

---

## 结构化 JSON 输出契约与统一退出码

为了方便 AI Agent 与自动化流水线零正则解析，所有核心 CLI 命令均支持 `--json`（或环境变量 `MINDIE_OUTPUT_FORMAT=json`）输出统一单行/结构化 `mindie.result/1` JSON 信封，并支持通过 `--schema` 零副作用导出 `mindie-cli-schema/1` 参数规范：

```bash
mindie --schema
mindie remote --schema
mindie --version --json
```

### `mindie.result/1` 三态结果与回执诚实性字段

| 字段 | 类型 / 取值 | 语义说明 |
| --- | --- | --- |
| `outcome` | `"succeeded" \| "failed" \| "unknown"` | **三态结果**：明确区分成功、确定性失败与外部副作用未决（如单次网络提交中断），绝不伪造成功 |
| `effect_state` | `"not_applied" \| "completed" \| "failed" \| "unknown"` | 标识外部状态是否已被修改；当为 `"unknown"` 时强制标记 `retryable: false` 并给出对账命令 `reconcile_command` |
| `payload` / `spill` | `object \| null` | 返回业务数据；当序列化体积超过阈值（CLI 默认 `16,384 B`）时自动落盘并填充带 SHA-256 校验的 `spill` 文件指针（`--stdout-only` 下禁止落盘） |
| `input_repair` | `InputRepairHint[]` | 参数缺失或拼写错误时返回确定性的单步自修复建议（含 `field`、`expected`、`example`），供 AI Agent 一步修正重试 |
| `degraded` / `degraded_reasons` | `bool` / `DegradedReason[]` | **拒绝静默降级**：任何显式降级路径均附带结构化原因码与影响说明，绝不暗中吞错 |
| `receipt_unconfirmed` / `receipt_warning` | `bool` / `string \| null` | **回执诚实性**：当远端或主操作已成功、仅本地回执记账异常时，保持 `exit_code: 0` 与 `is_error: false`，同时如实附带告警 |

### Profiler Trace 结构

`mindie profiler analyze` 在 `layer_count` 中报告主干层数，并在 `components` 中列出实测组件，包括检测到的草稿模型和视觉编码器。`step_source` 为 `native_marker` 时，步数来自导出的原生步标记。值为 `inferred_forwards` 时，步数来自主组件的完整前向次数。两种依据均缺失时，值为 `none`。`complete_forward_count` 统计所有组件的完整前向次数。计数缺失时，`unsliceable_reason` 提供一个原因码。

完整报告记录每次实测前向的纳秒时间边界、从 0 开始的 CSV 数据行索引、图或模型 ID 及结束标记。对于 `Step` 为空且缺少开始时间列的 CANN `step_trace_time.csv`，`step_accounting.cann_summary_by_rank` 保留其汇总指标。

### 统一退出码（`ExitCode`）

| 退出码 | 常量名 | 触发场景与处理建议 |
| --- | --- | --- |
| `0` | `OK` | 操作成功完成（含主操作成功但附带 `receipt_warning` 的情形） |
| `1` | `RUNTIME_ERROR` | 运行期执行失败或状态文件损坏（读取 `error_code` 与 `remediation` 排障） |
| `2` | `USAGE_ERROR` | 命令行参数错误、未知子命令或输入校验未通过（查看 `input_repair` 或运行 `--schema`） |
| `3` | `DOMAIN_GATE_3` | 领域准入门禁拦截（例如 `sim` 预检耗时准入 `local_compute_insufficient` / `offload_recommended`、预算耗尽 `partial_budget_exceeded`、SLA 不可行、`profiler compare` 签名不可比，或 `exp gate` 命中重复候选） |
| `4` | `DOMAIN_GATE_4` | 领域一致性校验冲突（例如剖析数据内部守恒或时序一致性违例） |
| `10` | `PRECONDITION_DENIED` | 环境前置条件不满足（例如误将运行时置于 WSL2 DrvFS `/mnt/c` 挂载盘、缺少签名 Python 3.11+ 或企业 CA 证书无效） |
| `11` | `UNCERTAIN` / `LOCK_DEFERRED` | 外部副作用状态未决（需先按 `reconcile_command` 对账），或并发升级锁 `update.lock` 忙等待稍后重试 |
| `130` | `CANCELLED` | 用户主动中断（`SIGINT` / `SIGTERM` / `Ctrl+C`，子进程树在 `<= 2 s` 内回收） |

---

## 网关协议保障与环境变量参考

<details>
<summary><b>展开查看 MCP 网关底层并发隔离、输入净化与全局环境变量清单</b></summary>

### MCP 协议与并发保障

- **双帧格式自适应**：`MCPStdioServer` 自动识别 LSP `Content-Length` 头与 NDJSON（`jsonl`）行帧，单帧上限 `32 MiB`，启动期严格保持标准输出 `0` 杂散字节。
- **读写通道隔离守护线程池与瞬时 EOF 退出**：首次收到工具调用前保持 `0` 工作线程（空闲内存 `<= 40 MiB`）；调用时分离只读池 `read_pool`（服务 `kb_*`、`read`、`glob`、`grep`、`ls`、只读作业查询及 `sim read_artifact`）与变更池 `mut_pool`（服务 `write`、`edit`、`apply_patch`、`bash`、`stdin`、`stop` 及计算型仿真），采用有界守护线程池与 `5 s` 更新检查截止预算（拉取上限 `10 s`），确保 `stdin` 遇到 EOF 时立即干净退出零挂死。
- **严格输入净化与零明文密码**：所有工具 Schema 均锁定 `additionalProperties: false`，并在 `< 0.1 ms` 内拦截 `password`、`ssh_password`、未声明的 `_mindie_*` 键以及宿主沙箱越权控制键（如 `dangerouslyDisableSandbox`、`sandbox_permissions`）。SSH 认证统一通过 `mindie remote auth setup` 或 `~/.mindie/ssh/id_ed25519` 密钥管理。
- **超时预算算术与级联取消**：严格满足 `外层超时 >= 内部阶段预算之和 + 清理宽限期`（例如远端命令默认宿主超时 `660 s >= 600 s + 60 s`；仿真通过 `mindie_workflow` 调用时 `budget_s <= 610 s`，硬看门狗 `630 s` 且保留 `>= 10 s` 回收宽限）；收到 MCP `notifications/cancelled` 或 Codex `mindie_interrupt` 时级联终止远端及本地关联子进程。

### 核心环境变量速查

| 环境变量 | 默认值 | 作用说明 |
| --- | --- | --- |
| `MINDIE_DATA_HOME` | POSIX: `~/.local/share/mindie-agent`<br/>Windows: `%LOCALAPPDATA%\mindie-agent` | 隔离运行时槽位、稳定垫片 `current/mindie_shim.py`、仿真 `.runs/` 存储、实验账本与默认数据根目录 |
| `MINDIE_CONFIG_HOME` | `~/.mindie` | 隐私授权 `privacy.json`、远端机器清单 `machines.json` 与 SSH 密钥配置目录 |
| `MINDIE_CACHE_HOME` | `$MINDIE_DATA_HOME/cache` | 更新检查节流状态、C11 加速器缓存与同卷缓存目录 |
| `MINDIE_DIAGNOSTICS_ROOT` | `$MINDIE_DATA_HOME/diagnostics` | 本地 `4 × 1 MiB` 写入即脱敏故障环日志与按需上报发件箱根目录 |
| `MINDIE_OUTPUT_FORMAT` | 未设置（人类可读文本） | 设为 `json` 时全局启用 CLI `mindie.result/1` 结构化 JSON 输出 |
| `MINDIE_SIM_BUDGET_S` | 未设置（按命令默认预算） | 为 `mindie sim` 网格求解与 `workflow model-ceiling` 设置全局墙钟耗时预算（正有限秒数，等价于 `--budget-s`） |
| `MINDIE_DFX_HEARTBEAT` | `1`（开启） | 设为 `0` 时关闭 `stderr` 端 `mindie-sim-heartbeat/1` 进度心跳帧（等价于 `--quiet`） |
| `MINDIE_KB_FEEDS_ROOT` | 未设置 | 直接指向已解压的只读知识语料目录，免 `kb sync` 即可执行离线检索 |
| `MINDIE_COORD_HOST_STATE_DIR` | `/var/tmp/mindie-coord/v2` | 远端服务器上的无守护进程设备租约队列（`HostQueue`）状态目录 |
| `MINDIE_MCP_READ_WORKERS` / `MINDIE_MCP_MUT_WORKERS` | `6`（范围 `4..8`）/ `4`（范围 `2..4`） | 调整 MCP 网关只读工作池与变更工作池线程上限 |
| `MINDIE_MCP_EXPOSE_ADMIN` | `0` | 设为 `1` 时在 MCP `tools/list` 中额外暴露受限 `remote_admin` 工具 |

</details>
