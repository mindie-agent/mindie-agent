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
  CLI["按需懒加载 CLI<br/>mindie / mindie-agent<br/>(24 组工程子命令 · 毫秒级冷启动)"]
  KB["四级工程知识库<br/>(542 知识单元 · 9 大领域)"]
  Remote["远端昇腾集群与容器<br/>(SSH 文件/补丁/长作业/租约)"]
  Engines["性能与诊断引擎<br/>(sim · profiler · dbg · check · exp)"]

  User -- "自然语言对话" --> MCP
  User -- "终端执行 / Agent 编排调用" --> CLI
  MCP --> KB & Remote
  CLI --> KB & Remote & Engines
```

| 交互入口 | 设计定位 | 适用场景 |
| --- | --- | --- |
| **聚合 MCP 网关**（`mindie-agent mcp serve`） | **零前置绑定 MCP 调用** + **静默按需挂载（零唤醒口令）** | 跨 9 大 AI 编程宿主随时检索昇腾经验库，像操作本地目录一样读写远端 NPU 主机/容器代码、打补丁、跑测试与管理后台长作业 |
| **统一懒加载 CLI**（`mindie` / `mindie-agent`） | 24 个标准子命令 + 6 个短别名，统一支持 `--json` 与 `--schema` | 远端主机与容器开通、无守护进程设备租约队列（`HostQueue`）、五层因果性能仿真管线（`sim`）、远端原地只读流式剖析（`profiler`）、零上下文故障分诊（`dbg`）、实验账本（`exp`）与渐进式工具指南（`guide`） |

---

## 自然语言实战：直接对 AI Agent 这样说

安装完成后无需输入任何唤醒斜杠命令。在 **Claude Code、OpenAI Codex CLI、Google Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy、OMP 或 ZCode** 中，你可以直接用自然语言驱动完整的昇腾研发闭环：

| 你对 AI Agent 说的话 | Agent 在幕后执行的协同动作 | 你直接获得的交付结果 |
| --- | --- | --- |
| *“连上远端昇腾机 `dev@192.0.2.10`，看看上面有几张 NPU 卡、哪些容器空闲，把默认目标设好。”* | 引导安全输入凭据执行 `mindie host auth` / `mindie probe` → 自动识别 Ascend 910B (A2) / 910C (A3) / 950DT (A5) 拓扑与容器状态 | 完成 SSH 免密配置、落盘默认目标别名，并输出每张 NPU 的显存余量与可用容器清单 |
| *“先别占真机卡，帮我推演一下在 32 张 Ascend 910C (A3) 上跑 128K 上下文推理，怎么切分并行与 Prefill/Decode 能满足 TPOT <= 30ms？”* | 调用 `mindie sim sweep` / `mindie sim predict --service` / `mindie sim compare` 运行单图主权因果性能仿真，无需任何物理 NPU | 生成逐 Die 显存账本、可行并行与 PD 排序清单、反事实优化对比（`ModelingComparison`）及双向因果瓶颈归因（`CausalExplainMap`） |
| *“远端容器跑 `vllm-ascend` 图捕获报了 `EZ9999` 和 `507015`，帮我定位根因并修掉。”* | `kb_query` 按芯片与框架检索四级工程知识单元 → 远端流式执行 `mindie dbg decode-code` 与 `mindie dbg triage` → 通过 `remote_*` 原语打补丁复测 | 无需拉回整包 `plog`，几秒内给出错误码解释、首个根因异常栈、匹配的历史排障规程（`L2` SOP）及验证通过的修复补丁 |
| *“远端 `/data/prof_run1` 有一份刚采完的 `msprof` 数据，帮我看看 Decode 阶段慢在通信还是算子访存。”* | 远端原地执行 `mindie profiler analyze --root /data/prof_run1 --auto-step`（零原始大文件回传） | 保持 GB 级原始 Trace 留在远端服务器，仅回传几 KB 的关键热点算子、HCCL 通信占比与流水气泡归因摘要 |
| *“这台 8 卡开发机有同事在共用，帮我安全申请 2 张空闲 NPU 跑算子基准测试，别撞卡。”* | 调用 `mindie lease run default --count 2 -- <cmd>` 接入无守护进程设备租约队列（`HostQueue`） | 自动校验每 Die 空闲 HBM、分配单调围栏令牌（Fence Token）隔离 `ASCEND_RT_VISIBLE_DEVICES`，跑完即刻释放租约 |

---

## MCP 工具目录与九端宿主方言映射

宿主插件通过无代际稳定入口垫片自动拉起聚合 MCP 网关，开发者也可在自定义客户端中手动启动：

```bash
mindie-agent mcp serve [--host <codex|cc|agy|dsh|kimi|wb|oc|omp|zcode>] [--surface <all|remote|kb|workflow>]
# 导出 CLI 参数 Schema（零副作用）
mindie-agent mcp --schema
```

### 工具面（`--surface`）按需裁剪

多个工具面可通过逗号组合（例如 `--surface all,workflow`）：

- `all`（默认）：同时挂载 **2 个四级工程知识工具** + **9 个远端 NPU 原生开发工具**（共 **11** 个常驻工具）。
- `kb`：仅暴露 `kb_query` 与 `kb_explain`（适合纯本地昇腾知识问答场景）。
- `remote`：仅暴露 9 个远端文件、搜索、命令执行与后台任务工具。
- `workflow`（按需选配，Schema 体积 `< 450 B`）：额外挂载 `mindie_workflow`，支持通过 MCP 启动、查询、恢复、对账或中止可恢复硬件栈标定工作流（`calibrate-stack`），以及直接调用有界因果仿真子命令与分段产物读取（`workflow: "sim"`）。
- **受限管理与中断通道**：设置 `MINDIE_MCP_EXPOSE_ADMIN=1` 时额外暴露受限 `remote_admin`（`probe`、`auth_status`、`artifact_pull`、`artifact_push`，严禁明文口令）；Codex CLI 专用 3 秒原生 `Interrupt` 钩子通过内联控制处理器 `mindie_interrupt` 级联取消在途任务，不占用 `tools/list` 上下文预算。

### 通过 `mindie_workflow` 调用因果仿真与有界产物读取

开启 `--surface workflow` 或 `--surface all,workflow` 后，AI Agent 可零前置绑定直接通过 `mindie_workflow` 调用仿真引擎（`action: "start"`、`workflow: "sim"`、不传 `campaign_id`）。支持的 `params.subcommand` 与最终 8 个规范 CLI 子命令 1:1 对应：`explain`、`predict`、`compare`、`reconcile`、`sweep`、`catalog`（支持可选位置参数 `params.name`）、`calibrate`、`ceiling`，以及只读分段产物读取 `read_artifact`。其余 CLI 选项统一以 `snake_case` 标量键值传入（开关型参数设为 `true`；可重复参数 `arm`、`combine`、`override`、`fit` 支持传入非空字符串数组）；服务端自动注入 `--json`，并禁止透传 `out`/`output`/`receipt`/`schema`/`help` 等宿主侧控制键。

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindie_workflow","arguments":{"action":"start","workflow":"sim","params":{"subcommand":"sweep","model":"qwen3-8b","hardware":"a3","num_devices":8,"tp_grid":"1,2,4","mode":"step","admission_tier":"structural_probe","budget_s":60,"allow_slow_local":true}}}}
```

此例显式通过 `params.admission_tier` 选择 `structural_probe`（可选值：`certified_shipping`、`structural_probe`、`counterfactual_hypothesis`）。默认 `certified_shipping` 绑定密封五元组认证账本，缺少精确认证覆盖时会拒绝请求；仅做结构探测或反事实假设时可显式传入对应档位，探测结果不可作为已认证性能证据。输入非法字段或已退役历史别名时，工具返回结构化 `SimDiagnosticError` 与单步自修复提示。

- **看门狗与耗时预算**：`budget_s` 必须为正有限数且 **`<= 610 s`**（MCP 硬看门狗上限 `630 s`，默认 `300 s`，并在子进程预算后保留至少 `10 s` 清理宽限期）；`allow_slow_local` 为布尔值。若预检耗时准入判定本地算力不足，工具返回 `isError: true`、`status: "local_compute_insufficient"`、`decision: "offload_recommended"`、主机内存/Swap 遥测及精炼的 `recommended_actions`。
- **零 `_meta` 直通与可选进度流**：标准调用无需传递任何 `_meta`、会话随机数或前置钩子；如需在长耗时扫描期间流式接收进度，可按需传入标准 MCP `tools/call.params._meta.progressToken`，服务端将发送 `notifications/progress` 并在 `_meta["mindie-sim-heartbeat/1"]` 中附带结构化心跳字段（已完候选数、总候选数、已耗时长、ETA、活跃工作进程数与 RSS）。
- **有界响应（`<= 8,192 B`）与 SHA-256 校验分段读取（`read_artifact`）**：完整的仿真 JSON-RPC 回复严格封顶在 **`8,192 B`**；超出上限时自动将完整结果原子落盘至受管运行目录 `$MINDIE_DATA_HOME/sim/.runs/<run_id>/` 并返回不透明产物描述符 `artifact://<run_id>/<role>`（传入 `stdout_only: true` 可在非 `catalog` 子命令上透传 `--stdout-only` 并关闭 MCP 溢出落盘）。随后可通过 `read_artifact` 分段读取：

```json
{"action":"start","workflow":"sim","params":{"subcommand":"read_artifact","artifact_id":"artifact://<run_id>/<role>","offset":0,"length":4096,"expected_sha256":"<64-hex-digest>"}}
```

每次 `read_artifact` 均先校验整文件 `SHA-256` 摘要，再返回最多 **`4,096 B`** 的 Base64 编码 `data` 分片与 `next_offset` / `eof`（自动拒绝符号链接、目录穿越及摘要不匹配），且路由至只读快车道 `read_pool`。

### 五族宿主原生方言映射表

不同 AI 编程宿主对本地文件与终端工具的参数命名习惯各不相同。MindIE-Agent 在 `initialize` 握手阶段自动识别宿主并冻结对应的纯函数方言适配器，让远端 NPU 工具与宿主内置本地工具保持 **1:1 同构体验**：

| 核心操作 | `canonical`<br/>(`dsh`, `oc`, `omp`) | `claude_wb`<br/>(`cc`, `wb`, `zcode`) | `agy`<br/>(`agy`) | `codex`<br/>(`codex`) | `kimi`<br/>(`kimi`) | 功能说明 |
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

> **统一 `target` 寻址语法**：所有远端 MCP 工具的 `target` 参数均为可选（省略时自动路由至默认已注册开发机/容器），支持已注册别名（`a3-dev`）、裸宿主机后缀（`a3-dev-host`，绕过别名绑定的默认容器）、指定容器（`a3-dev/<container>`）或内联目标规格 `[user@]host:port[/container][:cwd]`（例如 `root@192.0.2.10:22/vllm-dev:/workspace`）。

省略 `target` 前请确认已配置默认目标。如果没有默认目标，使用已获授权的别名或明确的主机与端口。本地文件用本地工具处理。

Linux 下，远端连接可跨 MCP 请求复用。结束一个请求不会关闭其他请求仍在使用的连接。收到连接中断回执后，先核对操作状态。

调用 `kb_explain` 时，将 `kb_query` 返回的带版本引用放入 `refs` 数组。每次请求一个条目。
当完整正文和前置资料无法在一条消息中同时送达时，先阅读 `requires` 中的完整前置资料。
按 `continuation_hint` 在同一会话重发请求，保留原条件和用途。若预算过小，请按提示调整
`token_budget`。只有收到所请求的 `units` 正文并确认适用条件后，才能据此操作。
若一次查询多个引用且预算不足，请对照最初的 `refs` 逐个补读未收到的正文。
`budget_excluded` 可能只列出部分缺失条目，文件指针也不能算作已读正文。

---

## CLI 全命令速查手册（`mindie` / `mindie-agent`）

安装包同时注册等价命令 `mindie-agent` 与简写别名 `mindie`（以及 SSH 非交互凭据辅助器 `mindie-askpass`）。顶层路由器仅按需懒加载目标子系统，`--version`、`--help` 与 `--schema` 均保持毫秒级零副作用响应。

### 1. 生命周期、宿主集成与健康巡检

| 命令 | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie install` | `--host auto\|all\|<csv>`、`--dry-run`、`--upgrade`、`--airgap`、`--bundle-dir`、`--wheelhouse-dir`、`--corpora`、`--ca-bundle`、`--index-url`、`--no-uv`、`--skip-corpora`、`--privacy`、`--surface`、`--json` | 安装或修复隔离运行时与 9 大 AI 编程宿主垫片配置 |
| `mindie uninstall` | `--host all\|<csv>`、`--purge-data`、`--dry-run`、`--json` | 干净卸载宿主插件注册，可选连同本地配置与语料一并清理 |
| `mindie update` | `status \| check \| apply \| rollback`（支持 `--airgap`、`--bundle-dir`、`--repair`、`--force`、`--json`） | 双槽位原子升级、通道检查、就地修复与一键回滚上一槽位 |
| `mindie doctor` | `--remote`、`--network`、`--json` | **严格零磁盘写入**的本机运行时、远端 SSH 连通性与企业网络代理/CA 健康体检 |
| `mindie sharing` | `status \| set <tier> \| allow-root <path> \| revoke-root <path> \| revoke`（`--json`） | 查看或调整 5 档隐私与共享授权级别及授权项目根目录白名单 |
| `mindie mcp` | `serve [--host <id>] [--surface <csv>]`、`--schema` | 启动标准输入输出（stdio）聚合 MCP 服务网关 |
| `mindie guide` | `list \| show <topic>`（`bootstrap \| profile \| model \| stack \| replay \| verify`、`--json`、`--schema`） | **零落盘**渐进式加载自主引导、剖析、屋顶线建模、全栈开源 CANN/HCCL/IR 仓定位、小样回放与验收指南（全九端宿主一致） |
| `mindie version` | `--version`、`-V`、`--json`、`--schema` | 输出当前版本或标准 `mindie.result/1` 版本信封 |
| `mindie help` | `help [subcommand]`、`--help`、`-h` | 查看全局或指定子命令的使用说明 |

### 2. 远端开发与无守护进程集群编排

| 命令 | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie remote` | `auth (setup\|status\|forget)`、`probe`、`artifact (manifest\|pull\|push)`、`validate`、`read`、`write`、`edit`、`apply-patch`、`glob`、`grep`、`ls`、`bash`、`job`（支持 `--host-only` / `--container <name>`） | SSH 免密配置、流式大文件产物传输及全套远端文件/命令/后台作业原语（支持显式切换裸宿主机或指定容器） |
| `mindie host` | `add \| list \| show \| remove \| set-default \| auth \| mesh \| migrate` | 管理远端昇腾机器清单（`machines.json`）、建立多机并行 SSH 互通网格、迁移旧版配置 |
| `mindie probe` | `[alias]`、`--all`、`--refresh`、`--timeout`、`--json` | 并发探测集群 NPU 型号（A2 / A3 双 Die / A5）、HBM 余量与驱动状态 |
| `mindie container` | `list \| create \| bind \| unbind \| inspect \| remove`（`--framework vllm-ascend\|mindie\|mindie-sd\|xllm\|generic`、`--mount/-v`、`--no-bind`、`--device-ids`、`--shm-size`） | 一键列出、创建（默认 `--privileged` 并自动挂载昇腾驱动/固件/工具链）、复用、绑定或解绑昇腾开发容器（`--no-bind` 保持默认路由不变） |
| `mindie lease` | `acquire \| status [--all] \| list [--host H] [--all\|--include-expired\|--active-only] \| heartbeat \| renew \| release \| run [--service-port auto[:N] --wait S] \| compile \| gang \| reclaim`（`--host-state-dir`） | 通过无守护进程设备租约队列（`HostQueue`）申请单机 NPU（伙伴防碎片选卡 + 多端口独占分配 `--service-port auto[:N]`）、零卡编译槽位或多机 Gang 协同租约；`status` 与 `list` 默认隐藏已释放/已过期历史（`--all` 查看完整历史，`list --include-expired` 附带已过期项且均准确标为 `expired`）；实行三级健康准入策略（`OK > Warning > Alarm` 优先排序准入，`Critical/Fault/Error/Offline` 强制拒收）并拦截非正 TTL |

### 3. 四级工程知识库、预检与零上下文故障诊断

| 命令（含短别名） | 子动作与核心参数 | 用途说明 |
| --- | --- | --- |
| `mindie kb`<br/>*(别名 `knowledge`)* | `query \| explain \| distill \| sync \| publish \| redact \| lint \| publication-check \| doctor \| index` | 本地检索、精读、经验提炼入库、离线语料同步、双重脱敏扫描与社区 PR 发布 |
| `mindie check` | `checkpoint \| env \| comm \| fabric \| preflight`（`--json`、`--schema`） | **零 NPU 占用**上线前预检：8 字节 `safetensors` 头极速扫描（断片、HBM 预算、MoE 假量化、32B 对齐）、环境变量/`/dev/shm/hccl*`、通信与 Ascend 950 物理互联检查 |
| `mindie dbg`<br/>*(别名 `debug`, `debugger`)* | `decode-code \| triage \| exception \| sanitize \| slim-moe \| precision \| compare-traces \| aclgraph \| capsule \| memory \| watchpoint \| watch` | 秒级解码 CANN/RTS 错误码、远端原地单遍 `O(1)` 内存流式分诊 `plog`、`507015`/`507035` 设备故障 PC 符号化（`exception`）、超时隔离 `mssanitizer`/`npu-check` 规范报告采集（`sanitize`）、MoE 模型裁剪、精度与存储别名对比、ACLGraph 捕获/回放审查与 Safe Capsule 封装 |
| `mindie diag`<br/>*(别名 `diagnostics`)* | `status \| outbox \| bundle \| report \| prune \| trace \| slow` | 查看本地故障环与发件箱状态、导出 `<= 1 MiB` 脱敏离线诊断包、显式上报问题或查看慢操作瀑布流 |
| `mindie dfx` | `status` | 实时查看长时间运行的仿真或剖析任务心跳、阶段进度与卡顿诊断 |

### 4. 因果性能仿真、原地流式剖析与实验编排

| 领域 | 命令（含短别名） | 子动作与核心参数 | 用途说明 |
| --- | --- | --- | --- |
| **Simulator** | `mindie sim` | `explain \| predict \| compare \| reconcile \| sweep \| catalog \| calibrate \| ceiling \| formula-score` | 纯 CPU **单图主权因果性能仿真**（51 份架构 JSON + 90 条权重档案 + 5 类工作负载画像）：统一 `--from-script`（`from_launch()`）、`--format text\|md\|json`、`--out` 原子写入、`--json`、`--stdout-only`、`--schema`、结构化 `SimDiagnosticError`、有序 Trace 对账与无状态多 SKU/PD 帕累托 `ceiling` 求解 |
| **MegaKernel** | `mindie kernel` | `scaffold \| init \| tile-solve \| check \| build \| jit \| comm-fusion \| verify \| overlay` | 模型与真实 Trace 驱动的 MegaKernel 工单生成、洁净室算子模板初始化（含 `TileLang` GEMM 模板）、纯 Python AISS 风格 SRAM/同步/Split-K 分块求解（`tile-solve`）、显式规范 SKU 与 `purpose` 隔离的 Direct-ELF/共享库/5-PIPE 消融构建与离线编译日志诊断（`build --explain-log`）、同进程 `A -> B -> A` 变体热切换会话与能力探测（`jit`）、双 Die `UBMEM`/`URMA`/`HCOMM` 能力探测、`U(s,r)` 路由守恒与槽/信用状态机协议及交叠实测（`comm-fusion`）、通用/ELF 晋级门禁（支持 `--sanitizer-report` / `--require-sanitizer` 跨镜像校验）与零侵入符号链接 Overlay 组合校验 |
| **Profiler** | `mindie profiler`（`prof`） | `capture \| analyze \| compare \| reconcile \| inventory \| export-sim-case \| doctor \| correlate \| comm \| advisor \| sql \| kernels \| op-pipe \| export-raw \| build-shim \| inspect-op \| inspect-op-abi \| fabric-probe \| aclgraph \| version \| bench` | 受控 `msprof` / `torch_npu` 稳态采集、**远端原地只读流式剖析**（含 `op-pipe` 算子管线 BIU/`.npu-rep`/24B&32B 周期环/有符号 5-PIPE 消融剖析与隔离采集，`sql` 强制单条只读 `SELECT/WITH/EXPLAIN/VALUES` 且越限报错）、全量 56 模型 `export-sim-case`、P15/P18 与 L0 算子微基准及免头文件算子 ABI 查询 |
| **Experiment** | `mindie exp` | `init \| task (plan\|add\|next\|claim\|renew\|requeue\|submit\|list\|recover) \| journal (add\|update\|list\|invalidate\|frontier\|critic) \| factor-contrast (factors\|record\|list\|show\|serving-accept) \| propose \| screen-import \| gate \| record \| list \| evaluate \| compare \| promote \| rollback \| status \| campaign \| export \| verify \| promote-to-kb` | 科学优化实验账本：多岛屿假设搜索树（`journal` 支持强类型指标单位/方向/负载分组、`compile_only`/三决策与 `fast_track`/`core_codesign` 角色追踪、前提证伪自动重开与带 `--expected-journal-rev` 防并发改写的 Critic 收尾评审）、三类实验严格隔离（`record` 显式区分 `--build-purpose` 与 `--experiment-class`，`pipe_drop`/`debug_trace` 诊断禁止晋级；`factor-contrast` 提供 `factors`/`record`/`list`/`show`/`serving-accept` 五个叶子命令，以 `--expected-journal-rev` 同事务绑定单因子 `F` vs `F-i` 对照与服务级 AB/BA+回滚验收，并在 `promote` 上以 `--promotion-scope unit_op\|serving`、`--require-serving-acceptance`、`--baseline`/`--baseline-exp-id`、`--launch-cmd-sha256`、`--workload-digest`、`--overlay-sha256` 与 `--evidence-rev` 强绑定当前比较身份）、可重算同源 JIT 源码指纹、仿真预筛导入、四阶段 AB/BA 统计门禁与一键升格知识库 |
| **Workflow** | `mindie workflow`（`wf`） | `calibrate-stack` 与 `status \| list \| inspect \| resume \| reconcile \| abort` | 基于 SQLite 持久化的断点可恢复硬件栈标定流水线（`calibrate-stack`），支持阶段断点续跑、对账、SHA-256 封签与协作中止；原独立采集与部署规划已解耦为原子原语（`profiler`、`check checkpoint`、`sim ceiling`） |

> **`mindie sim` 9 个规范子命令**：`explain`（双向 `Spec -> Policy -> Op -> Kernel -> Bottleneck` 因果归因，`--spec-field` / `--kernel-id` / `--bottleneck` / `--against-trace`）、`predict`（`--step` 单步预测默认或 `--service` 服务级 TTFT/TPOT/吞吐预测）、`compare`（受控反事实 `--arm` / `--combine` / `--interventions` 对比）、`reconcile`（预测内核与实测 `--trace` CSV/JSON 或 `--case`/`--capture`/`--kernel-csv` 四层对账）、`sweep`（`--tp-grid`..`--graph-capture-grid`、`--override-grid`、`--mode step|service`、`--rank-by`、`--budget-s`、`--allow-slow-local`，完整保留 OOM 与失败记录）、`catalog`（`[name]`、`--models`、`--hardware`、`--presets`、`--quant`、`--search`）、`calibrate`（`--sku`、`--bundle`、`--fit`、`--campaign-id`）、`ceiling`（无状态多 SKU / 混部与 PD 分离 Pareto 上限求解、4D 效率拆解与 `< 8 KB` `agent_brief`）与 `formula-score`（单内核资源下界、标定投影与实测门槛）。`mindie doctor` 与 `mindie diag status` 均以纯只读方式读取 GitHub CLI `hosts.yml`（零 `gh` 子进程、零磁盘写入）。

### 离线生成 MegaKernel 工单与晋级验证

同一条命令可重复传入 `--model-config`（支持直接传检查点目录并自动加载同目录 `quant_model_description.json`，也可用 `--no-quant-desc` 关闭；`--sku` 支持 `A5`/`Ascend950DT`/`A3` 等别名）。传入真实采集的 `--trace "$kernel_csv"`（`kernel_details.csv` 或 `op_summary.csv`）时，会在输出目录同步生成按可回收微秒排序的 `trace_hotspots.md` 与推荐 DSL 分层。批量模式下，每个 `--quant-desc` 与同目录唯一的模型配置匹配，根目录 `scaffold_plan.json` 索引各模型工单子目录，`--force` 支持原子替换已有目录；若名称冲突或任一输入无效，整批都不会发布。

```bash
mindie-agent kernel scaffold --model-config "$model" --sku A5 \
  --trace "$kernel_csv" --out "$orders" --force --json
# Direct-ELF 与 TileLang 起始工程必须输出到不同目录，避免后者覆盖前者
mindie-agent kernel init --motif mix_1c2v_gemm_epilogue --sku Ascend950DT_9582 --out "$elf_starter" --force --json
mindie-agent kernel init --motif mix_1c2v_gemm_epilogue --backend tilelang --sku Ascend950DT_9582 --out "$tilelang_starter" --force --json
mindie-agent kernel tile-solve --problem "$problem" --top-k 4 --emit-resource-plan "$out" --json
mindie-agent kernel build --source "$elf_starter/kernel.asc" --sku Ascend950DT_9582 --syntax-only --json
mindie-agent kernel build --explain-log "$compile_log" --json
mindie-agent kernel build --kind shared --source "$elf_starter/kernel.asc" --output "$out" --sku Ascend950DT_9582 --debug-trace --json
# --ablate-all 仅适用于实现全部 5 个 MINDIE_IF_PIPE_* 钩子的 Direct-ELF 源码（标量 MIX 起始模板会显式拒绝）
mindie-agent kernel build --kind elf --source "$five_pipe_src" --entry "$entry" --abi "$abi" --output "$out" --sku Ascend950DT_9582 --ablate-all --json
mindie-agent kernel jit --plan "$plan_file" --dry-run --json
mindie-agent kernel jit --plan "$plan_file" --launcher-so "$LAUNCHER_SO" --json
mindie-agent kernel jit --plan "$plan_file" --no-graph-capture --json
mindie-agent kernel jit --probe-capabilities --json
mindie-agent kernel comm-fusion --probe-capabilities --offline --sku Ascend950DT_9582 --json
mindie-agent kernel comm-fusion --plan "$plan_file" --dry-run --json
mindie-agent kernel comm-fusion --verify-overlap "$TRACE" --json
mindie-agent kernel comm-fusion --bench-2die --backend HCOMM --low-bit-dtype int8 --num-chunks 4 --chunk-rows 64 --hidden-dim 256 --ffn-dim 512 --credit-depth 2 --warmup 2 --iters 5 --out "$out/comm_fusion_bench.json" --json
mindie-agent profiler op-pipe --ablation-json "$ABLATION" --json
mindie-agent profiler op-pipe --biu-db "$BIU_DB" --expected-lane 0:aic --expected-lane 0:aiv0 --window-ns 1000:2000 --json
mindie-agent profiler op-pipe --npu-rep "$rep" --run-id "$run_id" --expected-sku Ascend950DT_9582 --json
mindie-agent profiler op-pipe --cycle-ring "$CYCLE_RING" --cycle-format timer_24b --cycle-meta "$CYCLE_META" --json
mindie-agent profiler op-pipe --collect npu-compute --lease-file lease.json --output-dir "$out/op_pipe_collect" --run-id "$run_id" --expected-sku Ascend950DT_9582 --json -- python3 "$bench"
mindie-agent dbg exception --fault-log "$plog" --binary "$bin" --product Ascend950DT_9582 --json
mindie-agent dbg sanitize --backend mssanitizer --tool memcheck --execution-mode direct_elf \
  --sku Ascend950DT_9582 --variant candidate --entry "$entry" --target-kernel "$entry" \
  --case-id default --worker-id "$WORKER_ID" --run-id "$run_id" --binary "$bin" \
  --artifact-sha256 "$artifact_sha" --release-artifact-sha256 "$release_artifact_sha" \
  --source-sha256 "$source_sha" --headers-sha256 "$headers_sha" \
  --gen-params-sha256 "$gen_params_sha" --abi-sha256 "$abi_sha" \
  --toolchain "$toolchain" --numeric-layout-policy "$layout_policy" \
  --min-hits 1 --expected-calls 1 --timeout 120 \
  --log-dir "$out/sanitizer_logs" --report-out "$out/sanitizer_report.json" --json -- python3 "$bench"
mindie-agent kernel verify --universal-bench "$bench_json" \
  --min-speedup 1.15 --tier deepseek_strict --min-overlap 0.35 \
  --sanitizer-report "$out/sanitizer_report.json" \
  --require-sanitizer-check "candidate:kernel_main:mssanitizer:memcheck:default" --json
mindie-agent kernel verify --bundle "$bundle" --bench-mode steady \
  --timings "$timings" --physics "$bundle/physics.json" --json
mindie-agent kernel overlay --base-package "$base_pkg" --layer "moe:ops/moe.py=$patch" --out "$overlay_dir" --force --json
mindie-agent kernel overlay --verify-receipt "$receipt" --require-kernel "$kernel_id" --min-hits 1 --run-id "$run_id" --expect-rank 0 --json
mindie-agent exp factor-contrast factors --verify-corpus --json
mindie-agent exp factor-contrast record --campaign "$campaign" --spec-file "$spec" --node "$node" --idempotency-key "$idem" --expected-journal-rev 1 --json
mindie-agent exp factor-contrast list --campaign "$campaign" --json
mindie-agent exp factor-contrast show --campaign "$campaign" --contrast-id "$contrast_id" --json
mindie-agent exp factor-contrast serving-accept --campaign "$campaign" --spec-file "$spec" --node "$node" --idempotency-key "$idem" --expected-journal-rev 1 --json
mindie-agent exp record --campaign "$campaign" --exp-id "$exp_id" --evidence-file "$evidence" --build-purpose release --experiment-class single_factor_contrast --json
mindie-agent exp promote --campaign "$campaign" --exp-id "$exp_id" --promotion-scope serving --require-serving-acceptance --baseline-exp-id "$baseline_exp_id" --launch-cmd-sha256 "$launch_sha" --workload-digest "$workload_digest" --overlay-sha256 "$overlay_sha" --evidence-rev 1 --json
```

**9 个 `mindie kernel` 子命令、配套调试/管线命令与目标侧套件（`target_kit` / `native`）**：
- `scaffold`：按模型配置（可选 `--quant-desc`、`--trace`、`--phase decode|prefill`、`--tokens`、`--context`、`--sequences`、`--state-dtype`、`--state-writes-per-step`、`--role main|draft`、`--runtime-spec`、`--force`）离线生成逐层 $L^*$、`sim Proj`、候选调度（相近方案标为 `candidate` 保留对照而非误删）与按非重叠墙钟占用排序的热点报告（独立给出 `step_wall_span_us`、`kernel_union_us`、`uncovered_gap_us` 及仅在边界严格匹配时扣减 $L^*$ 的可回收估计）；可选 `Ascend950DT_9582`、`Ascend910_9362`、`Ascend910_9382` 或 `A5`/`A3` 别名。Decode 默认 96 路、每路 4096 缓存 token，投机/多 token 场景应同时显式指定 `--tokens`、`--sequences` 与 `--state-writes-per-step`。
- `init`：按 9 类通用算子范式与正交 `(motif, backend, sku)` 能力表生成可直接编译验证的洁净室起始工程（支持 `--backend direct_elf|tilelang|triton|...`）：`mix_1c2v_gemm_epilogue`（分组缩放 GEMM+epilogue，默认 `direct_elf` 生成 `.asc`/`build.sh`/`verify_ref.py`/`ParameterABI`，在 `Ascend950DT_9582` 上亦支持 `--backend tilelang` 生成最小 `TileLang` GEMM `.py`/`verify_ref.py`/`bench.py` 且控制面零新增依赖）、`paged_gather_attn`（ABI v2 分页 QK+在线 softmax+Split-KV+设备侧固定/动态 tiling metadata 与按核独占 OR 状态归约）、`stateful_recurrence`（ABI v2 多候选投机状态+卷积历史回滚+影子写集整批提交与按核 OR 状态归约）、`triton_vector_fusion`（Triton `.py` 与 `bench.py`）、`a5_regbase_vector`（A5 `dav-3510` RegBase `.asc`、`build.sh` 与 `ParameterABI`），以及 4 类通用 Direct-ELF / RegBase 模板 `fused_transform`（RMSNorm+RoPE+分组量化）、`multi_stream_residual`（标准残差与非对称 mHC 混合+别名防重叠检查）、`moe_route_permute`（MoE 路由/容量/重排/逆重排）与 `streaming_topk`（跨块全序平局决胜流式 Top-K，均在全 3 款规范 SKU 上支持 `--backend direct_elf`）。
- `tile-solve`：纯 Python 离线 AISS 风格分块求解器（`--problem` JSON、`--top-k`、`--emit-resource-plan`），基于唯一硬件 SKU 真源（`contracts/kernel.py`）对稠密 GEMM（严禁与 Attention Split-KV 混淆）执行 64 位 `byte_range` 校验、低比特按打包轴向上取整、跨 `L1`/`L0A`/`L0B`/`L0C`/`UB` 五级半开存活区间容量检查、核间/核内隔离同步生命周期检查与 Split-K 预算校验，并在 Top-K 中保留多数据流代表与编译后资源复核接口。
- `check` / `build`：`check` 校验 `ParameterABI`、静态资源计划与已链接的 `ET_EXEC` 设备 ELF；`build` 强制要求显式规范 SKU（`--sku Ascend950DT_9582|Ascend910_9362|Ascend910_9382` 或同目录 motif 清单校验，严禁静默将 A3 编译为 A5）、携带产物用途（`--purpose release|debug_trace|pipe_drop|sanitizer|cycle_trace` 及 `--debug-trace` 快捷开关，自动注入 `-DMINDIE_DEBUG_TRACE=1` 并严格拦截非 `release` 产物进入晋级或线上选择，配套有界 `MDBG` 调试轨迹解析器）并将传递包含头文件纳入 `build_key`；支持 `<2s` 语法预检（`--syntax-only`，自动附带 A5 RegBase/Direct-ELF 编译错误修复建议并拒绝将 `.py` DSL 喂给 `bisheng`）、只读离线编译日志诊断（`--explain-log`）、`bisheng -fPIC -shared` 共享库（`--kind shared`）、Direct-ELF（`--kind elf`，支持 `--lease-host` + `--checkout` 远端编译槽）及 5-PIPE 硬件消融矩阵（`--ablate mte2|cube|fixpipe|vec|mte3` / `--ablate-all`）。
- 配套诊断、Sanitizer 与管线剖析：默认只读的设备故障 PC 符号化与版本化寄存器解码归属 `mindie dbg exception`（`--fault-log` + `--binary`，支持 fat `.so`、`--expected-sha256`、`--product`/`--sku`、`--tool-version` 与 `--tool-exit-code`，严禁将 A3 强绑 910B Stars 寄存器，缺失 DWARF 时显式 `symbolization_incomplete` 绝不伪造行号）；`mindie dbg triage` 仅向控制面诊断环写入脱敏事件 ID 与有界脱敏摘要，`mindie diag bundle` 严格拒绝原始业务/设备异常转储文件；超时隔离 `mssanitizer` / `npu-check` 采集归属 `mindie dbg sanitize`（输出规范 `mindie.sanitizer-run-report/2` 报告，零静默降级、区分三层越界边界与 `rc=0` 同步配对错误、强制重解析原始日志并校验 `verified_kernel_hits >= --min-hits`，支持 `--expected-calls` 与 `--worker-id` 独立冻结调用次数与 worker 身份）；5-PIPE 消融剖析、BIU DB（`biu_perf.db`）、版本化 `.npu-rep`（带 `--run-id` / `--expected-sku` / `--expected-binary-sha256` / `--provenance` 防陈旧错用校验与严格 PMU 多维关联）、24B/32B 周期环解码（`--cycle-ring` + `--cycle-meta`）以及带租约的主动 `npu-compute` 采集（`--collect npu-compute --lease-file ... -- <cmd>`）归属 `mindie profiler op-pipe`。
- `jit`：在目标机单 worker 进程内运行有界 `A -> B -> A` 变体热切换会话（`--plan` / `--launcher-so` / `--dry-run` / `--no-graph-capture` / `--benchmark-samples` / `--timeout`，或只读 `--probe-capabilities` 探测 `aclmdlRICaptureGetInfo` 与 `aclmdlRIDestroyRegisterCallback` 能力；默认执行 ACLGraph 捕获，`--no-graph-capture` 仅限 eager 诊断），严格采用唯一物理符号 `<entry>_v_<variant_digest>`、四层缓存、双驻留显存峰值检查、隔离影子副本校验、step 边界 CAS 发布、异步排空后卸载及严格分桶的冷启动 / 热命中 / 新 tile 编译耗时拆解；服务侧 overlay 在 worker 内直接复用同一套 `mindie_agent.kernel.target_kit.jit_runtime` API。
- `comm-fusion`：双 Die 通算融合协议入口，按精确规范 SKU 与真实运行时独立探测 `UBMEM` / `URMA` / `HCOMM` 能力（`--probe-capabilities` / `--offline`），离线校验逐 token 逐目标 rank 去重线量 `U(s,r)`、启动前互验 `send_counts == transpose(recv_counts)` 与每方向每 peer 槽/信用状态机（`--plan` + `--dry-run`），按统一设备时钟核算因果交集 `|union(comm) ∩ union(compute)|`（`--verify-overlap`），并在 2-Die 硬件上依次实测 BF16 同步基线 → BF16 交叠 → 独立低比特切入（`--bench-2die` + `--low-bit-dtype int8|fp8|none` + `--credit-depth`）。
- `verify`：同时支持格式无关的通用基准回执（`--universal-bench`，适用 Triton/TileLang/`.so`/aclnn/Direct-ELF 的 `mindie-universal-bench/1`，支持 `--capture-operations` 联动 `ACLGraphCaptureGuard` 捕获隐患检查，并支持 `--baseline-trace` / `--candidate-trace` / `--baseline-steps` / `--candidate-steps` / `--target-op-pattern` / `--candidate-hit-receipt` / `--require-service-trace` 从步级工作负载多重集匹配的真实前后服务 trace 独立核验候选二进制执行归因与核间空洞变化，不篡改 Gate-1 回执并显式区分 `unit_op_only`、`service_trace_verified` 与 `service_trace_failed`）与 Direct-ELF 交付目录（`--bundle` + `--bench-mode profile|steady|flush` + 独立 AB/BA `--timings` + `--physics`）；两种路径均统一接受 `--sanitizer-report` / `--require-sanitizer` / `--require-sanitizer-check` 进行跨镜像身份绑定校验。
- `overlay`：基于只读原始包构建零侵入符号链接影子目录（`--base-package` + 多个 `--layer LAYER_ID:REL_PATH=SRC` + 按层开关环境变量与 SHA-256 清单），并用 `--verify-receipt` 校验 `KernelHitTracker` 多卡防陈旧命中回执（`--run-id`、`--overlay-sha256`、`--expect-rank`）。
- 目标侧内置套件位于 `mindie_agent.kernel.target_kit`（`stride_diagnostic`、`capture_replay`、`direct_elf_harness`、`hw_probe`、`jit_runtime`、`linearity_sweeper`、`stateful_verify`、`overlay_stacker`、`distributed_bench`、`comm_fusion_bench`）与洁净室原生头文件 `mindie_agent/kernel/native/`（`sku_constants.hpp`、`a5_tile_primitives.hpp`、`a5_tiling_meta.hpp`、`a5_cube_coroutine.hpp`、`a5_resident_scheduler.hpp`、`a5_epilogue_handoff.hpp`、`a5_comm_fusion.hpp`、`schedule_skeletons.hpp`、`cycle_timer.hpp`、`acl_graph_elf_launcher.hpp`、`acl_graph_elf_launcher.cpp`），其中 `hw_probe` 独立提供 `npu-compute`/`msprof`/`npu-smi` 硬件计数器读取与 5-PIPE 消融/硬件路径验证（与 `profiler/` 严格隔离），`sku_constants.hpp` 由 `contracts/kernel.py` 单一硬件真源自动生成并受 CI 防漂移门禁校验，`a5_comm_fusion.hpp` 提供零专有 CANN 头文件的双 Die 槽/信用/消息键状态机原语，`acl_graph_elf_launcher.cpp` 通过 `at_npu::native::OpCommand::RunOpApiV2` 排队并采用显式 `not_capturing | pinned | pin_failed` 状态回滚与销毁回调延迟回收队列以保持 PyTorch/`torch_npu` 异步队列与 ACLGraph 捕获热切换安全。

#### 关键命令完整参数索引（按命令作用域）

下表与实时 `argparse` 解析器保持 1:1 机械对齐（每个命令均同时支持全局 `--json`、`--schema` 与 `--help`）：

| 命令路径 | 完整参数集合（命令作用域） |
| --- | --- |
| `mindie kernel scaffold` | `--model-config`、`--quant-desc`、`--no-quant-desc`、`--sku`、`--out`、`--force`、`--overwrite`、`--role`、`--phase`、`--tokens`、`--context`、`--sequences`、`--state-dtype`、`--state-writes-per-step`、`--runtime-spec`、`--trace` |
| `mindie kernel init` | `--motif`、`--sku`、`--backend`、`--out`、`--force`、`--overwrite` |
| `mindie kernel tile-solve` | `--problem`、`--top-k`、`--emit-resource-plan` |
| `mindie kernel check` | `--elf`、`--entry`、`--abi`、`--resources` |
| `mindie kernel build` | `--source`、`--explain-log`、`--kind`、`--entry`、`--abi`、`--sdk`、`--output`、`--mode`、`--sku`、`--purpose`、`--debug-trace`、`--define`、`--include`、`--flag`、`--ablate`、`--ablate-all`、`--syntax-only`、`--lease-host`、`--checkout` |
| `mindie kernel jit` | `--plan`、`--probe-capabilities`、`--out`、`--launcher-so`、`--benchmark-samples`、`--dry-run`、`--no-graph-capture`、`--timeout` |
| `mindie kernel comm-fusion` | `--probe-capabilities`、`--offline`、`--plan`、`--dry-run`、`--verify-overlap`、`--bench-2die`、`--sku`、`--backend`、`--low-bit-dtype`、`--num-chunks`、`--chunk-rows`、`--hidden-dim`、`--ffn-dim`、`--credit-depth`、`--warmup`、`--iters`、`--timeout`、`--out` |
| `mindie kernel verify` | `--bundle`、`--universal-bench`、`--min-speedup`、`--baseline-trace`、`--candidate-trace`、`--target-op-pattern`、`--baseline-steps`、`--candidate-steps`、`--candidate-hit-receipt`、`--artifact-sha256`、`--service-run-id`、`--service-overlay-sha256`、`--require-service-trace`、`--bench-mode`、`--timings`、`--physics`、`--tier`、`--min-overlap`、`--quality`、`--capture-operations`、`--sanitizer-report`、`--require-sanitizer`、`--require-sanitizer-check` |
| `mindie kernel overlay` | `--base-package`、`--layer`、`--out`、`--force`、`--overwrite`、`--verify-receipt`、`--require-kernel`、`--min-hits`、`--run-id`、`--overlay-sha256`、`--expect-rank` |
| `mindie dbg exception` | `--fault-log`、`--binary`、`--pc-start`、`--core-type`、`--entry`、`--expected-sha256`、`--product`、`--sku`、`--tool-version`、`--tool-exit-code`、`--symbolizer`、`--objdump`、`--timeout` |
| `mindie dbg sanitize` | `--backend`、`--tool`、`--target-kernel`、`--min-hits`、`--expected-calls`、`--timeout`、`--binary`、`--cwd`、`--log-dir`、`--report-out`、`--execution-mode`、`--sku`、`--variant`、`--entry`、`--artifact-sha256`、`--release-artifact-sha256`、`--source-sha256`、`--headers-sha256`、`--gen-params-sha256`、`--abi-sha256`、`--toolchain`、`--numeric-layout-policy`、`--instrumentation-flag`、`--case-id`、`--worker-id`、`--run-id`、`--backend-kind`、`--env`、`--sanitizer-bin`、`--symbolizer-bin`、`--objdump-bin` |
| `mindie profiler op-pipe` | `--biu-db`、`--profile-dir`、`--biu-timeline`、`--npu-rep`、`--run-id`、`--expected-sku`、`--expected-artifact-sha256`、`--expected-binary-sha256`、`--provenance`、`--binary`、`--ablation-json`、`--cycle-ring`、`--cycle-format`、`--cycle-meta`、`--expected-lane`、`--window-ns`、`--hwts-freq-mhz`、`--device`、`--overlap`、`--pmu-join-key`、`--max-rows`、`--collect`、`--set`、`--section`、`--output-dir`、`--lease-file`、`--lease-json`、`--devices`、`--allowed-phy-ids`、`--fence-token`、`--timeout-s`、`--output`、`--summary-only`、`--full-report`、`--target` |
| `mindie exp factor-contrast factors` | `--ledger`、`--db`、`--progress`、`--data-home`、`--verify-corpus` |
| `mindie exp factor-contrast record` | `--ledger`、`--db`、`--progress`、`--data-home`、`--campaign`、`--input-file`、`--spec-file`、`--node`、`--idempotency-key`、`--expected-journal-rev`、`--contrast-id` |
| `mindie exp factor-contrast list` | `--ledger`、`--db`、`--progress`、`--data-home`、`--campaign`、`--factor`、`--node` |
| `mindie exp factor-contrast show` | `--ledger`、`--db`、`--progress`、`--data-home`、`--campaign`、`--contrast-id` |
| `mindie exp factor-contrast serving-accept` | `--ledger`、`--db`、`--progress`、`--data-home`、`--campaign`、`--input-file`、`--spec-file`、`--node`、`--idempotency-key`、`--expected-journal-rev`、`--acceptance-id` |
| `mindie exp record` | `--ledger`、`--db`、`--progress`、`--data-home`、`--input-file`、`--campaign`、`--exp-id`、`--evidence-file`、`--pr-ab-file`、`--compare-file`、`--loaded-so`、`--native-lib`、`--repo`、`--require-loaded-so`、`--worker-load-receipt`、`--build-purpose`、`--experiment-class` |
| `mindie exp promote` | `--ledger`、`--db`、`--progress`、`--data-home`、`--campaign`、`--exp`、`--exp-id`、`--require-serving-acceptance`、`--promotion-scope`、`--baseline`、`--baseline-exp-id`、`--launch-cmd-sha256`、`--workload-digest`、`--overlay-sha256`、`--evidence-rev` |

`scaffold_plan.json` 列出逐层收缩运算、读写字节、标定信息、假设和三种候选调度。可并行分派 `tracks/*_brief.md`。交付目录的清单模式固定配置、负载、层号和候选标识。预测假设单 Die 无切分、冷权重和均衡路由。实测前按真实路由和缓存归属核对各项。共享资产只提供引用。

按 `pipeline.next_step` 分派工作。若在标定的 p50 速率下即使理想流水也达不到 25% 重叠，先复核融合边界（`review_fusion_boundary`）。若最快候选仍未达标，先检查分块和尾波（`review_tile_schedule`）。其余方案进入分块实测（`benchmark_tiles`）。复制 `tracks/*_physics.template.json`，用实测数据补齐空项并复核调度选择。若 Fixpipe 或 Vector 改变了下界，须重算 L*、主导管线和各候选预测。

Direct-ELF `--bundle` 晋级验证要求独立的无插桩 AB/BA 计时。刷缓存后测量用 `flush`。单独使用 `profile` 只检查执行结构。默认读取证据目录下的 `physics.json`。请将下例中的所有测量值和标识替换为实际数据。每个候选运行的每组（角色、阶段、区域、桶）各提供一条记录。

用 `KERNEL_CODEC.dumps` 写入 `--timings`。单个目标可用 `TimingRun`。多个目标使用 `MultiRegionTimingRun`，其中 `overall` 是整步对照，`regions` 为每个目标各一条 `RegionTiming`。各条 `candidate_us` 按 AB/BA 窗口顺序填写，每个值须为正且不超过对应窗口时长。每张记分卡的 `measured_us` 必须等于该目标的无插桩中位数。

```json
{
  "schema": "mindie-kernel-physics/1",
  "run": "candidate",
  "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "regions": [{
    "role": "main", "phase": "decode", "region": "moe", "bucket": 96,
    "scorecard": {
      "regime": "hbm_bound", "l_star_us": 60, "measured_us": 100,
      "cube_floor_us": 30, "hbm_floor_us": 60, "fixpipe_floor_us": 10, "vector_floor_us": 20,
      "total_flops": 12000000000, "compulsory_hbm_bytes": 240000000, "ridge_point_flops_per_byte": 100
    },
    "stage_timings_us": [{"name": "gather", "stage_us": 85}, {"name": "cube", "stage_us": 65}],
    "global_barrier_count": 0, "total_measured_us": 100,
    "microkernel": {"benchmark_id": "gather-96", "kind": "gather", "floor_us": 48, "measured_us": 75},
    "schedules": [
      {"schedule_id": "tile", "strategy_kind": "tile_producer_consumer", "predicted_l_star_us": 60,
       "predicted_projected_us": 95, "predicted_overlap_ratio": 0.34, "status": "selected",
       "reason": "Local tile flags keep the next gather in flight"},
      {"schedule_id": "queue", "strategy_kind": "persistent_work_stealing", "predicted_l_star_us": 60,
       "predicted_projected_us": 110, "predicted_overlap_ratio": 0.27, "status": "benchmarked_loser",
       "reason": "Queue contention exceeded the fill time saved"}
    ]
  }]
}
```

可以使用已实测的 Sim `mindie-sim.formula-score/1` 记分卡或上例的原始物理量。L* < 15 µs 时填写 `launch_bound` 和 `projected_us`，实测时间不得超过预测的 1.5 倍。其余情况默认 `deepseek_strict` 要求计算受限 MFU ≥ 85%、HBM 受限 MBU ≥ 55%，或 Fixpipe/Vector 主导管线利用率 ≥ 70%。`--tier standard` 将前两项改为 80% 和 50%。实验账本采用默认严格门槛。

各阶段计时来自同一个插桩窗口。可将 `stage_timings_us` 换成完整的 `cycle_ring` JSON 对象，同阶段跨核时间取并集。覆盖率须 ≥ 99%，默认要求 `1 − total_measured_us / sum(stage_us) >= 0.35`（可用 `--min-overlap` 调整）。生产者与消费者之间使用零全局屏障。全局屏障超过一次且非主导阶段暴露占比超过 25% 时也会拒绝。融合前先实测独立 Cube MFU ≥ 80% 或 gather MBU ≥ 60%。至少建模两种不同调度，选定一个非串行方案并逐一记录理由。即使相对基线提速，也要检查 `physics_failures`。

### 实机优化前的检查

- `mindie check checkpoint` 从分片头部核对权重。与同层索引投影形状和配置匹配的 QSA 层把门控和 Q 一起存放。对于专家权重，只有量化描述中精确匹配完整张量名的 `FLOAT` 声明才表示该项有意保留浮点。容量仍按实际字节计算，另给 KV 缓存和工作区留出空间。
- `mindie check env` 和 `mindie check comm` 在容器内按可见设备的逻辑编号检查运行时掩码。仅挂载物理 2 号卡时，容器内该卡为逻辑 0，租约仍按物理编号申请。单机服务可将 `VLLM_HOST_IP` 设为回环地址，多机检查仍要求可路由地址。
- 用 `mindie check env --pid` 检查在运行的进程时，已映射的厂商 `op_api/lib/libcust_opapi.so` 可以解释该目录为何未出现在 `LD_LIBRARY_PATH` 中。只认可对应目录的有效可执行映射。用此证据只能判断当前进程，修改环境后要重启验证。

### 多宿主优化任务交接

`mindie-swarm` 仅在用户显式调用（如 `/mindie-swarm` 或 `$mindie-swarm`）时加载。单个假设由当前会话直接验证。已有诊断时，查轨迹、读代码、准备补丁都无需初始化实验或登记任务。多个假设能独立验证且允许委派时，用宿主原生子代理并行。需要联动的算子、调度和配置交给同一成员。主会话负责优先级、卡时预算、租约和验收。

**先复用可用基线。** 已有满足约束的目标模型启动记录时，直接分析它的轨迹。缺少基线时，优先找同模型实测，再查对应版本 vLLM-Ascend 的 `docs/source/tutorials/models/`、`recipes/models/` 或 `recipes/overlays/`。覆盖文件需与同一模型的基础配方和硬件变体一起解读。跨模型时，按硬件、软件栈、拓扑、部署模式、负载和实际执行路径选一个参考。保留目标权重、精度和模型专用参数，核对显存、实际启用的路径和代表请求。参考模型的实测成绩只适用于原场景。

例如从四卡 MoE 配方迁移到单卡时，可核对图模式与缓存策略，去掉依赖多卡的专家并行和通信选项。记录来源、差异与实际生效的配置。没有新的瓶颈依据时，保持基线不动。若推测解码开销显著，先看每步有效输出和步耗时，再决定是否比较 MTP 深度。更换量化权重要单独验质量。已有覆盖目标场景的校准仿真时，可用 `exp screen-import` 导入预筛结果，保留未覆盖项，实测后再确认收益。

申请设备前，想清楚测量结果会改变什么决定，以及哪些条件必须保留。可以复用现有轨迹、只取部分层的权重、回放子图，或对支持的模型用 `mindie dbg slim-moe` 裁剪专家。排查专家负载倾斜时，优先缩短回放，保留路由分布和通信组。若原版在小实验中已不再出现目标现象，先调整实验。直接调用新实现可能绕过分派逻辑，需核实目标负载确实命中新路径。局部收益只在测量范围内成立。问题依赖真实服务交互时，可直接安排预算内的服务对照。

MoE 强制均衡只用于计时参考。比较分组矩阵乘时，固定部署布局和每个专家的行数，回放典型负载和尾部负载。比较通信时，额外保留各来源到各目的地的分配。改动若在路由前，检查下游逻辑专家 Top-K 和权重。验收服务时关闭强制路由，使用目标部署的 EPLB 策略。

给成员一条简短消息即可。例如“用基线 R0 的轨迹核对 16 行和 64 行是否走到新实现。返回依据和建议。若还要占卡，说明待确认的问题和预计卡秒。”主会话核对结果、保留产物后按需补位。有直接依赖时再续接原成员。不同方案按同一边界比较。写入要隔离，共用目录时并行读、串行改。

**按需使用任务账本。** 跨会话交接、多人争抢同一任务或需要持久化依赖时再用 `exp task`。已登记的任务沿用原认领记录。真机测量仍需预算和租约，测量本身无需另建任务。

只看线索时，用 `plan` 预览观测耗时排序，无需 `exp init` 或 `--campaign`。自动生成的任务要求固定启动配置，适用于提交补丁或停测依据。要交接联合改动、共享实验或自定优先级的任务，可用 `exp task add`。

**把计算放在任务服务器上。** 每位执行者在控制端用 `export MINDIE_TASK_TARGET="$data_host"` 绑定自己的服务器别名或 `别名/容器名`。支持远程放置的命令省略目标或使用 `auto` 时继承该目标，显式指定其他远端可覆盖。绑定后拒绝显式 `local`。在相应服务器的 checkout 内执行没有放置参数的计算。重试前核对实际主机。未绑定时仍遵循各命令默认值，`auto` 可能选中本机。

在启动宿主前设置变量。Codex 安装配置只保留变量名，每次启动时从宿主读取值。已经运行的 MCP 服务读不到新 shell 的导出值。切换服务器时，显式传入目标或在绑定后的 shell 运行 CLI。不同任务之间不要共用同一个固定值。

CLI 和 MCP 的远程命令与文件工具也遵守任务绑定。省略 `target` 或传 `default` 时，任务目标优先于 `machines.json` 中的 `default_alias`。在启动 MCP 服务前设置该环境变量。切换任务后，重启服务或显式给出新目标。已有作业按保存的端点恢复。

**在数据所在主机上分析。** 轨迹和输出都用该主机的绝对路径。远端 T2 任务在主机 CPU 上运行，按需同步运行环境。原始轨迹和完整 C7 报告留在原地，控制端只接收有大小限制的结果并维护任务账本。

先用已有热点和代表性输入做小样。只有边界会改变排序、复现条件或验收结论时，才继续细分。下面两种入口可以独立使用。

**全程采集后查 DB。** 对已有的 DB 或采集目录运行第一条命令即可。`--phases` 按 rank 只读查询 SQLite，不生成 CSV、时间线文件或完整分析报告。`workload` 区分 prefill、decode、疑似 PD 混跑和未知，`load` 描述爬坡、持平、回落或过渡。优先读取单次调度的 context 和 generation 计数，缺失时用同一次主干前向内的计算和投影形状推断。`basis` 和 `evidence` 说明判定依据。设备推断有歧义，补齐的行数不能直接当作请求数。`steady_decode_candidate` 只提示值得检查的区段。调度标记使用主机时钟，不能直接用作设备边界。多 rank 使用各自时钟。全程采集时，生成之后出现纯 prefill 会重新判断负载趋势。长轨迹可加 `--output "$phases"` 在数据主机保留完整区段。回执的 `phase_preview` 按工作类型和负载各取一个连续批次最多的区段，`steady_decode_intervals` 统计全部候选区段。

**只有原始文件时再导出。** 若服务支持推迟解析，可让 torch_npu 只落原始文件，释放设备后在能访问这些文件的 CPU 主机或容器上运行一次 `mindie profiler export-raw --target "$cpu_host" --root "$raw" --db-only --cpu-only`。用该主机上的绝对路径，目标可以是 `主机别名/容器名`。需要匹配的 torch_npu 和带 devlib 的 CANN 工具包。厂商工具在原处写 DB，跳过已有 DB 的目录。部分 vLLM-Ascend 版本默认同步导出文本，需在服务适配层设置 DB 格式并关闭同步解析。客户端的迭代参数不会改变服务端导出行为。

**在持续出流时短采。** 预热启用了 profiling 的独占服务。下面的 `stream_concurrently_and_join` 代表现有压测客户端，每个有效输出块调用 `on_chunk(response_id)`，所有请求结束后返回。使用与轨迹同机的新目录 `timings`。所有请求开始后，每路再收到一次输出才会触发后台启动。示例请求延迟 2 次迭代，最多采 12 次，实际覆盖以 DB 为准。

```python
from mindie_agent.profiler import capture_decode_requests

with capture_decode_requests(
    timings, endpoint=url, profile_dir=trace, expected_requests=len(requests),
    delay_iterations=2, max_iterations=12,
) as on_chunk:
    stream_concurrently_and_join(requests, on_chunk)
```

客户端知道每块新增的准确 token 数时，整波都用 `on_chunk(response_id, token_count=len(new_token_ids))`。不要传累积数、字符数或把一块算成一个 token。缺少计数时只传 ID。工具写匿名序号、时钟和可选的块计数，不保存输出内容。

`inventory --phases` 的 `request_overlap.client_overlap` 和 `analyze` 的 `decode.client_overlap` 对应相同的客户端时钟。它们统计最晚首块之后、最早末块及之前实际交付的 `delivered_tokens`，给出 `overlap_ns` 与 `tokens_per_s`。任何一路没有逐块记录，交付量与吞吐留空。采集期间的速率仅供诊断。`wave_output_tokens` 覆盖整波，`span_ms` 只覆盖设备上完整的周期，不能相除。

已有稳定流量时，可直接在能够访问服务的主机运行 `mindie profiler capture http start --endpoint "$url" --delay-iterations 2 --max-iterations 12 --receipt "$control"`，负载结束后用 `mindie profiler capture http stop --endpoint "$url" --receipt "$control"` 收尾。工作流可设 `capture.online_http.delay_iterations` 和 `capture.online_http.max_iterations`。参数需要服务支持，HTTP 确认只表示收到请求。部分服务会同步导出并暂停出流。采集期间的请求时延不能用于服务验收。状态未知时先核对回执。

**统计客户端吞吐。** 对未开启采集的同机请求日志，使用 `mindie profiler inventory --target "$data_host" --root "$requests" --request-kind "$kind" --json`。每行一个 JSON 对象，按 `kind` 精确筛选，按非负整数 `group` 分波。每波需要唯一的 `response_id`、`prompt_tokens`、`first_ns`、`last_ns` 和按时间排列的 `chunks`（每项为到达纳秒、有效 token 数）。只统计最晚首包之后至最早末包为止的输出，左开右闭。各波并发和输入输出长度分布相同时才返回中位数。核对 `wave_count`，如回执装不下全部波次，用 `--output` 保留完整汇总。设备区间只用于定位，不能推导客户端吞吐或 SLO 达标率。首次采集后可查看 `compare_hint.missing_fields`，提前补齐对照需要的字段。空列表仅表示字段齐全，取值和跨次匹配由 `compare` 校验。

`service_metrics` 与 `compare` 共用口径，给出共同区间吞吐、整波吞吐、P95 TTFT 和 P95 TPOT。TPOT 按每条请求的首末有效块间隔除以输出 token 数减一计算。时间戳缺失时相应指标留空，可选时钟矛盾时保留逐块数据，省略 `service_metrics` 并给出 `service_metrics_error`。

每波在同一共同区间内报告交付块数 `delivered_chunks`、每秒交付块数 `chunks_per_s` 和平均每块 token 数 `tokens_per_chunk`。后两项相乘得到本波 `tokens_per_s`。调整投机深度或流式分块时分别比较这两项。客户端可能合并输出，推理轮数和草稿接受率仍需查引擎记录。

**对照两次服务运行。** 先用相同部署和负载的两份无采集日志检查 A/A 波动，再用相同命令比较原版和改版。两份日志各自使用客户端时钟，按稳定的请求 `key` 对齐，允许响应顺序和 `response_id` 改变。

```bash
mindie profiler compare --target "$data_host" "$before" "$after" \
  --request-kind mixed --guard-kind qa --guard-reference "$labels" --output "$comparison"
```

- 除单日志字段外，所选记录需要各自负载内唯一的 `key`、小写十六进制 `prompt_sha256`、非空整数数组 `token_ids` 以及合法的 `finish_reason`（`stop` 或 `length`）。若有 `echoed_prompt_sha256`，必须与输入一致。请求、分组、输入哈希或输入输出长度不一致时，返回 `not_comparable`、退出码 3 和空的 `observed_ratio`。格式错误或请求失败时退出码为 2。
- 负载一致时，`observed_ratio` 为后一次与前一次的吞吐中位数之比。输出 token、文本或终止原因不同会保留该比值，标记 `accuracy=review_required`，并返回差异数和首个差异的零基位置。回执和报告均不含请求键、文本或 token ID。单次对照无法证明整网提速。
- 回执和报告中的 `baseline_metrics`、`candidate_metrics` 同时给出共同输出窗口吞吐中位数 `common_tok_s` 和整波吞吐 `e2e_tok_s`。后者用所有输出 token 数除以各波时长之和，每波从最早的 `start_ns` 到最晚的 `end_ns`。仅在每条计时请求都记录对应时间戳时计算。
- `p95_ttft_ms` 取各请求从 `start_ns` 到 `first_ns` 的时长，`p95_tpot_ms` 取从 `first_ns` 到 `last_ns` 的时长除以输出 token 数减一。两项均将所有计时请求的毫秒值升序排列，取第 `ceil(0.95 × N)` 项。多 token 分块时 TPOT 是流式估计。缺少起止时间只将受影响的指标置为 `null`，时间顺序错误则拒绝对照。工具不预设 SLO。
- 校验为可选项。`--guard-kind qa` 单独对照非计时请求，不要求有共同输出区间。如果校验单独落盘，再加 `--guard-logs "$qa_before" "$qa_after"`。此时只读这两个 JSONL 中的 `qa`，不合入计时日志的同类记录。`guard.baseline_log_sha256` 和 `guard.candidate_log_sha256` 标识这两份输入。远端使用绝对路径。
- `--guard-reference` 需要同时指定 `--guard-kind`。独立金标 JSONL 每行包含 `key`、`prompt_sha256` 和字符串 `answer`，须完整覆盖两份日志中的校验请求。按 `text.strip() == answer` 统计 `guard.baseline_correct`、`guard.candidate_correct` 和两边都答错的 `guard.both_wrong`。其中 `guard.same_wrong` 统计两边给出相同错误答案的次数。没有金标时只报告输出是否一致。校验结果只代表所选样本。
- 即使两次得分相同，也要核对原来正确而本次答错的 `guard.lost` 和本次答对的原错题数 `guard.gained`。对应的 `lost_label_lines` 和 `gained_label_lines` 各返回前 16 个金标文件行号，从 1 开始，计入空行。回执不包含问题、答案或请求键。

**按需拆解和派工。** 先运行第一条命令。`inventory --phases` 默认每库限时 20 秒，普通清点为 5 秒，可用 `--timeout-s` 调整。若自行编写流式客户端，用 `record_decode_requests` 记录输出到达时间。遇到无效请求记录时，可去掉 `--decode-requests` 单独查看设备证据。

单 rank 的设备推断路径会在输入嵌入行数变化时分段，即使输出投影行数相同。`variant_window` 优先选择连续批次最多的稳态 Decode 候选。缺少请求时序和工作负载标记时，若主干入口和输出行数相等且持续稳定，也会预览该区间，并保留 `workload=unknown` 和 `steady_decode_candidate=false`。可用它选小样，不能据此认定纯 Decode。

`top_variants` 将区间内完整的设备调用按核名、输入形状、精度和布局合并，按累计耗时返回前 8 组，包含调用次数。拿到代表性输入后即可分发互不依赖的小实验。多个调用方可能共用同一组输入，累计耗时可能重叠。使用调度标记或多个 rank 时不生成这组设备数据。

检查通信重叠时，按算子类型识别 `AivKernel` 的 HCOM 任务，避免同一任务同时充当计算和通信。`exposed_comm_ms` 统计未被其他计算覆盖的独立通信区间。`DispatchFFNCombine` 及其 W4A8、BF16 变体还包含专家计算，无法据其总耗时拆出内部通信。

同一区间的 `repeated_sequences` 最多给出 4 个在不同周期内重复的短计算调用序列，按同流核名顺序匹配。可用首次出现的起止时间和流号回查源码。`total_ms` 是各次计算时长之和，期间可能穿插拷贝和同步。判断能否省去这些调用，还要检查数据依赖和关键路径。缺少可靠流号时列表为空。

`inventory` 和 `compare` 的 `--request-kind` 可接收客户端 JSONL 路径或直接包含 `requests.jsonl` 的运行目录。`--decode-requests` 可传计时目录或其中的 `profile-requests.json`、`clock-pairs.json` 任一文件。两份计时文件必须在同一目录。所有路径在数据主机上解析，工具不会搜索其他轮次。

需要确认周期、细分调用方或生成可恢复的任务时，再使用后两条命令。`$source_digest` 是基线源码的 `sha256:<64 位小写十六进制>` 指纹。`$receipt` 是控制端小回执，`$report` 是数据主机上的完整 C7。

```bash
export MINDIE_TASK_TARGET="$data_host"
mindie profiler inventory --root "$trace" --phases --json
mindie profiler analyze --root "$trace" --decode-requests "$timings" --source db --skip-db-pmu --hash --group-by kernel --top 80 --output "$report" > "$receipt"
mindie exp task plan --from-analysis "$receipt" --baseline "$source_digest" --config-key "$key" --top 4 --json
```

`profiler analyze` 和 `profiler advisor` 都可用 `--skip-db-pmu` 跳过 DB 的 `TASK_PMU_INFO` 读取，保留时间、调用次数和形状。若 PMU 行数超限，只看耗时和形状时可用它重跑同一窗口。检查结果中的 `db_pmu_skipped`。需要计数器的假设，应去掉该选项并选择有代表性的短区间。`--max-rows` 无法提高独立的 PMU 上限。

对单 rank 可在第一条命令加 `--decode-requests "$timings"`。该目录含 `profile-requests.json` 和 `clock-pairs.json` 两个数组。每路记录唯一 `response_id` 和首末有效块的 `first_ns`、`last_ns`（单调时钟）。至少在请求前后各记录一组 `lo_mono_ns`、`realtime_ns`、`hi_mono_ns`。只需时间和匿名编号。`analyze` 自动检查共同出流区间内完整主干与草稿、分段开销和热点总和。`--from-analysis` 核验主机与报告散列，也可用 `--profile "$report"`。单次主干前向不等于调度步。无请求记录时可改用 `--auto-step` 探查原生标记或完整前向，已知区间可用 `--unit ns --window "$begin_ns:$end_ns"`。仅对已隔离的回放用 `--full-range`。`--phase` 只描述场景。

对单个 DB 窗口，用 `profiler correlate --target "$data_host" --root "$trace" --unit ns --window "$begin_ns:$end_ns" --kernel-name "$kernel" --output "$calls"` 检查设备任务与主机调用的匹配情况。核对 `selected_task_count`、`matched_task_count` 和歧义 ID 数。用 `profiler sql --target "$data_host" --db "$db" --query "$query" --output "$rows"` 验证具体模式。远端两项都需要新输出路径，调用栈和查询明细留在数据主机。`row_count` 表示结果行数，`SELECT COUNT(*)` 通常只返回一行。

每次另存报告并重新预览。`hotspot_count` 是 `--top` 限制下报告保留的行数，回执的 `top_kernels` 只预览其中一部分。按需用 `--group-by variant` 深入同一窗口的输入形状。需要全程形状目录时用 `profiler kernels --target "$data_host" --root "$trace" --output-dir "$catalog"`。用 `profiler advisor` 在同一窗口查规则建议。用 `profiler compare --target "$data_host" "$before" "$after" --diff-mode strict --output "$comparison"` 检查两份报告能否比较。远端建议和比较都需指定输出路径。若结果为 `not_comparable`，先处理 `first_reason` 指出的缺口。

`kernels --root` 用于查全程形状。复用采集耗时时，改用 `--manifest "$manifest"`。清单的 `roots` 填数据主机上的绝对路径，`contexts` 的每项用 `prefix` 匹配路径，`context` 填入实测的 `hardware_key`、`environment_key`、`capture_group` 和 `split`。保留留出集的 `heldout` 标记。检查 `cost_variants` 和 `gap_reasons`。这些样本只覆盖采集到的设备执行时间。

可选的 `--config-key` 使用与基线 `exp propose` 一致的非敏感配置标识。它写入派工说明并参与任务和计划标识计算，同一实现仍共享写入范围。主会话另附对应的启动记录供成员核对。只有轨迹时可省略该参数。要让多个会话接力处理这批任务，使用相同参数并指定已有实验显式入队。用返回的 `payload.plan_id` 设置 `$plan`。

```bash
mindie exp task plan --campaign decode --target "$data_host" --from-analysis "$receipt" --baseline "$source_digest" --config-key "$key" --top 4 --pick 3 --pick 1 --enqueue --json
mindie exp task next --campaign decode --plan "$plan" --owner worker-1 --max-active 2 --ttl 900 --json
mindie exp task list --campaign decode --plan "$plan" --json
```

- `--pick` 按预览中从 1 开始的位置选择任务。示例只派第 3 和第 1 项，依次领取。使用本次入队返回的 `plan_id`。省略 `--pick` 时保留全部。若几项对应同一原因，合并为一个自定义任务。主会话补充要检验的假设、最小样例和停止条件。
- 对 `--decode-requests --group-by kernel` 的报告，回执中每个热点的 `leading_variant` 给出设备时间最长的输入形状、类型、布局、调用次数和原始 `variant_inputs` 下标，便于立即验证。任务单带回报告位置和设备耗时最高的至多两个变体。每段调用次数除以该段主干区间数才可比较频次。切到不完整调用时省略单次均值。原报告的 `variant_inputs` 保留全部变体的形状、类型、布局、分段次数和时长。成员可直接选小样。
- 用 `mindie profiler bench run-plan --plan "$plan_file" --campaign-dir "$store" --dry-run` 预检小样。A5 的 FP8 × MXFP4 `grouped_matmul` 在 `mindie-bench-plan/2` 的 `canonical_key` 中分别声明 `dtypes.input=fp8_e4m3`、`dtypes.weight=mxfp4`、`dtypes.output=bf16`、`layouts.input=ND` 和 `layouts.weight=FRACTAL_NZ`。K 需为 64 的倍数。`per_expert_token_counts` 按专家顺序包含零值，合计为 M。比较偏斜时固定非空专家集合和 M。强制均衡可能改变实际参与计算的专家数。计划预检后仍需验证实机布局和数值。
- `--enqueue` 在一个事务内登记整批。重复导入同一位置的报告、相同基线与依赖会保留已认领或交付的任务。可重复使用 `--depends-on` 指定必要交付。保留原报告和轨迹，核对摘要。摘要只能检查内容一致性。
- `plan` 按观测毫秒数降序排列。它合并同一语义块、同名 kernel 在该 rank 上入榜的各形状，仅取耗时最大的 rank。被确认为等待假热点的条目不算入核时。另取单个最大内部空档，邻近算子仅提供定位线索。排序不能推算端到端收益。若多条线索指向同一段等待，先合并问题，按目标影响和验证成本另行派工。联合改动只报告组合实测收益，单项归因需要单独对照。
- `next` 在同一事务内跳过依赖未满足和互斥冲突的任务并认领。只有 `payload.state=claimed` 才新派成员，取 `payload.task` 中的 `task_id` 与 `attempt`。同一 owner 的 `resume` 表示核对既有成员。`capacity` 表示满员，`blocked` 表示没有可领取的剩余项，`reconcile` 需要对账，`complete` 表示交付齐全。保持同一计划的 `--max-active` 一致，过期未对账也占名额。直接 `claim` 和其他计划的总并发由主会话控制。
- 每次提交和恢复校验后再调 `next` 补位。CLI 只管选择和所有权，成员由宿主原生工具启动。会话丢失时用 `list --compact` 的 `plan_ids` 找回计划，用 `list --plan` 按原序查看。

| 宿主 | 任务调度 |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents) | 在获准后明确委派子代理。CLI 并行试验保留父会话并检查每次派发是否返回子线程标识。每个独立点开新线程，只有紧密相关的后续工作才考虑续接原线程。 |
| [DSH](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/subagent/tool-subagent/README.zh.md) | 按当前配置使用原生委派工具。使用账本时，将子代理标识与任务、尝试编号关联。无界面运行时用有时限的等待和状态查询逐项收尾。父进程正常退出仍可能留有未交付的任务。 |
| [Antigravity Swarm](https://antigravity.google/docs/swarm/) | 可以从[命令行](https://antigravity.google/docs/cli/headless/)运行 `agy --output-format stream-json --print "/swarm …"`。核对命令展开和成员事件，用看板具名派单。先验证成员能读到脚本和依赖，多目录时使用绝对路径。保存父会话 ID。即使退出成功也要逐件核对交付，超时可用 `--conversation` 回到原看板。等待中的成员可以唤醒，移除可能删除其工作副本。 |

不支持逐项补位时分批执行，无法委派时串行。切换宿主或压缩上下文后，先核对现有成员、文件、作业与租约。已有账本时，在同一控制机指向同一 `MINDIE_EXP_LEDGER`，查 `exp task list` 和 `exp status`。以下示例在已有实验中保存一份补丁，`--attempt` 取自本次 `claim` 的 `payload.attempt`，示例值为 1。

```bash
mindie exp task add --campaign decode --task pack --scope layout --brief "核对基线 R0 的布局转换并提交补丁" --json
mindie exp task claim --campaign decode --task pack --owner worker-1 --ttl 900 --json
mindie exp task submit --campaign decode --task pack --owner worker-1 --attempt 1 --file candidate.patch --json
mindie exp task list --campaign decode --compact --json
mindie exp task list --campaign decode --task pack --json
mindie exp task recover --campaign decode --task pack --output recovered.patch --json
```

- `--compact` 按 `ready`、`blocked`、`claimed`、`reconcile`、`submitted` 列出任务 ID。先看短清单，再用 `--task` 取单个任务。`ready` 仅代表当时的依赖和互斥条件，派发前须成功领取。若 `truncated=true`，用 `spill.sha256` 校验 `spill.path` 后读取全文，或缩小查询范围。不可依据预览调度。
- `--scope` 是同一实验内精确匹配的互斥标签。`--depends-on pack` 只等待文件交付。有性能依赖时另查实测结论。交付后先恢复到工作副本外的新文件并核对摘要和内容，再移除成员。
- 有效期内可用 `renew` 续期。仅在确认旧尝试和关联作业均已停止后，使用相同的 `--owner` 和 `--attempt` 执行 `requeue --confirmed-stopped`。过期不会自动重派，旧尝试的迟到交付不能覆盖新尝试。
- 真机提交前用 `exp gate` 传入 `--exp-id`、实际设备数 `--slots` 和整轮时长上限 `--duration-seconds`。仅当决策为 `submit` 时申请设备。由工作负载的测量程序生成真实配对数据，`exp record` 可读取证据中的 `trials` 或单独的 `--pr-ab-file`。看板消息和补丁摘要都不能证明性能提升。

### `mindie sim` 与工作流执行契约（统一输入输出、诊断错误与主机算力防护）

- **统一零执行输入（`--from-script` / `from_launch()`）与正交覆盖**：`explain`、`predict`、`compare`、`reconcile`、`sweep` 共享同一套正交输入参数——既可通过 `--from-script <path|->` 经唯一零执行静态解析器 `from_launch()` 导入 `vllm serve` / `vllm-ascend`、`sglang`、`mindie-service`、`serve.sh`、JSON/YAML 或 Profiler `capture_meta`（绝不执行子进程，且显式分类所有未消费参数），也可使用 `--model` + `--hardware` 加并行/运行时/优化/投机/工作负载参数及可重复 `--override KEY=VALUE` 构造规范 `SimulationSpec`。
- **统一输出渲染与只读零落盘**：全部 9 个子命令均支持 `--format text|md|json`（一屏文本、Markdown 或 JSON）、`--out <path>`（原子写入文件）、`--json`（输出标准 `mindie.result/1` 信封）、`--stdout-only`（严格零磁盘写入、零溢出落盘，抑制 `--out` 并保持纯 `stdout` 输出）以及 `--schema`（毫秒级零副作用导出 `mindie-cli-schema/1`）。
- `mindie sim formula-score --formula-json kernel.json --hardware Ascend950DT_9582 --measured-us 330 --tier deepseek_strict --format json` 在执行主机上读取[内核数学表达式或显式工作量](architecture/mindie-sim.md#用数学表达式评估单个内核)。省略 `--measured-us` 可只做投影。门槛未通过时仍输出完整评分卡，并返回退出码 3。
- **结构化 `SimDiagnosticError`（退出码 `2`）**：遇到未知字段、历史旧拼写（如 `deployment_mode` -> `workload.role`、`tpot_ms` -> `workload.tpot_slo_ms`、`tensor_parallel_size` -> `parallel.tp`）、非法取值或准入违例时立即阻断并给出精确规范字段与近似匹配建议；`--json` 模式下自动映射为标准 `InputRepairHint` 供 AI Agent 单步修正。
- **主机算力预检准入、零污染心跳与无损中断**：大规模扫描（`mindie sim sweep` 与 `mindie sim ceiling`）执行前自动探测本机可用 CPU/内存/Swap 压力与 C11 加速状态；当无 C11 加速或受限主机预估耗时超过 `120 s`（或内存压力进入 `critical` 态）时快速拦截并返回退出码 `3`（`status: "local_compute_insufficient"`、`decision: "offload_recommended"`），支持 `--budget-s <秒>`、`--allow-slow-local` 与环境变量 `MINDIE_SIM_BUDGET_S`。进度帧（`mindie-sim-heartbeat/1`）仅输出至 `stderr`（可用 `MINDIE_DFX_HEARTBEAT=0` 关闭），确保 `--json` / `--stdout-only` 下标准输出 `0` 污染；收到 `SIGINT`/`SIGTERM`（退出码 `130`）时在 **`<= 2 s`** 内清理全部子进程（`0` 孤儿残留）。`mindie workflow calibrate-stack` 通过 `SQLite WAL` 持久化阶段进度，支持中断后按阶段无损恢复与对账。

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

# 4. 纯 CPU 因果预测、反事实对比、因果归因与网格扫描（零 NPU 租约）
mindie sim catalog --hardware
mindie sim predict --model qwen3-32b --hardware a3 --num-devices 8 --tp 4 --dp 2 --service --tpot-slo-ms 25 --format md
mindie sim explain --from-script ./serve.sh --hardware a3 --against-trace ./kernel_details.csv --out ./explain.md
mindie sim compare --model deepseek-v3.2 --hardware a3 --num-devices 16 --tp 2 --dp 8 --ep 16 --arm mc2:opt.fused_mc2=1 --format text
mindie sim sweep --model qwen3-32b --hardware a3 --num-devices 8 --tp-grid 2,4,8 --batch-grid 8,16 --budget-s 60 --stdout-only --json

# 5. 免安装 CANN 头文件检索算子 C-ABI 签名，或从实测 Trace 生成冷 L2 独立算子复现脚本
mindie profiler inspect-op-abi --version 9.3 --list
mindie profiler inspect-op-abi aclnnFusedInferAttentionScoreV2 --version 9.3 --json
mindie profiler fabric-probe --world-sizes 2 --aicpu --fit-p18 --dry-run

# 6. 在设备租约保护下安全运行 4 卡基准测试，或续跑中断的工程工作流
mindie lease run a3-dev --count 4 --per-die-hbm-mb 40000 -- pytest tests/npu_smoke.py
mindie workflow list --json
mindie workflow resume <campaign_id>
```

排查分离部署时，先看 `triage` 的第一条现场证据。显式的 EP 窗口不足断言会保留需求字节数、实配字节数和向上取整的 MiB 下限。核对每个 rank 的 `HCCL_BUFFSIZE_EP`、最大派发批量和剩余显存，再决定是否调整。生成内核帧后紧接的解包异常会提示核对签名和独立缓存。单条解包错误不能证明缓存冲突。

---

## 四级工程知识库检索与沉淀指南

MindIE-Agent 内置结构化昇腾工程知识语料库（`542` 个知识单元与 `117` 份实测证据文件，覆盖 `vllm-ascend`、`operators`、`infer-core`、`infer-distributed`、`infer-observability`、`infer-ops-compat`、`mindie-sd`、`xllm` 与 `agent-engineering` 9 大技术域）。关于完整概念定义，请参阅[术语表](./glossary.md)。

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

快速提炼会根据标题生成条目 ID。重复提交相同内容不会产生新版本。如果生成的 ID 已被另一份内容占用，命令保留原文并返回 `duplicate_detected`。用 `--update <ref>@<revision>` 明确修订原条目，或用 `--force-new` 保留两份。两种操作互斥，均可先用 `--dry-run` 查看计划。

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
| `2` | `USAGE_ERROR` | 命令行参数错误、未知子命令、输入校验未通过或 `SimDiagnosticError`（查看 `input_repair` 或运行 `--schema`） |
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
| `MINDIE_SIM_BUDGET_S` | 未设置（按命令默认预算） | 为 `mindie sim sweep` 等网格求解设置全局墙钟耗时预算（正有限秒数，等价于 `--budget-s`） |
| `MINDIE_DFX_HEARTBEAT` | `1`（开启） | 设为 `0` 时关闭 `stderr` 端 `mindie-sim-heartbeat/1` 进度心跳帧（等价于 `--quiet`） |
| `MINDIE_KB_FEEDS_ROOT` | 未设置 | 直接指向已解压的只读知识语料目录，免 `kb sync` 即可执行离线检索 |
| `MINDIE_COORD_HOST_STATE_DIR` | `/var/tmp/mindie-coord/v2` | 远端服务器上的无守护进程设备租约队列（`HostQueue`）状态目录 |
| `MINDIE_MCP_READ_WORKERS` / `MINDIE_MCP_MUT_WORKERS` | `6`（范围 `4..8`）/ `4`（范围 `2..4`） | 调整 MCP 网关只读工作池与变更工作池线程上限 |
| `MINDIE_MCP_EXPOSE_ADMIN` | `0` | 设为 `1` 时在 MCP `tools/list` 中额外暴露受限 `remote_admin` 工具 |

</details>
