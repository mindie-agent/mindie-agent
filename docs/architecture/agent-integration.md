# AI Agent 集成架构（AI-Agent-as-a-User）

[English](./agent-integration.en.md) · [系统架构](../architecture.md) · [因果性能模拟器架构](./mindie-sim.md) · [CLI 与 MCP 参考](../cli-and-mcp.md) · [安装与更新](../install-and-update.md) · [术语表](../glossary.md)

大多数开发者工具在设计时仅把“人类工程师在终端前阅读长文本”作为默认交互假设；当 AI 编程智能体调用这类工具时，往往会遭遇工具描述撑爆上下文窗口、多轮会话握手令牌断裂、几百兆日志淹没推理注意力，或因一次辅助脚本报错而整轮卡死。

MindIE-Agent 从底层架构开始将 **AI 编程智能体视为一等公民用户（AI-Agent-as-a-User）**。它不另起炉灶造一套封闭对话壳，而是通过**单一真源多宿主编排**、**静默按需挂载（零唤醒口令）**、**零前置绑定 MCP 调用**、**面向 Token 预算的渐进式输出**与**原生逃生通道**，原生融入 **Claude Code**、**OpenAI Codex CLI**、**Google Antigravity**、**Kimi CLI**、**OpenCode**、**DSH**、**WorkBuddy**、**OMP** 与 **ZCode** 九大主流编程客户端。

---

## 1. 设计理念：将 AI 编程智能体视为一等公民用户

当用户在熟悉的编程客户端里输入一句自然语言（例如：*“帮我连上远端昇腾服务器，看看 Qwen3 在 8 张 A3 卡上跑 TPOT<=25ms 选什么并行策略最划算，再跑个基准验证一下”*），底层工具链必须同时满足**低上下文税、零脆弱状态耦合与确定性自修复**：

| 传统工具对智能体的摩擦点 | MindIE-Agent 的 Agent 原生架构设计 |
| --- | --- |
| **常驻 Schema 与提示词臃肿**：动辄暴露数十个细粒度 MCP 工具与上万 Token 的说明文档，未开始干活就挤占大量推理上下文 | **高频 MCP + 低频重型 CLI 双平面分工**：常驻 MCP 仅保留 **11 个高频核心工具**（全方言 `tools/list <= 6.5 KiB`），运行时 `SKILL.md` 严格控制在 `<= 20` 行 / `<= 600` Token；剖析、仿真与工作流按需通过 `< 25 ms` 懒加载 CLI 与 `0` 常驻成本技能加载 |
| **工具命名与宿主心智割裂**：不同编程宿主训练熟悉的本地工具名各异（如 `Read/Bash`、`read_file/run_command`、`exec_command/write_stdin`），陌生命名易引发参数幻觉 | **五族宿主方言纯函数适配**：MCP 网关在 `initialize` 阶段自动识别宿主身份，将同一内核操作映射为各宿主最熟悉的原生工具命名与返回键名 |
| **脆弱的前置会话绑定门禁**：强制要求 `PreToolUse` 钩子注入随机 Nonce、私有 `_meta` 字段或本地会话文件，导致子代理（Subagent）与并发调用频频鉴权失败 | **零前置绑定 MCP 调用**：标准 `tools/call` 首包直通，零 `_meta`、零前置钩子、零会话随机数；7 大宿主实现 **0 生命周期钩子**（零每轮空转延迟） |
| **巨量原始输出撑爆上下文**：直接向 `stdout` 倾倒数万行 `plog` 或百兆 `msprof` 明细，导致 JSON 截断损坏或模型迷失关键根因 | **导航优先检索 + 定量溢出指针（Spill Pointer）**：知识检索默认仅返回轻量导航卡片与去重增量，超阈值载荷自动落盘并返回带 SHA-256 摘要与预览字段的合法 JSON 指针 |
| **工具报错即死胡同**：参数拼写偏差只返回模糊异常栈，或网络超时后盲目重试引发远端重复写入 | **单步自修复提示 + 三态回执与原生逃生**：参数错误即时返回结构化 `InputRepairHint` 示例；不确定远端写入强制先对账；辅助工具异常时引导无缝退回原生 Shell/SSH 继续推进任务 |

---

## 2. 九大宿主单一真源集成与五族工具方言适配

维护 9 款独立插件最容易陷入“配置漂移与升级重装地狱”。MindIE-Agent 通过声明式清单 `plugins/ssot.yaml`（配合 JS 宿主共享辅助包 `packages/mindie-host-js/` 与编译产物 `mindie_agent/install/_ssot_compiled.py`）建立**单一真源集成矩阵**，使所有宿主统一指向同一个无代际稳定入口 `$MINDIE_DATA_HOME/current/mindie_shim.py`：

```mermaid
flowchart LR
    SSOT["单一真源清单 (plugins/ssot.yaml + SKILL.md.tmpl)"] --> GEN["安装与插件渲染器 (mindie_agent/install/)"]
    GEN --> H1["Claude Code / WorkBuddy / ZCode (claude_wb 方言)"]
    GEN --> H2["Google Antigravity (agy 方言)"]
    GEN --> H3["OpenAI Codex CLI (codex 方言 + 3s Interrupt 钩子)"]
    GEN --> H4["Kimi CLI (kimi 方言)"]
    GEN --> H5["DSH / OpenCode / OMP (canonical 方言)"]

    H1 --> SHIM["无代际稳定入口垫片 (current/mindie_shim.py)"]
    H2 --> SHIM
    H3 --> SHIM
    H4 --> SHIM
    H5 --> SHIM
    SHIM --> MCP["并发零绑定 MCP 网关 (mindie_agent/mcp/)"]
```

### 2.1 九端宿主接入规格一览

| 宿主客户端 | 宿主标识（`--host`） | 方言族（`AdapterFamily`） | MCP 接入机制 | 生命周期钩子开销 |
| --- | --- | --- | --- | --- |
| **Claude Code** | `cc` | `claude_wb` | 静态 JSON 配置，映射 `remote_Read` / `remote_Bash` / `remote_Task` | **0 钩子**（`0 ms` 每轮附加延迟） |
| **OpenAI Codex CLI** | `codex` | `codex` | 静态 JSON 配置 + 环境变量白名单透传，映射 `remote_exec_command` / `remote_write_stdin` | **仅 1 个 `Interrupt` 钩子**（`3 s` 上限，精准取消在途远端调用） |
| **Google Antigravity** | `agy` | `agy` | 绝对路径静态 JSON 配置，映射 `remote_read_file` / `remote_run_command` / `remote_manage_task` | **0 钩子**（禁用斜杠唤醒，纯语义静默路由） |
| **DSH** | `dsh` | `canonical` | Cordis 动态模块加载，自动剥离跨宿主污染环境变量 | **0 钩子** |
| **Kimi CLI** | `kimi` | `kimi` | MCP JSON 注册与紧凑系统提示词注入（`<= 467 B`），映射 `remote_Read` / `remote_Bash` | **0 钩子** |
| **WorkBuddy** | `wb` | `claude_wb` | 多清单静态注册与多账号安全备份回滚 | **0 钩子** |
| **OpenCode** | `oc` | `canonical` | 编程式 ESM 插件接入，XDG 配置目录对齐 | **0 钩子** |
| **OMP** | `omp` | `canonical` | TypeScript 扩展入口链接与静态 JSON MCP 注册 | **0 钩子** |
| **ZCode** | `zcode` | `claude_wb` | 原子写入 `~/.zcode/cli/config.json`（`mcp.servers`）与 `~/.zcode/skills/`，自动识别 CLI 与 macOS `/Applications/ZCode.app` | **0 钩子** |

### 2.2 纯函数宿主方言适配层（`mindie_agent/mcp/adapters.py`）

不同编程智能体在预训练与微调阶段形成了各自偏好的工具签名与异步任务返回键（例如 Claude 系习惯 `task_id`，Antigravity 习惯 `TaskId`，Codex 习惯 `session_id` 与空输入轮询 `remote_write_stdin`，通用标准习惯 `job_id`）。

`mindie_agent/mcp/adapters.py` 实现了 **5 个零副作用纯函数适配器族**（无磁盘 I/O、无子进程、无可变全局状态）：
1. 连接建立（`initialize`）时，网关按 **命令行 `--host` -> `clientInfo.name` -> `canonical` 兜底** 的确定性顺序一次性冻结 `ResolvedHostSession`；
2. 请求进入时，适配器将宿主方言参数归一化为强类型不可变内核指令（`KernelOp` 联合类型，如 `KbQueryOp`、`RemoteEditOp`、`RemoteBashOp`，从类型层面根绝 `overwrite + append` 同时为真等非法组合）；
3. 执行完成后，再将统一的 `KernelResult` 投影回该宿主原生的字段命名与图片/文本多模态内容块。

---

## 3. 静默按需挂载与非昇腾工作区零打扰

优秀的开发者工具应当**在需要时无感就绪，在无关项目中彻底隐形**。MindIE-Agent 通过三级渐进式上下文架构实现**静默按需挂载（零唤醒口令）**与严格的**非昇腾工作区隔离**：

```mermaid
flowchart TD
    TURN["智能体新会话 / 新任务回合"] --> CHECK{"是否涉及昇腾 NPU / 远端集群 / 推理调优?"}
    CHECK -- "否 (普通前端 / 后端 / 通用编码工作区)" --> IDLE["零打扰静默态: 0 前置钩子耗时 · 0 数据库/日志环创建 · 0 会话抓取"]
    CHECK -- "是 (命中昇腾研发语义)" --> T1["第一级 (常驻极简路由 <=600 tok): 运行时 SKILL.md + 11 个核心 MCP 工具"]
    T1 --> NEED{"是否需要深度性能寻优或多阶段工作流?"}
    NEED -- "日常远端开发与知识速查" --> EXEC1["直接调用 kb_query / remote_* 或 mindie-agent <cmd> --schema"]
    NEED -- "显式调用 /mindie-swarm 进行闭环寻优" --> T2["第二级 (0 常驻成本手动触发): mindie-swarm 编排技能 + 按需指南 (guide show)"]
    T2 --> EXEC2["执行受控 CLI 闭环 (exp / workflow / sim / profiler --json)"]
```

1. **第一级：极简常驻导航（零唤醒口令）**
   - 用户无需记忆或输入 `/mindie-agent` 等激活口令；主会话、子代理（Subagent）与并行工作流遇到昇腾任务时自动按语义匹配。
   - 常驻提示词模板 `plugins/templates/SKILL.md.tmpl` 由持续集成门禁强制锁定在 **`<= 20` 行、`<= 600` Token** 以内，且严禁混入一次性安装说明、企业代理配置或 `SHA256SUMS` 校验步骤（所有安装与网络引导文档严格隔离在 `docs/install/` 下）。
2. **第二级：零常驻成本专项技能与 CLI 自发现**
   - 复杂实验闭环与并行优化编排（`skills/mindie-swarm/SKILL.md`）平时常驻开销为 **0 Token** 且**仅在用户显式调用 `/mindie-swarm` 或 `$mindie-swarm` 时触发**；分阶段工程指南（`bootstrap` / `model` / `profile` / `stack` / `replay` / `verify`）按需通过 `mindie-agent guide show <topic>` 查阅，可恢复硬件栈标定流由 `mindie-agent workflow calibrate-stack` 承担，避免重型工作流壳子或额外技能项污染常驻上下文。
   - 当智能体不确定某个低频 CLI 子命令的标志位时，无需盲猜参数，直接运行 `mindie-agent <subcmd> --schema` 即可在零磁盘/网络 I/O 下获取机器可读的 `mindie-cli-schema/1` 参数规格。
3. **非昇腾工作区 100% 零侵入**
   - **零进程空转**：未发起 MCP 调用时，`MCPStdioServer` 不创建任何工作线程（空闲内存 `<= 40 MiB`），也不写入任何本地文件；
   - **零目录污染**：不在用户的业务代码仓库内生成隐藏缓存目录或未声明状态文件；
   - **严格授权边界**：默认隐私档位为 `local-only`；任何跨项目经验发布均受 `$MINDIE_CONFIG_HOME/privacy.json` 中显式登记的 `authorized_project_roots` 约束，未授权工作区永不触发外发。

---

## 4. 零前置绑定并发 MCP 网关架构

`mindie_agent/mcp/server.py` 与 `router.py` 构成了全平台统一的 stdio JSON-RPC 2.0 协议网关，兼顾首包零摩擦接入与高并发长作业隔离：

```mermaid
sequenceDiagram
    participant Host as "编程宿主 (LSP Content-Length 或 NDJSON)"
    participant Server as "MCPStdioServer (双帧自动识别 + 单写锁)"
    participant Router as "MCPRouter (<0.1ms 参数净室校验)"
    participant ReadPool as "read_pool (只读快车道, 4..8 线程懒初始化)"
    participant MutPool as "mut_pool (变更与执行车道, 2..4 线程懒初始化)"

    Host->>Server: initialize (协商协议版本 2024-11-05..2025-11-25)
    Server-->>Host: <2ms 内联返回 capabilities & 冻结宿主方言会话
    Host->>Server: tools/call (标准 JSON 参数, 零 _meta / 零前置 Nonce)
    Server->>Router: 校验 Schema + 拦截禁用宿主越权字段
    alt 只读调用 (kb_query / kb_explain / remote_read / glob / grep / ls / 只读 job)
        Router->>ReadPool: 绑定单调 Deadline 与 CancellationToken 并发执行
        ReadPool-->>Server: 返回结构化结果 (绝不被慢编译阻塞)
    else 变更或命令执行 (remote_write / edit / apply_patch / bash / job stop)
        Router->>MutPool: 受控执行 (最大 600s 业务预算 + 30s..60s 清理宽限)
        MutPool-->>Server: 返回执行结果与回执状态
    end
    Server-->>Host: 经唯一写锁按会话帧格式序列化输出
```

- **零前置绑定直通**：标准 MCP 客户端连上即可调用全部 11 个默认工具（以及显式开启 `--surface workflow` 时的紧凑异步与仿真句柄工具 `mindie_workflow`，Schema 仅 `445 B`），彻底废除跨进程会话锁与私有握手头。通过 `mindie_workflow` 调用仿真（`workflow: "sim"`）时同样无需 `_meta` 或前置钩子，看门狗预算 `budget_s <= 610 s`（硬上限 `630 s`，预留 `>= 10 s` 清理宽限），单次 JSON-RPC 回复严格封顶 `8,192 B`，超限结果自动落盘并可通过 `read_artifact` 按 `4,096 B` Base64 分片经整文件 SHA-256 校验安全读取；按需传入标准 `_meta.progressToken` 时流式推送携带 `mindie-sim-heartbeat/1` 的 `notifications/progress`。物理 NPU 与端口互斥完全交由远端 `HostQueue` 的 `lease_id` + `fence_token` 承担。
- **双帧协议自动适配**：自动识别标准 LSP `Content-Length` 头与按行分隔的 NDJSON（`jsonl`）传输，支持 `utf-8-sig` 解码与 `32 MiB` 单帧安全上限；畸形或超限帧干净返回 JSON-RPC `-32700`，绝不导致网关进程崩溃退出。
- **毫秒级越权参数净室拦截**：`MCPRouter` 在进入业务层前以 `< 0.1 ms` 拦截未声明的 `_mindie_*` 保留键以及宿主沙箱绕过/明文密码字段（如 `dangerouslyDisableSandbox`、`sandbox_permissions`、`password`、`ssh_password`），并立即返回带修复指引的结构化错误。
- **读写车道隔离、守护线程池与级联取消**：懒初始化的 `read_pool`（默认 6 线程，含 `sim read_artifact` 只读分片）与 `mut_pool`（默认 4 线程）采用有界守护线程池与 `5 s` 更新检查预算，确保远端耗时编译期间知识检索与文件浏览毫秒级响应，且宿主关闭 `stdin`（EOF）时网关立即干净退出零挂死；收到 `notifications/cancelled` 或内联 `mindie_interrupt`（`< 5 ms`）时，精确触发对应在途请求的 `CancellationToken` 级联清理，绝不误杀已托管的远端持久后台作业。

---

## 5. 上下文窗口 Token 预算与溢出指针机制

为保护智能体宝贵的推理注意力，MindIE-Agent 在每一条高频返回路径上均内置了确定性的**上下文窗口防护墙**：

| 子系统与场景 | 上下文压缩与预算控制机制 |
| --- | --- |
| **分级知识库两阶段精读（`kb_query` -> `kb_explain`）** | `kb_query` 默认开启 `navigation_only=true`，仅返回匹配条目的精简导航摘要与适用条件；支持传入 `known_refs` 自动剔除当前会话已读过的 `(unit_id, rev)` 单元；组装期 $O(N)$ 预算裁剪器（`< 0.5 ms`）严格遵守 `token_budget`，且**永不截断硬件与软件公理契约（`L1`）**（预算不足时诚实标记 `budget_met=False`）。 |
| **有界 JSON 溢出指针（`SpillPointer`）与只读零落盘** | 当 CLI `--json` 返回载荷超过阈值（默认 `16,384 B`）时，系统绝不输出半截损坏的 JSON 字符串，而是原子落盘至受管溢出文件并返回强类型 `SpillPointer`（含文件路径、字节数、`sha256` 校验值与 `preview_fields` 摘要）；仿真子命令传入 `--stdout-only` 时严格禁止任何落盘与溢出。MCP 侧仿真响应严格封顶 `8,192 B`，超限时经 `.runs/<run_id>/` 与 `read_artifact`（`4,096 B` Base64 分片 + 整文件 SHA-256 校验）安全分段读取。 |
| **远端剖析与算子 ABI 紧凑卡片** | `profiler` 在远端原地聚合 GB 级 `msprof` 追踪库，仅回传关键瓶颈算子与异常摘要；`inspect-op-abi` 默认分页（每页 25 条），单张算子 ABI 卡片严格控制在 `<= 250` Token。 |
| **因果仿真智能体简报（`agent_brief.json`）** | `mindie sim report` 在通过 `--lang both` 默认原子发布双语 Excel（`*_en.xlsx`、`*_zh.xlsx`）、离线交互式 HTML 与双层 `trace_view.json` 的同时，专门生成 `< 8 KB` 的 `agent_brief.json`，使智能体无需解析庞大电子表格即可直接读取最优并行配比、Roofline 瓶颈与可落地的优化动作。 |

---

## 6. 三态回执诚实性与原生逃生通道

MindIE-Agent 的核心工程哲学是：**平台工具永远只是智能体的加速器，绝不能成为阻塞任务完成的路障**。

1. **参数错误的确定性单步自修复（`InputRepairHint`）**
   - 当智能体传错参数名、枚举值或互斥选项时，CLI 与 MCP 统一返回退出码 `2` 及结构化 `input_repair` 列表，明确指出问题字段（`field`）、期望格式（`expected`）、修改建议（`suggestion`）与可直接复制的正确调用示例（`example`），让智能体在下一回合一次修正，无需反复试探。
2. **外部不确定状态强制对账与回执诚实性**
   - 若网络闪断发生在远端变更指令发出之后，返回体显式标记 `outcome="unknown"`、`effect_state="unknown"`、`retryable=false`（退出码 `11`），并提供只读对账入口（如 `workflow reconcile` 或 `remote job status`），引导智能体先核实远端真实状态再决定下一步。
   - 反之，若远端操作已成功提交，仅本地回执记账出错，返回体保持 `is_error=False` 并附带 `receipt_unconfirmed=True` 与 `receipt_warning`，防止智能体误以为远端执行失败而重复触发破坏性重试。
3. **非阻塞降级留痕与原生逃生通道（Native Escape Routes）**
   - 当可选加速路径（例如未预装编译器的环境回退纯 Python 仿真，或远端辅助探测脚本遇到非标定制容器）发生受控回退时，结果中显式附带 `degraded=True` 与结构化 `DegradedReason`（绝不静默吞没异常）。
   - 如果某个封装命令在特殊用户环境中不适用，返回契约会完整保留原始错误信息（`original_error`）、已确认的机器/容器/作业句柄，并通过 `native_escape_hint` 引导智能体在用户已授权范围内无缝切换至原生 Shell、标准 `ssh` 或任务级轻量脚本继续完成研发目标，同时继续遵守已分配的物理 NPU 租约边界。

---

## 延伸阅读

- [MindIE-Agent 系统架构](../architecture.md)：单包无环分层、双槽位原子升级与本地优先安全全景。
- [CLI、MCP 网关与知识检索参考](../cli-and-mcp.md)：五族工具方言完整映射表、22 个 CLI 子命令与 JSON Schema 规格。
- [因果性能模拟器架构（MindIE-Sim）](./mindie-sim.md)：五层因果性能仿真管线与 `agent_brief.json` 只读导出链路。
- [安装、原子更新与多宿主接入](../install-and-update.md) · [隐私与安全架构](../privacy-and-security.md)
