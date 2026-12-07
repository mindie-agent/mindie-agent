# 文档防漂移治理规范

**简体中文** · [English](./doc-governance.en.md) · [返回首页](../README.md) · [文档中心](./README.md) · [术语表](./glossary.md) · [参与贡献指南](../CONTRIBUTING.md)

在高速演进的开源工程与多智能体协作研发中，文档最大的敌人不是“缺少文档”，而是**文档与真实代码悄然脱节（Documentation Drift）**——过期的命令行参数、不一致的插件配置表、被淘汰的内部代号，不仅会误导人类开发者，更会让读取仓库文档的 AI 编程助手产生系统性幻觉。

本文档定义了 **MindIE-Agent** 的**防漂移文档架构（Anti-Drift Documentation Architecture）**：通过明确的**单一事实源（SSOT）分层**、**代码变更联动触发矩阵**、**机械化 CI 静态门禁**与**面向 AI Agent 的维护执行规程**，确保每一行公开文档都与当前代码仓事实严丝合缝。

```mermaid
flowchart LR
    subgraph CodeSSOT["1. 代码与清单唯一真值 (Code & Manifest SSOT)"]
        PY["mindie_agent/ 契约与实现<br/>(contracts/, cli/, mcp/, sim/)"]
        YAML["plugins/ssot.yaml<br/>(8 宿主配置与 SemVer 范围)"]
        CORP["corpora/ 知识语料清单<br/>(corpus-manifest.json)"]
    end

    subgraph DocTiers["2. 分层文档体系 (Layered Documentation)"]
        AG["AGENTS.md (根<=40行 / 子域<=60行)<br/>分级架构与开发契约"]
        SK["常驻 SKILL.md (<=20行)<br/>静默意图路由提示"]
        DOCS["中英双语活文档 (.md + .en.md)<br/>README / 架构 / 指南 / 术语表"]
    end

    subgraph Gates["3. 自动化防漂移门禁 (Mechanical CI Gates)"]
        G1["check_docs_and_agents.py<br/>预算 · 相对链接 · 零本地路径"]
        G2["pre_gate_check.py<br/>双语 H2 对等 · LF 换行 · 依赖隔离"]
        G3["check_enterprise_net_invariants.py<br/>ENT004 技能预算 · ENT005 锚点核验"]
        G4["check_arch_governance.py (AG015)<br/>Sim 源码 <-> 双语架构清单同构"]
        G5["check_oss_release_redteam.py<br/>零私网 IP · 零内部域名与凭据"]
    end

    PY & YAML & CORP --> AG & SK & DOCS
    AG & SK & DOCS --> G1 & G2 & G3 & G4 & G5
```

---

## 1. 为什么传统开源文档会漂移：单一事实源架构（SSOT）

文档漂移的根源在于**同一份易变事实在多个位置手工抄写**。MindIE-Agent 按信息生命周期将仓库资产划分为四层，每类事实只允许拥有**唯一权威真值源**：

| 资产层级 | 仓库路径 | 唯一权威职责（SSOT） | 严格禁止事项 |
| --- | --- | --- | --- |
| **代码契约与声明清单** | `mindie_agent/**/api.py`, `contracts/`, `cli/main.py`, `mcp/schemas.py`, `plugins/ssot.yaml`, `pyproject.toml` | 子命令路由、参数名、退出码、MCP 工具 JSON Schema、8 大宿主 SemVer 兼容范围、透传环境变量列表与运行时依赖上限。 | 严禁在文档中捏造源码中不存在的 CLI 标志、MCP 工具名或隐私档位。 |
| **分级 AI 行为宪章** | `AGENTS.md`, `**/AGENTS.md` | 面向研发智能体与贡献者的单包分层边界、各重型子域契约与快速验证入口。硬性预算：**根 `<= 40` 行 / `<= 800` 词；子域 `<= 60` 行 / `<= 900` 词**。 | 保持正向架构契约表述（仅对版权与许可证保留硬性严禁条款），不塞入长篇教程或冲刺草稿。 |
| **宿主常驻与按需技能** | `plugins/templates/SKILL.md.tmpl`, `skills/*/SKILL.md` | 运行时对话中的轻量级工具路由提示。常驻 `SKILL.md` 硬性预算：**`<= 20` 行且 `<= 600` Token**。 | 严禁写入安装步骤、企业代理配置、`--ca-bundle`、`--airgap` 或 `SHA256SUMS` 等部署文本（由 `ENT004` 强制拦截）。 |
| **公开中英双语活文档** | `README.{md,en.md}`, `CONTRIBUTING.{md,en.md}`, `corpora/README.{md,en.md}`, `docs/**/*.{md,en.md}` | 产品愿景、系统架构、端到端使用场景、企业网络部署、安全隐私保证、多平台验证手册与标准术语表。 | 严禁保留失效相对链接、本机绝对路径、私有 IP、内部主机名或未解释的内部研发代号。 |

---

## 2. 代码变更到文档同步的强制触发矩阵

任何修改运行时行为、公共接口或宿主集成契约的 Pull Request，**必须在同一个 PR 内同步更新对应的中英双语活文档**（`.md` 与 `.en.md` 同时更新）：

| 变更的源码 / 配置路径 | 必须同 PR 核查并同步的活文档（含 `.en.md`） | 核验重点与对应门禁 |
| --- | --- | --- |
| `mindie_agent/cli/**` 或各子包 `cli.py` | `docs/cli-and-mcp.md`, `README.md` | 核对 22 个标准子命令、短别名、关键参数与退出码（`core/outcome.py`）。 |
| `mindie_agent/mcp/**`, `knowledge/api.py` | `docs/cli-and-mcp.md`, `docs/architecture/agent-integration.md` | 核对 11 个常驻 MCP 工具名、5 类宿主方言映射表及 `<= 6,500 B` 列表预算。 |
| `plugins/ssot.yaml`, `mindie_agent/install/**`, `packages/mindie-host-js/**` | `docs/install-and-update.md`, `docs/architecture/agent-integration.md`, `docs/verification.md` | 核对 `mindie-plugins-ssot/2` 中 8 大宿主的传输方式、SemVer 范围、环境变量透传数及双槽位升级路径。 |
| `mindie_agent/core/net.py`, `scripts/install.py`, `install.sh`, `install.ps1` | `docs/install/enterprise-network.md`, `docs/install-and-update.md` | 确保代码中所有 `doc_ref` `#anchor` 在 `docs/install/enterprise-network.md` 中均有显式 `<a id="..."></a>` 锚点（`ENT005`）。 |
| `mindie_agent/core/{consent,redact,sqlite}.py`, `remote/command_policy.py`, `diagnostics/**`, `debugger/capsule.py` | `docs/privacy-and-security.md`, `docs/glossary.md` | 核对五档 `ConsentTier` 取值、双层脱敏规则、高危命令拦截范围与 SQLite WSL2 DrvFS 保护逻辑。 |
| `mindie_agent/contracts/**`, `core/**`, `coord/**`, `offload/**`, `integrations/**`, `exp/**`, `workflows/**`, `profiler/**` | `docs/architecture.md`, `docs/cli-and-mcp.md`, `docs/glossary.md` | 核对包间单向无环依赖图（`check_monorepo_isolation.py`）、`AbiInvocationSpec` 规模与四级卸载语义。 |
| `mindie_agent/sim/**` | `docs/architecture/mindie-sim.md`, `docs/architecture/mindie-sim.en.md` | 保持 `ag015:architecture-manifest` JSON 块与紧随其后的首个 Mermaid 流程图在中英双语文档中 100% 字节/拓扑同构（`AG015`）。 |
| `corpora/**` | `corpora/README.md`, `docs/cli-and-mcp.md` | 核对语料总条目数、四级知识单元分布与证据文件计数。 |
| `pyproject.toml`, `scripts/release/**`, `scripts/ci/**` | `docs/release-process.md`, `CONTRIBUTING.md`, `docs/doc-governance.md` | 核对运行时依赖上限、Wheel 体积阈值与门禁脚本清单。 |
| `scripts/verify_host_surface.py`, `scripts/patrol/**`, `tests/live_patrol/**` | `docs/verification.md` | 核对四类验证平台 Profile、宿主组合及隔离安全不变量。 |

---

## 3. 自动化防漂移 CI 门禁体系

MindIE-Agent 不依赖人工记忆来维持文档质量，而是通过 `scripts/ci/` 下的零外部依赖纯标准库脚本在本地提交与 CI 流水线中强制阻断漂移：

### 已上线强制门禁（每次提交必过）

| 门禁脚本 | 执行耗时 | 机械化校验规则 |
| --- | :---: | --- |
| `scripts/ci/check_docs_and_agents.py` | `< 0.2 s` | 1. 强制根 `AGENTS.md <= 40` 行 / `<= 800` 词及子域 `**/AGENTS.md <= 60` 行 / `<= 900` 词；<br>2. 解析根目录 `*.md`、`**/AGENTS.md` 与 `docs/**/*.md` 中所有非代码块相对链接，目标文件不存在立即失败；<br>3. 拦截任何本机工作站用户主目录绝对路径泄漏（macOS / Linux / Windows 本地个人目录）；<br>4. 校验 `docs/archive/`（若存在）无空文件。 |
| `scripts/ci/pre_gate_check.py` (`bilingual_h2_parity`) | `< 2.0 s` | 自动配对活跃文档的 `<name>.md` 与 `<name>.en.md`（排除代码块后统计 `^## ` 二级标题数量），中英二级章节数不一致立即阻断。同时串联语法编译、LF 换行、许可证头与包隔离检查。 |
| `scripts/ci/check_lf_eol.py` | `< 0.3 s` | 强制全仓 Markdown、Python、Shell、YAML 文件使用 Unix `LF` 换行符（仅豁免 Windows `.cmd`/`.bat` 与二进制文件）。 |
| `scripts/ci/check_enterprise_net_invariants.py` | `< 0.3 s` | • **`ENT003`**：拦截源码中硬编码旧版多仓 URL，锁定单一主仓 `https://gitcode.com/Ascend/MindIE-Agent`；<br>• **`ENT004`**：强制常驻 `SKILL.md` `<= 20` 行 / `<= 600` Token，且严禁混入安装与代理排障文档；<br>• **`ENT005`**：AST 扫描 `core/net.py` 与 `scripts/install.py` 引用的全部 `enterprise-network.md#<anchor>`，逐一校验锚点在文档中真实存在。 |
| `scripts/ci/sim/check_arch_governance.py` (`AG015`) | `< 3.0 s` | 强制 `mindie_agent/sim/` 全量受管源码文件与 `docs/architecture/mindie-sim.{md,en.md}` 中的 JSON 所有权清单及首个 Mermaid 流程图保持 **100% 双向双射（零未映射模块、零非法跨层引用、中英清单字节级一致）**。 |
| `scripts/ci/check_oss_release_redteam.py` | `< 5.0 s` | 扫描工作区跟踪文件、Git 历史对象与发布构建产物，阻断 RFC 1918 / CGNAT 私网 IP、企业内网域名/邮箱、工号、实验室集群别名及任何密钥凭据。 |

### 持续演进方向（自动化表面快照与术语静态扫描）

在现有门禁基础上，贡献者扩展自动化文档校验时应优先遵循以下两项演进准则：
1. **CLI / MCP / `ssot.yaml` 表面快照对账**：通过调用 `mindie --schema`、`mindie_agent.mcp.schemas.build_tool_schemas()` 与解析 `plugins/ssot.yaml`，自动比对文档表格中的子命令集合、工具字节预算与宿主 SemVer 范围，从源头消除版本迭代后的表格滞后。
2. **退役内部代号静态拦截（Terminology Lint）**：对活跃公开文档（排除 [术语表第 6 节退役对照表](./glossary.md#retired-shorthand)）扫描内部研发阶段代号，确保新提交不再引入未定义缩写。

---

## 4. 中英双语对等规范与写作风格红线

1. **中文默认（`.md`）+ 地道英文镜像（`.en.md`）**：
   - 每个面向用户与贡献者的文档均以简体中文 `.md` 作为默认入口，并在同目录提供同名 `.en.md` 英文版本。
   - 首行紧接一级标题下方放置双向语言与导航栏（中文页：` **简体中文** · [English](./<name>.en.md) `；英文页：` [简体中文](./<name>.md) · **English** `），且中文页内链统一指向 `.md`，英文页内链统一指向对应的 `.en.md`。
   - **拒绝机翻腔**：英文版必须符合国际主流开源基础设施项目的母语技术表达习惯，切勿逐字硬译中文长句。
2. **二级标题（`##` H2）严格 1:1 对齐**：
   - 同一对 `.md` 与 `.en.md` 的 `## ` 二级章节数量与逻辑顺序必须完全一致，以便人类读者对照阅读并通过 `bilingual_h2_parity` 门禁。
3. **渐进式信息披露（Progressive Disclosure）**：
   - 首页与各篇文档首屏优先阐明**核心价值、适用场景与最简上手路径**；底层实现细节（如字节级预算、锁文件协议、异常状态转换表）置于后续深入章节或专属参考文档中，避免首屏被琐碎实现指标淹没。
4. **文档内嵌 Mermaid 绘图规范**：
   - 仅使用 GitHub / GitCode 原生稳定渲染的图类型（`flowchart TD/LR`、`sequenceDiagram`、`stateDiagram-v2`）。
   - 凡包含括号 `()`、方括号 `[]`、斜杠 `/` 或冒号 `:` 的节点标签，**必须使用英文双引号包裹**（例如 `CLI["cli (22 个子命令)"]`）；节点内多行折行统一使用 `<br/>`（勿写字面量 `\n`），且严禁混入其他复杂 HTML 标签。
5. **安全占位符与示例数据规范**：
   - 示例 IP 地址**仅允许**使用 RFC 5737 文档专用网段（`192.0.2.0/24`、`198.51.100.0/24`、`203.0.113.0/24`）或本地回环地址（`127.0.0.1`）。
   - 示例域名仅使用 `.example` / `.example.com`（如 `proxy.corp.example`、`mirror.corp.example`）；示例主机别名使用 `<ascend-host>`；示例用户名仅使用通用占位名（`dev`、`root`、`ubuntu`、`<ssh_user>`）。

---

## 5. 文档生命周期：活文档、不可变发布记录与归档规则

| 文档生命周期类型 | 路径范围 | 维护与演进策略 |
| --- | --- | --- |
| **活跃活文档（Living Docs）** | `README*`, `CONTRIBUTING*`, `AGENTS.md`, `**/AGENTS.md`, `corpora/README*`, `docs/**`（不含发布说明与归档） | **永远只描述当前分支 `HEAD` 的真实状态**。执行“减法优先（Subtraction-First）”：当旧机制、旧参数或内部实验脚本退役时，直接原地更新或通过 `git rm` 删除被取代的旧文档，不保留 `*_old.md`、`*_v1.md` 或并存矛盾说明。 |
| **版本发布说明（Release Notes）** | `docs/releases/*.md`、`docs/zh/release_notes.md` | 作为特定发行版的时间戳快照，保留该版本发布时的特性摘要、锁定实测结果与升级指引；仅在后续文档目录合并重构时同步修正失效的相对链接，不篡改历史实测结论。 |
| **历史设计归档（Historical Archive）** | `docs/archive/**` | 仅用于存放仍有长期架构溯源价值的已完成重大设计方案。迁入时必须使用 `git mv` 并在文件顶部添加 4 行归档头（标注归档状态、替代它的活跃文档链接、归档日期与历史背景）；纯内部冲刺草稿或临时实验巡检表直接 `git rm` 清理，不入归档库。 |

---

## 6. AI 编程智能体文档维护执行手册

当 AI 编程助手（单会话独立开发或多智能体协同分片开发）承担代码或文档修改任务时，请严格按以下五步闭环执行：

1. **先查源码真值，后动笔写文档**：
   - 写任何 CLI 命令、参数、环境变量或配置字段前，先只读检查对应源码（`mindie_agent/cli/`、`mindie_agent/mcp/`、`plugins/ssot.yaml`、`mindie_agent/core/consent.py`、`pyproject.toml`），以源码 AST 与配置定义为唯一依据。
2. **对齐官方双语术语表**：
   - 查阅 [术语表与核心概念参考](./glossary.md)，确保正文中不出现任何已退役内部代号，首次提及分级知识单元或四级算力卸载时给出清晰直白的定义。
3. **成对编辑 `.md` 与 `.en.md` 并核对锚点**：
   - 同步完成中文主文档与英文镜像文档的修改，确认双方 `## ` 二级标题数量完全一致；若修改 `docs/install/enterprise-network.md`，确认全部 `<a id="..."></a>` 锚点完好保留。
4. **多智能体分片边界交接协议（Scoped-Worker Handoff）**：
   - 若当前智能体仅被授权修改 `mindie_agent/` 代码文件而无权直接编辑 `docs/`，绝不可静默忽略文档影响；必须在交接摘要中按固定三元组列出待同步项：**`目标文档 + 章节`、`旧契约 -> 新契约`、`源码文件:行号与单测依据`**，由文档负责人或合入前检查环节统一闭环。
5. **提交前运行四条本地静态门禁（全部返回 `0` 方可提交）**：
   ```bash
   python3 scripts/ci/check_docs_and_agents.py
   python3 scripts/ci/check_lf_eol.py
   python3 scripts/ci/pre_gate_check.py
   python3 scripts/ci/sim/check_arch_governance.py
   ```
