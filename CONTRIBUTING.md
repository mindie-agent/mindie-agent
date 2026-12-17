# 参与贡献指南

**简体中文** · [English](./CONTRIBUTING.en.md) · [返回首页](./README.md) · [文档中心](./docs/README.md) · [系统架构](./docs/architecture.md) · [术语表](./docs/glossary.md) · [文档防漂移治理](./docs/doc-governance.md)

欢迎来到 **MindIE-Agent** 开源社区！

MindIE-Agent 致力于构建**面向 AI Agent 的昇腾（Ascend）基础设施平台**——让每一条实战排障经验、每一个算子 ABI 契约、每一次因果性能推演都能沉淀为全社区共享的工程能力。无论你是昇腾算子与推理框架开发者、性能建模研究者，还是用 AI 编程助手日常工作的工程师，我们都非常欢迎你的贡献。

---

## 1. 贡献方式总览与一句话交给 AI Agent

你可以通过以下四个核心方向参与共建：

| 贡献方向 | 目标目录 | 典型贡献内容 |
| --- | --- | --- |
| **沉淀昇腾工程知识** | `corpora/` | 新增或完善四级工程知识单元（硬件/框架公理契约、标准排障规程、端到端研发工作流、实证调优模式）及结构化实测证据。 |
| **演进平台服务与多宿主集成** | `mindie_agent/` (`remote`, `coord`, `mcp`, `install`, `debugger`, `diagnostics`) | 增强远端 NPU 操作、无守护进程设备租约（`HostQueue`）、9 大 AI 编程宿主适配或跨平台安装体验。 |
| **扩展剖析器与因果性能仿真** | `mindie_agent/{contracts,profiler,sim}/` | 补充跨 CANN 版本的算子 ABI 签名模板、原地流式剖析能力、新模型结构目录或硬件原语建模。 |
| **完善双语文档与验证用例** | `docs/`, `tests/`, `scripts/` | 补充实战场景指南、跨平台隔离测试用例与自动化防漂移门禁。 |

### 一句话交给你的 AI 编程助手发起贡献

MindIE-Agent 本身就是 **Agent-Native 代码库**。打开 **Claude Code**、**OpenAI Codex CLI**、**Google Antigravity**、**Kimi CLI**、**OpenCode**、**DSH**、**WorkBuddy**、**OMP** 或 **ZCode**，可直接粘贴以下提示词开始开发：

```text
我想为 MindIE-Agent 贡献一个改进：<用一句话描述你想新增的特性、修复的缺陷或补充的昇腾工程知识>。
请严格遵循仓库根目录的 AGENTS.md 与 CONTRIBUTING.md 执行：
1. 先只读检查相关模块的 api.py / contracts / 测试用例，确认单包无环分层边界；
2. 实现改动并直接清理被替代的旧代码（减法优先），同步更新配对的中英双语活文档（.md 与 .en.md 二级标题严格 1:1 对齐，遵循 docs/glossary.md 标准术语）；
3. 在隔离环境下运行受影响的分层测试与 scripts/ci/pre_gate_check.py 全套门禁，全部零违规后整理提交摘要。
```

---

## 2. 开发环境准备与个人 Fork 工作流

### 本地可编辑开发环境

MindIE-Agent 采用轻量级单包架构（`Python >= 3.11`），核心运行时仅依赖 `PyYAML>=6.0,<7` 与 `packaging>=24.0`（零本地常驻守护进程，控制面零 `torch` / `torch_npu` 依赖）：

```bash
# 1. 克隆你的个人 Fork 仓库并配置上游只读远端（严禁直接向官方主仓推送分支）
git clone https://gitcode.com/<your_account>/MindIE-Agent.git
cd MindIE-Agent
git remote add upstream https://gitcode.com/Ascend/MindIE-Agent.git
git remote set-url --push upstream DISABLED_NO_PUSH_TO_ASCEND_ORG

# 2. 创建隔离虚拟环境并安装开发与测试依赖
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

# 3. 切出清晰命名的特性或修复分支
git checkout -b feat/<short-topic>
```

> [!IMPORTANT]
> **工作区整洁纪律**：提交时请显式指定文件路径（`git add <paths>`），切勿提交 `uv.lock`、临时构建目录、未跟踪草稿文件或本机配置缓存。全仓文本文件统一使用 Unix `LF` 换行符。

---

## 3. 单包分层架构与编码契约红线

在编写或审查 `mindie_agent/` 代码前，请确保遵守以下由静态门禁自动强制的架构不变量（详见 [系统架构](./docs/architecture.md) 与 [`AGENTS.md`](./AGENTS.md)）：

1. **严格单向无环依赖（`scripts/ci/check_monorepo_isolation.py`）**：
   - **共享基础层**：`contracts/` 仅允许导入 Python 标准库；`core/` 仅允许导入 `contracts/` 与自身。
   - **核心领域服务层**：`remote`、`knowledge`、`coord`（`-> remote`）、`diagnostics`（`-> remote`）、`check`（`-> remote`）、`debugger`（`-> remote`）、`offload`（`-> remote, coord`）严格按声明边单向调用。
   - **隔离双引擎与协同层**：`profiler/` 与 `sim/` 仅可导入 `contracts/`、`core/` 与自身，彼此零直接互引；跨引擎桥接统一收敛在 `integrations/`（且必须在函数调用点内延迟导入 `sim`/`profiler`），其上为 `exp/` 与 `workflows/`。
   - **外部交互入口层**：`cli/`（`< 25 ms` 延迟加载路由）、`mcp/`（11 个常驻零前置绑定工具）与 `install/`。控制面严禁导入 `torch` 或 `torch_npu`。
2. **冻结类型契约与减法优先**：
   - 跨模块公共接口统一定义在 `<pkg>/api.py` 与 `contracts/` 中，使用 `@dataclass(frozen=True, slots=True)` 与 `Literal`/`Enum`，拒绝裸 `dict[str, Any]` 隐式传参。
   - 废弃路径与孤立模块直接物理删除（每个生产模块必须可由声明入口静态到达）。
3. **跨平台安全与唯一基础设施守门人**：
   - 子进程统一经由 `core.process`（Windows 自动启用无窗 `CREATE_NO_WINDOW`，全仓禁用裸 `os.kill(pid, 0)` 与 Windows `os.execv`/`os.execve`）。
   - SQLite 数据库统一经由 `core.sqlite.open_database`（单点启用 WAL + `busy_timeout=5000`，显式拒绝 WSL2 DrvFS `/mnt/c` 挂载目录，只读检查在库不存在时零落盘）。
   - 网络与企业证书统一经由 `core.net`（严禁 `verify=False` 或静默跳过 TLS 校验）。
   - 异常处理中**必须**将 `except TimeoutError: raise` 置于 `except OSError:` 之前，严禁吞没超时或静默伪造空成功结果。
4. **开源许可证头自动检查**：
   - 新增 `.py`、`.sh`、`.ps1`、`.mjs`、`.ts` 源码文件须包含标准 Mulan PSL v2 文件头（可通过 `python3 scripts/ci/pre_gate_check.py --fix-headers` 自动补齐）。

---

## 4. 贡献昇腾工程知识语料（`corpora/`）

如果你在昇腾模型适配、分布式通信或算子调优中攻克了典型难题，欢迎将其沉淀为社区可复用的四级工程知识单元（`mindie-graded-unit/1`）：

1. **选择准确的分级类型**：
   - **硬件与软件公理契约（`L1`）**：芯片硬规格、CANN/框架版本契约或可复现微基准实测；
   - **标准排障规程（`L2` SOP）**：按报错码、日志特征与环境条件触发的分步定位流程；
   - **端到端研发工作流（`L3`）**：0-day 模型迁移、精度对齐或端到端部署流程；
   - **实证代码与配置调优模式（`L4`）**：经真机对照验证有效的优化方案，建议一并记录已排除的无效尝试（`rejected_history`），帮后来者少走弯路。
2. **写明精确适用边界**：明确标注适用的芯片代际（如 `A2` / `A3` / `A5`）、CANN 版本范围与推理框架版本，避免把特定版本经验泛化为全局结论。
3. **本地校验与脱敏扫描**：
   ```bash
   # 校验知识单元结构、引用完整性与出版规范
   mindie kb lint --json
   mindie kb publication-check --json

   # 运行拒绝静默降级的脱敏检查（确保零私网 IP、零密钥与内部主机名）
   mindie kb redact --check --repo-root . --json
   ```

---

## 5. 双语活文档同步与术语自检清单

MindIE-Agent 将文档视为与代码同等受 CI 保护的一等公民（完整规范见 [文档防漂移治理规范](./docs/doc-governance.md)）。提交 Pull Request 前请逐项确认：

- [ ] **同 PR 代码-文档联动更新**：若改动涉及 CLI 子命令/参数、MCP 工具、`plugins/ssot.yaml`、安全隐私策略、安装脚本或架构边界，已同步更新对应的 `.md` 与 `.en.md` 文档。
- [ ] **中英双语二级标题 1:1 对齐**：每个修改的 `<name>.md` 与 `<name>.en.md` 均保持自然流畅的母语表达，且 `## ` 二级章节数量完全一致。
- [ ] **零内部黑话与统一术语**：正文已对齐 [术语表与核心概念参考](./docs/glossary.md)，不含内部研发冲刺批次、事后复盘编号或未展开说明的分级缩写。
- [ ] **特殊门禁锚点与架构清单完好**：
  - 修改 `docs/install/enterprise-network.md` 时，已保留全部 `<a id="..."></a>` 故障排障锚点（`ENT005`）；
  - 修改 `mindie_agent/sim/` 或 `docs/architecture/mindie-sim.{md,en.md}` 时，中英双语 `ag015:architecture-manifest` JSON 块与紧随其后的首个 Mermaid 图完全一致（`AG015`）。
- [ ] **零敏感信息与示例合规**：文档中仅使用 RFC 5737 示例 IP（如 `192.0.2.10`）、`.example` 示例域名与通用用户名占位符，不含任何本机工作站个人主目录绝对路径。

---

## 6. 提交前必跑验证与许可协议（CLA & MulanPSL-2.0）

### 本地一键提交前自检

在发起 Pull Request 前，请在仓库根目录执行以下验证命令并确认全部退出码为 `0`（完整四级验证与多平台实机巡检方法见 [多平台与实机验证体系](./docs/verification.md)）：

```bash
# 1. 一站式快速门禁（语法、许可证头、LF 换行、双语 H2 对等、文档链接、AST 安全规则）
python3 scripts/ci/pre_gate_check.py --full

# 2. 仿真引擎架构双射门禁与开源发布红队扫描（零私网 IP / 零凭据泄漏）
python3 scripts/ci/sim/check_arch_governance.py
python3 scripts/ci/check_oss_release_redteam.py

# 3. 代码风格检查、JS 宿主适配库单测与本地隔离 Python 测试套件
ruff check mindie_agent scripts tests
node --test packages/mindie-host-js/test.mjs
pytest -q -m "not live_npu and not live_host"
```

### 开源许可协议与贡献者签署（CLA）

- **开源许可证**：MindIE-Agent 采用 [木兰宽松许可证 第2版（MulanPSL-2.0）](./LICENSE) 开源发布。若 PR 涉及第三方依赖变更（核心运行时原则上严禁新增依赖），必须同步核验并更新 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。
- **贡献者许可协议（Ascend CLA）**：每次 Git 提交的 `user.email` 必须使用已签署昇腾社区贡献者许可协议（CLA）的邮箱地址。提交 Pull Request 后，社区门禁会自动核验 CLA 签署状态与全量 CI 检查结果。
