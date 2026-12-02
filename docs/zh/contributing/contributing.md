# 贡献指南

感谢你对 **MindIE-Agent** 的关注！无论你是提交 Bug 反馈、改进文档、补充昇腾领域 Skills 与工程知识语料，还是参与性能剖析（Profiler）、故障与精度调试（Debugger）、因果性能仿真（Sim）及平台核心代码研发，都欢迎通过 Issue 或 Pull Request 参与社区共建。

---

## 1. 你可以贡献什么

MindIE-Agent 采用轻量级单包分层架构，核心涵盖 CLI、MCP 网关、多宿主插件集成、内置 Skills、分级知识语料与昇腾全链路工程工具。常见贡献方向包括：

| 贡献类型 | 目标范围 | 典型贡献内容 |
| --- | --- | --- |
| **问题反馈** | [GitCode Issues](https://gitcode.com/Ascend/MindIE-Agent-private/issues) | 提交 Bug 报告、功能建议、兼容性问题或文档勘误。 |
| **领域 Skills 扩展** | `skills/` | 新增或完善面向昇腾研发、排障、剖析与调优场景的 `SKILL.md` 及配套辅助脚本。 |
| **工程知识语料** | `corpora/` | 沉淀 L1–L4 分级昇腾工程知识单元（芯片/框架契约、排障 SOP、端到端工作流、实证调优经验）与结构化证据。 |
| **Profiler / ABI** | `mindie_agent/profiler/`、`mindie_agent/contracts/` | 扩展受控 `msprof` 采集、原地 SQLite 解析、跨 CANN 版本算子 ABI 注册表与算子复现能力。 |
| **Debugger / Preflight** | `mindie_agent/debugger/`、`mindie_agent/check/` | 增强错误码解码、日志归因分析、ACLGraph 守卫、精度定位与环境/权重预检。 |
| **性能建模（Sim）** | `mindie_agent/sim/` | 扩充硬件与模型目录、因果性能建模原语、效率分解与部署求解能力。 |
| **平台服务与多宿主集成** | `mindie_agent/{cli,mcp,remote,coord,install,diagnostics,workflow,exp}/`、`plugins/` | 优化远端 NPU 运维、无守护进程 `HostQueue` 租约、8 大 AI 编程宿主集成与跨平台安装升级体验。 |
| **文档与测试** | `docs/`、`tests/`、`scripts/` | 完善中文/英文文档、补充隔离单元测试与自动化门禁检查。 |

贡献前建议先浏览以下基础资料，了解项目边界与工程规范：

- [项目总览](../../../README.md)与[版本说明](../release_notes.md)
- [系统架构与包边界](../../architecture.md)
- [CLI、MCP 网关与知识库参考](../../cli-and-mcp.md)
- [隐私与安全架构](../../privacy-and-security.md)
- [发布流程与 CI 门禁](../../release-process.md)
- [协作者与 AI Agent 规范](../../../AGENTS.md)

---

## 2. 开发环境准备与 Fork 工作流

### 环境要求

- **Python**：`3.11+`（核心运行时仅依赖 `PyYAML` 与 `packaging`，零本地守护进程，控制面零 `torch` / `torch_npu` 依赖）
- **Git**：支持 DCO 签名提交（`git commit -s`），统一使用 Unix `LF`（`\n`）换行符
- **Node.js**（仅在修改 `packages/` 或 JS 宿主适配层时需要）

### 克隆个人 Fork 并配置本地开发环境

请通过个人 Fork 仓库开发并向 `Ascend/MindIE-Agent-private` 的 `master` 分支提交 Pull Request，**切勿直接向官方组织主仓推送分支**：

```bash
# 1. 克隆你的个人 Fork 仓库
git clone git@gitcode.com:<your_account>/MindIE-Agent.git
cd MindIE-Agent

# 2. 添加上游主仓并禁用直接推送上游
git remote add upstream git@gitcode.com:Ascend/MindIE-Agent-private.git
git remote set-url --push upstream DISABLED_NO_PUSH_TO_ASCEND_ORG

# 3. 创建隔离虚拟环境并安装开发与测试依赖
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

# 4. 验证 CLI 基础入口
mindie --version
```

---

## 3. 开发与提交流程

### 第一步：提交 Issue 或确认任务范围

- 重大架构调整或跨模块改动前，建议先在 [GitCode Issues](https://gitcode.com/Ascend/MindIE-Agent-private/issues) 说明背景、动机与设计思路，避免重复投入。
- 细小的文档修复、Bug 修复或单点能力增强可直接提 PR，并在 PR 描述中讲清影响范围。

### 第二步：基于最新 `upstream/master` 切出特性分支

```bash
git fetch upstream master
git checkout -b feat/<short-topic> upstream/master
```

建议分支命名清晰表达意图，例如 `feat/<topic>`、`fix/<topic>`、`docs/<topic>`。

### 第三步：遵循架构契约与编码红线

修改代码时请遵守仓库静态门禁自动强制的核心约定（详见 [系统架构与包边界](../../architecture.md) 与 [AGENTS.md](../../../AGENTS.md)）：

1. **严格单向无环分层依赖**：
   - `contracts/` 仅允许依赖 Python 标准库；`core/` 仅允许依赖 `contracts/` 与自身。
   - `profiler/` 与 `sim/` 互不直接导入；跨引擎协作统一收敛于 `integrations/`（并在调用点延迟导入）。
   - 控制面代码严禁导入 `torch` 或 `torch_npu`。
2. **减法优先与零孤立代码**：废弃或被替代的实现应直接物理删除，不保留冗余兼容分支或僵尸模块。
3. **跨平台安全与基础设施统一入口**：
   - 子进程调用统一走 `core.process`（保障 Windows 无弹窗执行，禁用裸 `os.kill(pid, 0)`）。
   - SQLite 访问统一走 `core.sqlite.open_database`（单点 WAL 配置，保护只读场景与 WSL2 DrvFS）。
   - 网络请求与企业证书配置统一走 `core.net`（严禁静默关闭 TLS 校验）。
   - 异常处理中须将 `except TimeoutError: raise` 置于 `except OSError:` 之前，不得静默吞没超时或伪造成功状态。
4. **许可证头与文件整洁**：
   - 新增源码文件（`.py`、`.sh`、`.ps1`、`.mjs`、`.ts`）须携带标准 `MulanPSL-2.0` 许可证头。
   - 全仓文本文件统一使用 `LF` 换行符；文档与示例严禁包含真实私网 IP、本机绝对路径或任何密钥凭据。

### 第四步：本地运行自检与分层测试

提交前请在仓库根目录运行受影响测试及门禁脚本（完整多平台验证方法见 [多平台验证手册](../../verification-4machines.md)）：

```bash
# 1. 文档链接、AGENTS 预算与 LF 换行检查
python3 scripts/ci/check_docs_and_agents.py
python3 scripts/ci/check_lf_eol.py

# 2. 架构边界、许可证头与跨平台安全门禁（代码类 PR 必跑）
python3 scripts/ci/pre_gate_check.py --full
python3 scripts/ci/check_monorepo_isolation.py
python3 scripts/ci/check_oss_release_redteam.py

# 3. 本地隔离单元测试（零宿主配置污染）
pytest -q -m "not live_npu and not live_host"
```

### 第五步：DCO 签名提交与发起 Pull Request

提交 Commit 时请使用清晰规范的提交信息，并通过 `-s` 参数附加 `Signed-off-by`（DCO）声明：

```bash
git add <changed-files>
git commit -s -m "docs: 补充中文贡献指南与合规声明"
git push -u origin <your-branch>
```

在 GitCode 创建指向 `Ascend/MindIE-Agent-private:master` 的 Pull Request 时，请在 PR 描述中写明：

- **改动动机与核心内容**（如有对应 Issue 请一并关联）
- **影响范围**（涉及模块、CLI/MCP 接口或文档变更）
- **本地验证方式与结果**（运行的测试与门禁命令）

---

## 4. 按贡献类型的专项指引

### Skills 扩展（`skills/`）

1. 在 `skills/` 下按清晰语义命名目录，编写 `SKILL.md`（包含规范的 frontmatter、清晰触发边界与分步操作指引）。
2. 如需辅助脚本，确保其具备最小权限、跨平台兼容、零硬编码凭据与可重复执行特性。
3. 核验对应 Skill 不引入冗余上下文开销，且仅在昇腾或对应场景按需触发。

### 昇腾工程知识语料（`corpora/`）

1. 按知识类型准确划分级别：`L1`（硬件/软件公理契约）、`L2`（标准排障 SOP）、`L3`（端到端研发工作流）、`L4`（真机验证调优模式）。
2. 清晰标注适用的芯片代际（如 `A2` / `A3` / `A5`）、CANN 版本与推理框架适用边界。
3. 提交前执行本地校验与脱敏扫描，确保零私网 IP、零内部主机名、零密钥泄漏：
   ```bash
   mindie kb lint --json
   mindie kb publication-check --json
   mindie kb redact --check --repo-root . --json
   ```

### Profiler、Debugger 与 Sim 引擎开发

- **Profiler**：保持零原始大数据全量回传（Zero-Raw-Pull）与原地解析原则；新增算子 ABI 契约时同步校验跨 CANN 版本模板与复现单测。
- **Debugger**：保持诊断与错误码解析零 `torch` 依赖、流式低内存占用以及零 `pickle` 反序列化安全边界。
- **Sim**：保持纯 CPU、零设备上下文与因果建模一致性，严禁在仿真模型中引入破坏守恒关系的硬编码补丁；修改仿真架构后同步更新架构文档与治理门禁。

### 文档贡献（`docs/`）

- 保证所有相对 Markdown 链接指向仓库内真实存在的文件，通过 `python3 scripts/ci/check_docs_and_agents.py` 检查。
- 文档示例统一使用 RFC 5737 示例 IP（如 `192.0.2.10`）、`.example` 示例域名与通用占位符，严禁写入本机个人目录绝对路径或真实环境信息。
- 若代码变更涉及 CLI 参数、MCP 工具、安全策略或安装步骤，请在同一个 PR 中同步更新对应文档。

---

## 5. 开源许可证与 CLA / DCO 协议

- **开源许可证**：MindIE-Agent 源码采用 [木兰宽松许可证 第2版（MulanPSL-2.0）](../legal/LICENSE2.md) 开源，`docs/` 目录下的文档适用 [CC-BY 4.0](../legal/LICENSE1.md) 许可证，详情见 [许可证声明](../legal/license_notice.md)。如涉及第三方依赖变更，须同步核验 [THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md)。
- **贡献者许可协议（Ascend CLA）与 DCO**：每次提交所使用的 Git `user.email` 须与已签署昇腾社区 CLA 的邮箱保持一致，并通过 `git commit -s` 声明遵循开发者原创证书（DCO）。提交 PR 后社区 CI 门禁将自动校验 CLA 状态及合规检查项。
- **安全与免责**：如发现潜在安全漏洞，请勿在公开 PR 或 Issue 中披露可利用细节，请参阅 [安全声明](../legal/SECURITY.md) 与 [免责声明](../legal/disclaimer.md)。
