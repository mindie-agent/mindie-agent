# 开源发布流程、打包规范与质量门禁

**简体中文** | [English](./release-process.en.md) · [文档中心](./README.md) · [系统架构](./architecture.md) · [安装与升级](./install-and-update.md) · [验证方法论](./verification.md) · [参与贡献](../CONTRIBUTING.md)

> [!TIP]
> **单包交付、离线自包含、全量门禁可复现**：MindIE-Agent 以纯标准 Python Wheel（`mindie-agent`）为核心，配套生成支持物理隔离网一键安装的五文件交付包、`< 30` 行的 `release-channel.json` 发布通道清单与确定性 `SHA256SUMS` 摘要，并通过消费端契约门禁、沙箱冷启动冒烟与静态安全红队门禁保障每次发布的可靠性。

---

## 发布制品体系与极简依赖边界

MindIE-Agent 采用 `hatchling>=1.25.0` 构建跨平台 `py3-none-any` 纯 Python 包（兼容 `Python 3.11 / 3.12 / 3.13`），暴露命令行入口 `mindie-agent`、`mindie` 与 `mindie-askpass`：

| 制品与约束项 | 规范标准 | 工程价值 |
| --- | --- | --- |
| **运行时核心依赖** | 严格锁定 **`PyYAML>=6.0,<7`** 与 **`packaging>=24.0`** 两项 | 控制面零 `torch` / `torch_npu` 依赖，企业私有镜像白名单准入极简 |
| **Wheel 体积上限** | 压缩态 `<= 50 MiB` / 解压态 `<= 200 MiB` | 秒级下载与双槽位切换，杜绝测试夹具或重型二进制意外混入 |
| **内置宿主与技能资产** | `plugins/ssot.yaml`、`SKILL.md.tmpl`、零依赖 `@mindie-agent/host-js` 及按需技能 | 单 Wheel 自包含支持全部 9 大 AI 编程宿主编译与注册 |
| **制品纯净度黑名单** | 严禁混入 `tests/`、`docs/`、`scripts/`、`corpora/`、`AGENTS.md`、`__pycache__`、本地绝对路径或私钥块 | 构建脚本自动逐文件扫描，命中任何违禁条目立即终止打包 |
| **标准五文件离线发布包** | `install.py` + `SHA256SUMS` + `release-channel.json` + `*-wheelhouse.tar.gz` + `mindie-corpora-*.tar.gz` | 同时满足在线一键安装与物理隔离网（Air-Gap）零外网部署 |

---

## 语义化版本与九端宿主前向兼容策略

- **语义化版本与单调通道修订号**：遵循语义化版本规范（SemVer），同时在 `release-channel.json` 中维护单调递增的整数 `revision`，客户端仅接受版本或修订号严格前向递增的升级，防止重放降级攻击。
- **九端宿主兼容范围声明**：`release-channel.json`（严格限制在 `< 30` 行以内、仅允许 `https://` 发布地址）直接从 `plugins/ssot.yaml` 同步全部 9 大 AI 编程宿主（`codex`、`cc`、`agy`、`dsh`、`kimi`、`wb`、`oc`、`omp`、`zcode`）的兼容 SemVer 区间。
- **语料与本地经验无损演进**：公开知识库归档包通过原子替换更新 `feeds/`，用户通过 `mindie kb distill` 在本地沉淀的 `local/` 私有知识单元在升级过程中完全保留。

---

## 标准离线与在线发布构建流程

使用 `scripts/release/build_release.py` 可在任意干净工作站一键生成并审计全套发布制品。构建过程严格限定在 `--output-dir` 输出目录内执行，不会污染仓库根目录的 `dist/` 或 `build/`，并在退出时无条件清理临时目录：

```bash
# 构建并审计完整发布制品包（Wheel + 离线 Wheelhouse + 知识语料归档 + SHA256SUMS + release-channel.json）
python3 scripts/release/build_release.py \
  --output-dir /tmp/mindie-release-v0.2.0 \
  --corpora-dir ./corpora \
  --revision 1 \
  --json
```

构建脚本会依次自动完成四步校验：
1. 构建 `mindie-agent` Wheel 并执行体积上限、双依赖白名单、违禁目录及本机路径/密钥残留扫描；
2. 打包包含 `mindie-agent`、`PyYAML` 与 `packaging` 的离线 Wheelhouse 归档；
3. 按固定时间戳确定性打包四级工程知识语料归档并生成文件名绑定的 `SHA256SUMS`；
4. 生成 `release-channel.json`，并直接调用真实的客户端解析器 `mindie_agent.install.channel.parse_release_channel()` 反向核验。

---

## 发布前自动化质量与安全门禁

每次正式打标（Tag）或发布候选包前，必须全部通过以下四组自动化门禁（详见[验证方法论](./verification.md)与[文档反漂移治理](./doc-governance.md)）：

### 1. 发布消费端契约门禁与隔离沙箱冒烟门禁

- **发布消费端契约门禁（`check_r3_consumer.py`）**：直接调用真实安装通道消费代码核验 `--release-dir`，并主动运行 3 项负向防篡改自检——验证篡改字节摘要、`http://` 降级链接与超限包体（`> 128 MiB`）均被确定性拦截。
- **隔离沙箱安装与冷启动冒烟门禁（`check_r7_wheel_smoke.py`）**：在全环境变量隔离的临时目录内完成全新虚拟环境安装、`0` 标准输出污染校验、冷启动延迟基准测试（POSIX `< 25 ms` / Windows `< 50 ms`）、真实 MCP stdio 握手检索，以及端到端双槽位升级、损坏候选拒收与回滚测试。

```bash
# 运行发布消费端契约门禁与隔离沙箱 Wheel 冒烟门禁
python3 scripts/release/check_r3_consumer.py --release-dir /tmp/mindie-release-v0.2.0
python3 scripts/release/check_r7_wheel_smoke.py \
  --wheel /tmp/mindie-release-v0.2.0/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl

# 按目标平台配置集运行跨平台宿主兼容沙箱验证（零宿主真实配置写入）
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel /tmp/mindie-release-v0.2.0/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl \
  --json
```

### 2. 静态架构、双语文档与开源安全红队门禁

```bash
# 一键综合预检门禁（含语法编译、LF 行尾、许可证头、双语 H2 对齐、文档链接、资产哈希与分层隔离）
python3 scripts/ci/pre_gate_check.py

# 核心专项静态门禁与开源发布红队扫描（零私网 IP、零本地路径、零凭据泄露、CANN 许可证防火墙）
python3 scripts/ci/check_docs_and_agents.py && python3 scripts/ci/check_lf_eol.py
python3 scripts/ci/check_monorepo_isolation.py && python3 scripts/ci/check_enterprise_net_invariants.py
python3 scripts/ci/check_oss_release_redteam.py
python3 scripts/ci/sim/check_arch_governance.py

# 代码风格、零依赖 JS 宿主库测试与四级分层单元测试
ruff check mindie_agent tests scripts
node --test packages/mindie-host-js/test.mjs
pytest -q -m "not live_npu and not live_host"
```

> **四级测试标记（`pyproject.toml`）**：`tier0`（`< 5 s` 纯内存单测与黄金夹具）、`tier1`（`< 15 s` 本地进程/SQLite/文件系统集成测试）、`live_npu`（`< 25 s` 实机昇腾 A2/A3/A5 硬件验证）、`live_host`（`< 90 s` 实机 9 端宿主 CLI 冒烟验证）。

---

## 开源许可证、CLA 签名与社区协作规范

- **开源许可证**：本项目基于 [MulanPSL-2.0](../LICENSE) 宽松开源许可证发布，第三方开源组件声明详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。所有源码与脚本文件均由 `check_license_headers.py` 强制核验标准版权头。
- **CLA 签名与洁净提交**：每一笔 Git Commit 必须使用已签署昇腾社区 CLA 的作者邮箱，保持纯 Unix LF 行尾，显式按路径暂存文件（`git add <paths>`），严禁提交 `uv.lock` 或临时调试文件。
- **个人 Fork Pull Request 流程**：上游官方仓库（`https://gitcode.com/Ascend/MindIE-Agent`）默认禁用直接推送（`DISABLED_NO_PUSH_TO_ASCEND_ORG`）。请在个人 Fork 仓库的独立特性分支（`feat/*`、`fix/*`、`docs/*`）上完成开发与门禁自检后提交 Pull Request，详细协作流程请参阅[贡献者指南](../CONTRIBUTING.md)。
