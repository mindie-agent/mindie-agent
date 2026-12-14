# 隐私保护与安全架构指南

**简体中文** | [English](./privacy-and-security.en.md) · [文档中心](./README.md) · [系统架构](./architecture.md) · [安装与升级](./install-and-update.md) · [企业内网与离线部署](./install/enterprise-network.md) · [术语表](./glossary.md)

> [!TIP]
> **本地优先、默认零外发、全链路拒绝静默降级**：MindIE-Agent 默认工作在最严格的 `local-only` 模式下——不强制登录任何账号、不向公网发送任何遥测或代码片段、不在后台驻留任何守护进程。即便你主动开启社区共建，每一份外发数据也必须通过**授权目录核验 + 双层敏感信息脱敏（含 `gitleaks >= 8.30.1` 硬门禁）**后才会发出。

---

## 五档隐私与共享授权治理（默认完全本地）

所有共享行为统一受 `$MINDIE_CONFIG_HOME/privacy.json`（由 `mindie sharing` 命令管理）约束，每次变更均采用文件锁原子写入并递增单调修订号 `choice_revision`：

| 隐私档位（`ConsentTier`） | 本地经验提炼<br/>（`kb distill`） | 脱敏故障上报<br/>（`diag report`） | 社区知识发布<br/>（`kb publish`） | 适用场景 |
| --- | --- | --- | --- | --- |
| **`local-only`** *(默认)* | 允许（仅存本地 `local/`） | **禁止** | **禁止** | 企业核心业务研发、物理隔离内网、零外发默认姿态 |
| `local-assist` | 允许（本地辅助整理） | **禁止** | **禁止** | 仅在本地工作站启用经验整理辅助，严禁任何公网外发 |
| `diag-only` | 允许 | **允许**（需显式触发） | **禁止** | 仅允许在显式执行 `mindie diag report` 时上报脱敏组件故障 |
| `contribute-kb` | 允许 | **禁止** | **允许**（需显式触发） | 参与开源昇腾工程知识库共建 PR，不上报运行诊断 |
| `contribute-all` | 允许 | **允许**（需显式触发） | **允许**（需显式触发） | 完整参与开源社区知识贡献与脱敏问题反馈 |

### 故障安全（Fail-Closed）与目录白名单控制

- **损坏即锁死外发**：若 `privacy.json` 被手动改坏或不可读，权限求值器立即返回 `unavailable` 状态并**阻断一切外发操作**，同时绝不擅自覆盖原文件或清空待发队列。
- **项目根目录白名单（`project_roots`）**：使用 `--project-root` 或 `sharing allow-root` 将外发授权限定在已存在的绝对目录内。权限检查会解析项目路径，并与固定的项目根目录比较。通过 `sharing set` 选择外发档位时，须已有显式授权范围、指定项目根目录，或通过 `--clear-roots` 选择全局授权。

```bash
# 查看当前隐私授权档位及特定项目目录的权限判定（只读零写入）
mindie sharing status --project "$PWD" --json

# 仅对指定开源目录开启知识库共建授权
mindie sharing set contribute-kb --allow-root ~/workspace/vllm-ascend

# 随时一键撤回全部外发授权，立即切回 local-only 并清空授权目录列表
mindie sharing revoke
```

---

## 双层秘密与敏感信息脱敏防线

所有本地日志落盘与外发共享统一经过 `mindie_agent/core/redact.py` 双层脱敏引擎处理：

| 防线层级 | 核心入口 | 防护范围与安全保证 |
| --- | --- | --- |
| **第一层：内存实时脱敏** | `redact_local` | 纯标准库零 I/O 扫描器：识别跨分块多行 PEM 私钥流、JWT 令牌（替换为 `[REDACTED:JWT]`）、URL 内嵌凭据、SSH 公私钥、`sshpass` 参数、四段式私有 IPv4 地址、主流云厂商密钥，以及中文敏感标记（`密码`、`口令`、`密钥`、`秘钥`）；自动豁免 RFC 5737 文档示例网段（`192.0.2.0/24` 等）与环回地址。 |
| **第二层：外发硬门禁** | `redact_outbound` | **严格拒绝静默降级**：在完成第一层脱敏后，继续在受控超时与临时隔离目录中调用 `gitleaks >= 8.30.1` 深度扫描。若未安装 `gitleaks`、版本低于 `8.30.1`、扫描超时或命中任何疑似凭据，立即置 `blocked=True` 阻断外发，**绝不退回仅靠正则放行**。 |

开发者在提交代码或语料前，可随时对任意仓库执行只读脱敏自检：

```bash
mindie kb redact --check --repo-root . --json
```

---

## 远端 SSH 破坏性命令拦截与凭据隔离

缺少默认目标或未注册主机缺少端口时，远端工具在发送前返回错误。请确认已获授权的目标，勿根据芯片型号猜测机器名或端口。

Linux 连接池负责管理复用的工作进程，保留父进程退出时的清理机制。通信中断时不会自动重放已经发出的操作。

### 1. 发送前高危 Shell 命令词法门禁

在任何远端命令通过 SSH 发出前，`mindie_agent/remote/command_policy.py` 会通过单遍 `O(N)` 内存词法切分器（限制 Shell 嵌套深度、零正则回溯风险、对不透明管道脚本默认拦截）在 `< 0.2 ms` 内拦截四类破坏性操作：

1. **NPU 硬件复位**（`npu_reset`，如 `npu-smi set -t reset`）；
2. **宿主机关机与重启**（`shutdown`、`reboot`）；
3. **磁盘格式化与裸设备覆写**（`mkfs*`、分区擦除工具、向 `/dev/*` 重定向写入）；
4. **受保护系统根目录删除**（针对 `/` 或 `/bin`、`/boot`、`/dev`、`/etc`、`/home`、`/lib*`、`/opt`、`/proc`、`/root`、`/run`、`/sbin`、`/srv`、`/sys`、`/usr`、`/var` 及其通配展开如 `rm -rf /etc/*` 的删除操作）。

常规只读排查与安全临时目录操作不受影响；确需执行受控高危运维动作时，必须由操作者显式传入 `confirm=True` 或设置 `REMOTE_DEV_CONFIRM_DANGEROUS=1`。

### 2. 零明文口令、产物防穿越与路径沙盒隔离

- **MCP 协议层拒收口令与越权控制键**：MCP 网关在参数解析阶段直接拒收 `password`、`ssh_password` 以及 `dangerouslyDisableSandbox`、`sandbox_permissions` 等宿主沙箱绕过字段，杜绝密码进入大模型对话上下文。
- **专用免密密钥管理**：SSH 首次配对仅通过终端交互隐藏输入（`mindie remote auth setup <target> --prompt`）或标准输入管道（`--password-stdin`）种入专用 `~/.mindie/ssh/id_ed25519` 公钥，后续全程免密通信。
- **容器目标**。CLI 和 MCP 在省略目标时优先使用进程中的 `MINDIE_TASK_TARGET`。无效的任务绑定会中止隐式请求。该变量用于选择默认目标，访问控制仍由主机和容器实施。命令和文件传输都使用解析后的容器 ID。同一次传输的清单与数据流绑定到同一个 ID。若容器被替换，先核对目标再重试。
- **Zip-Slip、符号链接与 Windows 11 NTFS 联接点阻断**：`remote/artifact_stream.py`（`artifact_pull` / `pull_files`）在请求前与线缆头校验两个阶段双向拒收 NUL 字节、反斜杠路径穿越、Windows 盘符前缀、前导斜杠、`..` 路径段、符号链接以及 **Windows 11 NTFS 联接点（Junction）**，确保目标文件严格落盘于 `dest_base.resolve()` 内；`remote/ops_patch.py` 在本地补丁沙盒内强制执行 `realpath` 祖先目录包含检查。
- **更新通道 URL 凭据剥离与协议白名单**：`install/channel.py` 在持久化 `update-state.json` 及回读历史记录时自动剥离 `--channel-url` 中的 Basic Auth 用户信息并脱敏敏感查询参数（如 `token` / `access_token`）；`core/net.py` 严格限定环回与出站 HTTP 打开器仅放行 `http`/`https` 协议，彻底阻断 `file://`、`data:` 与 `ftp://` 本地读取或 SSRF 通道。

---

## 零反序列化安全调试胶囊（Safe Capsule v2）

传统的 Python / PyTorch 现场转储依赖 `pickle` 或 `torch.save`，加载不可信归档时极易触发任意代码执行漏洞。MindIE-Agent 调试器采用纯标准库实现的 **零反序列化安全调试胶囊（Safe Capsule v2，`mindie-capsule/2`）**：

- **100% 禁用 Pickle**：全链路严禁导入或调用 `pickle`、`dill`、`cloudpickle`、`torch.save` 或 `torch.load`，且不对全局 `sys.setprofile` 或 `torch.distributed` 注入猴子补丁。
- **先验签后解析（`SHA256SUMS`）**：读取 `manifest.json` 或解压任何张量分块前，强制先校验全文件 `SHA256SUMS` 摘要，并通过防路径穿越与防符号链接逃逸的安全解压器解包。
- **Safetensors + 12 类白名单树编码**：张量存储块以 `U8` `safetensors` 流式压缩（`zstd` / `zlib`）并按块去重存储；非张量元数据仅允许通过严格的 12 类基础类型 JSON 白名单编解码，遇到越界对象立即报错终止。

---

## 写入即脱敏故障环与按需受控上报

MindIE-Agent 诊断子系统坚持**零后台守护进程、零定时任务、零隐式外网连接**：

- **`4 × 1 MiB` 写入即脱敏本地故障环**：每个组件最多循环使用 `4 × 1 MiB` 本地 JSONL 日志槽位（文件权限 `0600`，启用 `O_EXCL | O_NOFOLLOW` 防符号链接攻击，写完立即关闭文件描述符）。所有异常消息与 `dbg triage` 摘要在写入磁盘前已先完成 `redact_local` 内存脱敏。
- **按需打开的精简发件箱（`reporter.sqlite3`）**：仅在显式调用外发上报时才创建和打开 SQLite 发件箱；运行 `mindie doctor` 或 `mindie diag status` 时严格保持 **0 磁盘写入**。
- **先记账后发送与 7 天待发过期**：`mindie diag report`（单飞锁保护，单批最多 `8` 条，支持 `--provider gitcode|github` 与 `--dry-run`）在发起 HTTP 请求前先将记录标记为 `state='uncertain'`，网络中断后支持幂等对账防止重复建单；从未尝试发送的 `pending` 记录满 `7` 天自动过期清理。
- **有界离线诊断包与安全清理**：`mindie diag bundle` 导出严格不超过 `1 MiB` 的二次脱敏校验压缩包供内网人工流转；`mindie diag prune` 通过四步文件锁与进程存活核验安全回收历史日志。

---

## 存储完整性与控制面零设备污染保障

- **SQLite WAL 与 WSL2 跨盘防损保护**：所有本地状态库统一经由单一入口配置 `WAL` 日志模式与 `busy_timeout=5000`（已处于 WAL 模式时跳过冗余写锁并重试 `SQLITE_BUSY`/`SQLITE_LOCKED`）。在 WSL2 环境下，若目标路径位于 `/mnt/c` 等 9p/DrvFS 挂载盘，系统直接拒绝写入并返回 `DRVFS_UNSUPPORTED`（退出码 `10`），绝不静默降级为易损锁模式（验证流程参见[多平台与实机端到端巡检验证](./verification.md)）。
- **只读 `profiler sql` 守卫与安全符号链接锚定**：`mindie profiler sql` 强制使用只读连接（`mode=ro` + `PRAGMA query_only=ON`），仅允许单条 `SELECT` / `WITH` / `EXPLAIN` / `VALUES` 语句（超出上限直接报错，绝不静默截断）；`profiler/sources/atomic_io.py` 以无跟随（`O_NOFOLLOW`）与 inode 校验读写产物，在安全锚定已验证的 macOS 系统符号链接（`/var`、`/tmp`、`/etc` -> `/private/*`）的同时阻断用户目录符号链接逃逸；全链路 CLI 与配置读取统一兼容 Windows UTF-8 BOM（`utf-8-sig`）与 CRLF。
- **控制面零设备上下文与损坏自愈耐受**：控制面任何模块均不导入 `torch` 或 `torch_npu`，也不初始化本机 NPU 上下文。模型权重预检（`mindie check checkpoint`）仅读取 `safetensors` 前 8 字节头部元数据，不加载任何模型权重张量；即使 `runtime/pointers.json` 损坏，`mindie doctor` 仍保持严格零磁盘写入并完整输出结构化失败项与其余体检结果。
