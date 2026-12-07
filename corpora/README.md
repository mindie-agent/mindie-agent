# MindIE-Agent 昇腾分级工程知识语料库

**简体中文** · [English](./README.en.md) · [文档中心](../docs/README.md) · [返回项目首页](../README.md)

`corpora/` 收录了 **MindIE-Agent** 内置的统一昇腾 AI 基础设施工程知识语料库（Schema `mindie-corpus/3`，版本 `0.2.0`，木兰宽松许可证 `MulanPSL-2.0`）。它把散落在源码提交、排障单与性能调优实验中的真实昇腾经验，提炼为 **535 个带明确适用前提的四级工程知识单元**与 **117 份结构化实证记录**，让 AI 编程助手在回答昇腾问题时有据可查、不再用 CUDA 经验盲猜。

---

## 🎓 什么是四级工程知识单元？

为了避免把底层硬件铁律与特定场景的调优技巧混为一谈，本语料库（`mindie-graded-unit/1`）按**稳定性、继承关系与适用边界**将全部 **535 个知识单元**划分为四个清晰层级：

| 知识层级 | 单元类别 (`category`) | 数量 | 核心定位与 AI 助手使用规则 |
| --- | :---: | :---: | --- |
| **1. 硬件与软件公理契约（`L1`）** | `axiom` / `measurement` | **66** | 昇腾芯片架构参数（`Ascend 910B (A2)` / `910C (A3)` / `950DT (A5)`）、Unified Buffer 字节对齐硬约束、CANN 算子 ABI 契约与复现实测基准。作为上层单元的必读前置约束自动继承 |
| **2. 标准排障规程（`L2`）** | `sop` | **322** | 绑定明确 CANN 版本、框架与报错特征的标准化排障步骤、环境配置手册与精度/编译修复方案；条件不满足时绝不盲目套用 |
| **3. 端到端研发工作流（`L3`）** | `workflow` | **115** | 跨多阶段的完整工程剧本（如新模型 0-day 适配上线、多机通信拓扑压测、性能瓶颈闭环定位与校准） |
| **4. 实证代码与配置调优模式（`L4`）** | `mutator` | **32** | 附带实测加速证据与适用工况的算子融合、图改写、投机解码及并行配置模式，同时记录已证伪的负向尝试（`rejected_history`），防止 Agent 重复踩坑 |

每个知识单元都在 YAML Frontmatter 中声明了结构化适用条件（`conditions`：芯片型号、CANN 版本、工作负载）、前置继承链（`inherits_from`）以及源码提交或实验溯源（`provenance`）。完整概念定义详见 **[官方中英术语参考](../docs/glossary.md)**。

---

## 🗺️ 九大昇腾技术领域分布（535 单元）

语料库覆盖昇腾大模型推理、多模态生成、底层算子与分布式系统的全链路工程场景：

| 领域目录 (`nodes/<domain>/`) | 单元数 | 覆盖范围与代表主题 |
| --- | :---: | --- |
| **`operators/`** | **134** | **昇腾算子开发与优化**：`AscendC`、`Triton-Ascend`、`TileLang`、`PyPTO`、`Catlass`、FlashAttention/MLA、Matmul/MoE 融合算子与跨代芯片访存对齐约束 |
| **`infer-core/`** | **105** | **推理引擎核心与模型加速**：26 个主流模型家族优化配方、多模态 DiT 稀疏注意力与缓存加速模块、量化策略与精度诊断规程 |
| **`vllm-ascend/`** | **101** | **`vLLM-Ascend` 与全模态推理**：新模型 0-day 接入、Prefill-Decode（`PD`）分离、MoE 专家并行（`EP`/`MC2`）、投机解码与 `ACLGraph` 图捕获调优 |
| **`infer-observability/`** | **41** | **性能剖析、诊断与门禁验证**：`msprof` 原地性能拆解、CANN/`plog` 故障分诊、显存归因、Roofline 机理校验与配对 A/B 性能/精度门禁 |
| **`infer-distributed/`** | **40** | **分布式推理与集合通信**：`HCCL` 超时与死锁排障、`HCCS`/`RoCE` 拓扑、`SHMEM`、Mooncake/Yuanrong 传输、多机混合并行与功耗降频治理 |
| **`infer-ops-compat/`** | **34** | **图编译、算子注册与生态迁移**：`TorchAir`/`ACLGraph` 图捕获、`torch_npu` 自定义算子注册、Inductor 图融合 Pass 与 CUDA 至昇腾迁移指南 |
| **`agent-engineering/`** | **32** | **AI 代理协同工程与质量治理**：多 Agent 远端 NPU 租约协同、科学实验防停滞循环、自动 Git Bisect、语料质量门禁与双层隐私脱敏规范 |
| **`mindie-sd/`** | **24** | **`MindIE-SD` 多模态扩散生成**：块稀疏注意力、跨步缓存加速、时步感知动态量化与 Ulysses/Ring/CFG 混合并行 |
| **`xllm/`** | **24** | **`xLLM` 原生推理全栈**：C++ 原生模型注册、`xTensor` 2 MB 虚拟内存物理页池、分段 `ACLGraph`、自定义算子与分离式路由 |

---

## 📂 目录结构与数据契约

```text
corpora/
├── corpus-manifest.json                  # 语料库顶层清单 (schema: mindie-corpus/3)
├── LICENSE                               # 木兰宽松许可证 第2版 (MulanPSL-2.0)
├── nodes/<domain>/<topic>/unit-*.md      # 535 个结构化四级工程知识单元
├── evidence/<domain>/*.json              # 117 份源码级与实机实验溯源证据记录
├── vocab/                                # 中英技术同义词 (cjk_en_aliases.yaml) 与昇腾复合词表
├── docs/migration-disambiguation-map.json # 跨仓合并时的历史单元 ID 消歧映射表
└── scripts/publication_check.py          # 零信任流式发布合规、Schema 与防泄漏校验器
```

---

## 🔍 如何检索与使用（MCP 与 CLI）

### 1. 在 AI 编程助手中自动按需检索（MCP）

8 款受支持的 AI 编程客户端默认挂载 `kb_query` 与 `kb_explain` 两个零前置绑定 MCP 工具：
- **先轻量导航（`kb_query`）**：默认 `navigation_only=true`，亚毫秒级返回匹配的候选单元卡片与前置依赖引用，支持 `known_refs` 会话内去重与 `token_budget` 预算控制。
- **再按需精读（`kb_explain`）**：仅拉取选中 `refs` 的正文与必读硬件/软件公理契约闭包，绝不把无关语料塞入上下文。

### 2. 在开发者终端中直接查询（CLI）

```bash
# 按关键词与硬件条件检索导航卡片
mindie kb query "ACLGraph capture dynamic shape" --node-prefix vllm-ascend --json

# 按单元 ID 精读完整正文与前置公理契约
mindie kb explain unit-cann-recipes-module-blockwise-sparse-cache-and-ulysses-sp --json

# 只读检查本地知识索引与语料健康状态（0 磁盘写入）
mindie kb doctor --json
```

> 在离线或源码直连场景下，也可设置环境变量 `MINDIE_KB_FEEDS_ROOT=/path/to/corpora` 直接只读挂载本目录，无需预先执行同步。详见 **[CLI 与 MCP 完整参考手册](../docs/cli-and-mcp.md)**。

---

## 🌱 本地经验蒸馏与社区共建

MindIE-Agent 将公共语料（`feeds/`）与个人/团队私有沉淀（`local/`）严格物理隔离——执行 `mindie kb sync` 更新公共语料时，绝不会覆盖你在本地蒸馏的私有经验：

1. **沉淀到本地知识库（`local-only` 默认可用，零外网上传）**：
   ```bash
   mindie kb distill \
     --title "vLLM-Ascend A3 双 Die EP 通信超时排查" \
     --observation "16 卡推理偶现 EI0006 集合通信等待超时" \
     --root-cause "跨节点 RoCE 网卡环境变量未对齐导致慢链路阻塞" \
     --fix "统一容器内 HCCL_SOCKET_IFNAME 与超时阈值并通过多轮回归验证" \
     --domain infer-distributed/hccl \
     --error-code EI0006 \
     --json
   ```
2. **静态质量与双层隐私脱敏门禁（提交 PR 前必跑）**：
   ```bash
   # 校验 YAML Schema、继承有向无环图、重复项与版本号递增
   mindie kb lint --json

   # 扫描敏感凭据、内网地址与个人路径，并运行发布级合规检查
   mindie kb redact --json
   mindie kb publication-check --json
   ```

若希望将经过真机验证的通用昇腾经验回馈开源社区，请参阅 **[开源参与贡献指南](../CONTRIBUTING.md)** 与 **[隐私模式与安全架构](../docs/privacy-and-security.md)**。
