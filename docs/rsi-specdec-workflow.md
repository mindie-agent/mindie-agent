# 外部 RSI 投机解码调优 Workflow 入口

## 定位

投机解码(speculative decoding)RSI 调优工作流以**外部发行包**形式提供:

- 实现仓库:[`Orla-see/mindie-rsi-specdec`](https://github.com/Orla-see/mindie-rsi-specdec)(`v0.1.0`,独立版本、独立发布、独立回滚)
- harness 侧接线:组件 `rsi_plan` / `rsi_autotune` 经 `STANDARD_COMPONENT_COMMANDS` 注册分发(与 `sim → mindie-sim` 同模式),见 mindie-agent/harness#17;底座账本与进程监管零改动
- 宿主接线:`mindie-agent-codex` PR #129(skill 契约与依赖 pin)

## 分工与边界

- 公共底座(RSI 账本/循环状态机、`run_owned` 进程监督)留在 `mindie-harness`,以依赖方式复用,零跨仓复制
- 证据分级:解析仿真(如 `mindie-sim`)仅用于候选排序预过滤;**晋升只认真实测量的 correctness + 配对性能门禁**
- 仿真器故障时候选保持 `pending`,不因基础设施故障淘汰候选
- DFlash2 草稿权重别名归一化为 vLLM Ascend 运行时方法 `dflash`

## 验收状态

实现仓库随附 50 例测试(与迁移前 harness 分支逐一对应,全部通过);harness 注册分支 tier0 20 passed / 3 skipped。本文档仅为入口说明,**不构成对最新发布组合的重新验收**;实测证据以实现仓库与其引用的实验记录为准。
