# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Clean-sheet CLI argument parser for the 9 canonical ``mindie sim`` commands.

[Role] Construct an ``argparse.ArgumentParser`` with unified orthogonal input
  flags (``--from-script`` or ``--model`` + ``--hardware`` + overrides) and
  unified output flags (``--format text|md|json``, ``--out``, ``--json``) for
  ``explain``, ``predict``, ``compare``, ``reconcile``, ``sweep``, ``catalog``,
  ``calibrate``, ``ceiling``, and ``formula-score``.
[Invariants] The ``SimCliArgs`` namespace passes strict type checks under
  ``sim-total-mypy.ini``. Parser construction performs zero I/O or model loads.
[Timeouts & Locks] Pure stdlib argparse construction; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from enum import StrEnum
from typing import Final, Literal

from mindie_agent.sim.schema.roofline import ROOFLINE_TIERS, STRICT_TIER, RooflineTier

_DEFAULT_OPPORTUNITY_TRIALS: Final[int] = 16


class SimCommand(StrEnum):
    EXPLAIN = "explain"
    PREDICT = "predict"
    COMPARE = "compare"
    RECONCILE = "reconcile"
    SWEEP = "sweep"
    CATALOG = "catalog"
    CALIBRATE = "calibrate"
    CEILING = "ceiling"
    FORMULA_SCORE = "formula-score"


SIM_SUBCOMMANDS: Final[tuple[str, ...]] = tuple(command.value for command in SimCommand)


class CliAdmissionTier(StrEnum):
    CERTIFIED = "certified_shipping"
    STRUCTURAL = "structural_probe"
    HYPOTHESIS = "counterfactual_hypothesis"


class StepPhase(StrEnum):
    DECODE = "decode"
    PREFILL = "prefill"
    VERIFY = "verify"
    DENOISE = "denoise"


class SolverMode(StrEnum):
    MODELING = "modeling"
    SIMULATION = "simulation"


class SweepMode(StrEnum):
    STEP = "step"
    SERVICE = "service"


class SweepRank(StrEnum):
    STEP_TIME = "step_time_ns"
    TPOT = "tpot_ms"
    THROUGHPUT = "throughput_tokens_per_s"


class OutputFormat(StrEnum):
    TEXT = "text"
    MARKDOWN = "md"
    JSON = "json"


class _SpSelection(StrEnum):
    AUTO = "auto"


def _auto_sp(value: str) -> None:
    _SpSelection(value)
    return None


class SimCliArgs(argparse.Namespace):
    """Typed argparse namespace declaring every ``mindie sim`` CLI option."""

    command: SimCommand | Literal[""] = ""
    # Unified input selectors
    from_script: str | None = None
    model: str | None = None
    hardware: str | None = None
    num_devices: int | None = None
    ranks_per_node: int | None = None
    topology_preset: str | None = None
    superpod_size: int | None = None
    # Parallel group
    tp: int | None = None
    dp: int | None = None
    ep: int | None = None
    pp: int | None = None
    pcp: int | None = None
    dcp: int | None = None
    sp: bool | None = None
    shared_expert_dp: bool | None = None
    # RuntimeEnv group
    stack: str | None = None
    stack_pin: str | None = None
    cann_version: str | None = None
    hccl_op_expansion_mode: str | None = None
    task_queue_level: int | None = None
    # Optimization group
    quant: str | None = None
    kv_cache_dtype: str | None = None
    indexer_kv_dtype: str | None = None
    graph_capture: str | None = None
    torch_compile: bool | None = None
    npugraph_ex: bool | None = None
    flashcomm1: bool | None = None
    fused_mc2: int | None = None
    prefill_mc2: bool | None = None
    force_eplb: bool | None = None
    mlapo: bool | None = None
    multistream_shared_expert: bool | None = None
    moe_comm_mode: str | None = None
    # Speculation group
    spec_method: str | None = None
    draft_model: str | None = None
    proposal_tokens: int | None = None
    acceptance_length: float | None = None
    recover_ssm: bool | None = None
    # Workload group
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    concurrency: int | None = None
    prefix_tokens: int | None = None
    block_size: int | None = None
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    role: str | None = None
    ttft_slo_ms: float | None = None
    tpot_slo_ms: float | None = None
    # Expert & admission
    layers: int | None = None
    n_routed_experts: int | None = None
    num_experts_per_tok: int | None = None
    admission_tier: CliAdmissionTier | None = None
    overrides: list[str]
    # Dynamic step controls
    phase: StepPhase = StepPhase.DECODE
    bs: int | None = None
    ctx: int | None = None
    prompt_len: int | None = None
    prefix_len: int | None = None
    draft_tokens: int | None = None
    denoise_steps: int | None = None
    kv_pool_num_blocks: int | None = None
    # Predict mode
    step: bool = False
    service: bool = False

    @property
    def service_workload(self) -> bool:
        return (self.command is SimCommand.SWEEP and self.mode is SweepMode.SERVICE) or (
            self.command is SimCommand.PREDICT and self.service
        )

    # Explain options
    spec_field: str | None = None
    kernel_id: str | None = None
    bottleneck: str | None = None
    against_trace: str | None = None
    opportunities: bool = False
    max_trials: int = _DEFAULT_OPPORTUNITY_TRIALS
    jobs: str = "auto"
    # Compare options
    arms: list[str]
    combines: list[str]
    interventions: str | None = None
    target_reduction_pct: float = 10.0
    # Reconcile options
    trace: str | None = None
    case: str | None = None
    capture: str | None = None
    kernel_csv: str | None = None
    scope: str = "model"
    dvfs_mode: str = "scalar_callback"
    no_scorecard: bool = False
    fit_capture: list[str]
    tokens: int = 1
    sequences: int = 1
    # Sweep options
    tp_grid: str | None = None
    dp_grid: str | None = None
    ep_grid: str | None = None
    pp_grid: str | None = None
    batch_grid: str | None = None
    quant_grid: str | None = None
    graph_capture_grid: str | None = None
    override_grids: list[str]
    mode: SweepMode = SweepMode.STEP
    rank_by: SweepRank = SweepRank.STEP_TIME
    budget_s: float | None = None
    allow_slow_local: bool = False
    # Catalog options
    name: str | None = None
    models: bool = False
    hardware_list: bool = False
    presets: bool = False
    quant_list: bool = False
    search: str | None = None
    # Calibrate options
    sku: str | None = None
    bundle: str | None = None
    fit_captures: list[str]
    campaign_id: str = "cli_calibration"
    # Ceiling options
    skus: str | None = None
    deployment_mode: str = "colocated"
    devices_grid: str | None = None
    contexts: str | None = None
    ttft_grid: str | None = None
    tpot_grid: str | None = None
    solve_mode: SolverMode = SolverMode.MODELING
    calibration_bundle: str | None = None
    no_auto_calibration: bool = False
    allow_cross_sku_overlay: bool = False
    agent_brief_out: str | None = None
    # Formula scoring uses a bounded JSON input independent of model resolution.
    formula_json: str = ""
    measured_us: float | Literal["unmeasured"] = "unmeasured"
    tier: RooflineTier = STRICT_TIER
    # Shared output & protocol options
    output_format: OutputFormat = OutputFormat.TEXT
    out: str | None = None
    as_json: bool = False
    stdout_only: bool = False
    schema: bool = False

    def __init__(self) -> None:
        super().__init__()
        self.overrides = []
        self.override_grids = []
        self.arms = []
        self.combines = []
        self.fit_capture = []
        self.fit_captures = []


def _add_output_args(sub: argparse.ArgumentParser) -> None:
    group = sub.add_argument_group("output")
    group.add_argument(
        "--format",
        dest="output_format",
        type=OutputFormat,
        choices=OutputFormat,
        default=OutputFormat.TEXT,
        help="Render output as one-screen text, Markdown, or JSON (default: text).",
    )
    group.add_argument(
        "--out",
        "--output",
        dest="out",
        default=None,
        help="Write rendered output atomically to a file path.",
    )
    group.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        default=False,
        help="Emit canonical mindie.result/1 JSON envelope on stdout.",
    )
    group.add_argument(
        "--stdout-only",
        dest="stdout_only",
        action="store_true",
        default=False,
        help="Suppress artifact/spill writes and emit strictly on stdout.",
    )
    group.add_argument(
        "--schema",
        dest="schema",
        action="store_true",
        default=False,
        help="Emit unified mindie-cli-schema/1 JSON and exit.",
    )


def _add_scenario_core_args(inp: argparse._ArgumentGroup) -> None:
    inp.add_argument("--from-script", dest="from_script", default=None, help="Zero-execution launch script path (or '-' for stdin).")
    inp.add_argument("--model", dest="model", default=None, help="Catalog model ID or local HuggingFace config directory.")
    inp.add_argument("--hardware", "--sku", dest="hardware", default=None, help="Target Ascend SKU or alias (e.g. a3, a5, Ascend910_9362).")
    inp.add_argument("--num-devices", dest="num_devices", type=int, default=None, help="Total Ascend device count.")
    inp.add_argument("--ranks-per-node", dest="ranks_per_node", type=int, default=None, help="Ranks per node.")
    inp.add_argument("--topology-preset", dest="topology_preset", default=None, help="Cluster interconnect topology preset.")


def _add_quant_and_stack_args(opt: argparse._ArgumentGroup) -> None:
    opt.add_argument("--stack", default=None, help="Serving stack profile identifier.")
    opt.add_argument("--quant", default=None, help="Quantization recipe (bf16|w8a8|w8a8_dynamic|w4a8|mxfp8|mxfp4|fp8).")
    opt.add_argument("--kv-cache-dtype", dest="kv_cache_dtype", default=None, help="KV cache dtype.")
    opt.add_argument("--indexer-kv-dtype", dest="indexer_kv_dtype", default=None, help="DSA indexer KV dtype.")


def _add_slo_args(wl: argparse._ArgumentGroup) -> None:
    wl.add_argument("--ttft-slo-ms", "--ttft-sla-ms", dest="ttft_slo_ms", type=float, default=None, help="TTFT SLO ceiling in ms.")
    wl.add_argument("--tpot-slo-ms", "--tpot-sla-ms", dest="tpot_slo_ms", type=float, default=None, help="TPOT SLO ceiling in ms.")


def _add_ceiling_input_args(sub: argparse.ArgumentParser) -> None:
    inp = sub.add_argument_group("scenario input")
    _add_scenario_core_args(inp)
    _add_quant_and_stack_args(inp)

    wl = sub.add_argument_group("workload & admission")
    wl.add_argument("--prompt-tokens", dest="prompt_tokens", type=int, default=None, help="Fallback prompt token count.")
    wl.add_argument("--output-tokens", dest="output_tokens", type=int, default=None, help="Fallback output token count.")
    wl.add_argument("--max-num-seqs", dest="max_num_seqs", type=int, default=None, help="Maximum concurrent sequences per DP group.")
    _add_slo_args(wl)
    wl.add_argument("--layers", type=int, default=None, help="Expert override: layer count (requires non-certified tier).")
    wl.add_argument(
        "--admission-tier",
        dest="admission_tier",
        type=CliAdmissionTier, choices=CliAdmissionTier,
        default=None,
        help="Explicit admission tier.",
    )


def _add_spec_args(sub: argparse.ArgumentParser, *, sweep: bool = False) -> None:
    inp = sub.add_argument_group("scenario input")
    _add_scenario_core_args(inp)
    inp.add_argument("--superpod-size", dest="superpod_size", type=int, default=None, help="Superpod die count.")

    par = sub.add_argument_group("parallel overrides")
    par.add_argument("--tp", type=int, default=None, help="Tensor parallel degree.")
    par.add_argument("--dp", type=int, default=None, help="Data parallel degree.")
    par.add_argument("--ep", type=int, default=None, help="Expert parallel degree.")
    par.add_argument("--pp", type=int, default=None, help="Pipeline parallel degree.")
    par.add_argument("--pcp", type=int, default=None, help="Prefill context parallel degree.")
    par.add_argument("--dcp", type=int, default=None, help="Decode context parallel degree.")
    if sweep:
        par.add_argument("--sp", nargs="?", const=True, default=None, type=_auto_sp, metavar="auto",
                         help="Enable sequence parallelism, or let the resolver decide with --sp auto.")
        par.add_argument("--no-sp", action="store_false", dest="sp", default=None)
    else:
        par.add_argument("--sp", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable sequence parallelism.")
    par.add_argument(
        "--shared-expert-dp",
        dest="shared_expert_dp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable shared-expert data parallelism.",
    )

    opt = sub.add_argument_group("runtime & optimization overrides")
    opt.add_argument("--stack", default=None, help="Serving stack profile identifier.")
    opt.add_argument("--stack-pin", dest="stack_pin", default=None, help="Pinned serving stack release.")
    opt.add_argument("--cann-version", dest="cann_version", default=None, help="CANN release version (e.g. 9.3).")
    opt.add_argument("--hccl-op-expansion-mode", dest="hccl_op_expansion_mode", default=None, help="HCCL op expansion mode (aiv|aicpu|host).")
    opt.add_argument("--task-queue-level", dest="task_queue_level", type=int, default=None, help="TASK_QUEUE_ENABLE level (0|1|2).")
    opt.add_argument("--quant", default=None, help="Quantization recipe (bf16|w8a8|w8a8_dynamic|w4a8|mxfp8|mxfp4|fp8).")
    opt.add_argument("--kv-cache-dtype", dest="kv_cache_dtype", default=None, help="KV cache dtype.")
    opt.add_argument("--indexer-kv-dtype", dest="indexer_kv_dtype", default=None, help="DSA indexer KV dtype.")
    opt.add_argument("--graph-capture", dest="graph_capture", default=None, help="Graph capture mode (eager|piecewise|full|decode_only_graph_capture|full_and_piecewise).")
    opt.add_argument("--torch-compile", dest="torch_compile", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable torch.compile.")
    opt.add_argument("--npugraph-ex", dest="npugraph_ex", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable npugraph_ex.")
    opt.add_argument("--flashcomm1", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable FlashComm1.")
    opt.add_argument("--fused-mc2", dest="fused_mc2", type=int, default=None, help="Fused MC2 level (0|1|2|3).")
    opt.add_argument("--prefill-mc2", dest="prefill_mc2", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable prefill MC2.")
    opt.add_argument("--force-eplb", dest="force_eplb", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable force EPLB.")
    opt.add_argument("--mlapo", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable MLAPO.")
    opt.add_argument(
        "--multistream-shared-expert",
        dest="multistream_shared_expert",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable multistream shared-expert overlap.",
    )
    opt.add_argument("--moe-comm-mode", dest="moe_comm_mode", default=None, help="MoE communication mode (auto|allgather|alltoall|mc2).")

    spec_wl = sub.add_argument_group("speculation, workload & expert overrides")
    spec_wl.add_argument("--spec-method", dest="spec_method", default=None, help="Speculation method (none|mtp|eagle|eagle3|dflash|dflash2|dspark).")
    spec_wl.add_argument("--draft-model", dest="draft_model", default=None, help="Draft model ID/path.")
    spec_wl.add_argument("--proposal-tokens", dest="proposal_tokens", type=int, default=None, help="Speculative proposal token count.")
    spec_wl.add_argument("--acceptance-length", dest="acceptance_length", type=float, default=None, help="Expected speculative acceptance length.")
    spec_wl.add_argument("--recover-ssm", dest="recover_ssm", action=argparse.BooleanOptionalAction, default=None, help="Enable/disable SSM rollback recovery.")
    spec_wl.add_argument("--prompt-tokens", dest="prompt_tokens", type=int, default=None, help="Workload prompt length.")
    output_flags = ("--output-tokens", "--output-len") if sweep else ("--output-tokens",)
    spec_wl.add_argument(*output_flags, dest="output_tokens", type=int, default=None, help="Workload output length.")
    spec_wl.add_argument("--concurrency", "--batch", dest="concurrency", type=int, default=None, help="Serving concurrency / batch size.")
    spec_wl.add_argument("--prefix-tokens", dest="prefix_tokens", type=int, default=None, help="Cached prefix length.")
    spec_wl.add_argument("--block-size", dest="block_size", type=int, default=None, help="KV cache allocator block size.")
    spec_wl.add_argument("--max-model-len", dest="max_model_len", type=int, default=None, help="Maximum sequence length.")
    spec_wl.add_argument("--max-num-seqs", dest="max_num_seqs", type=int, default=None, help="Maximum concurrent sequences.")
    spec_wl.add_argument("--max-num-batched-tokens", dest="max_num_batched_tokens", type=int, default=None, help="Maximum batched tokens per step.")
    spec_wl.add_argument("--role", default=None, help="Serving role (colocated|prefill|decode|pd_prefill|pd_decode|pd_disaggregated).")
    _add_slo_args(spec_wl)
    spec_wl.add_argument("--layers", type=int, default=None, help="Expert override: layer count (requires non-certified tier).")
    spec_wl.add_argument("--n-routed-experts", dest="n_routed_experts", type=int, default=None, help="Expert override: routed expert count.")
    spec_wl.add_argument("--num-experts-per-tok", dest="num_experts_per_tok", type=int, default=None, help="Expert override: active top-k experts.")
    spec_wl.add_argument(
        "--admission-tier",
        dest="admission_tier",
        type=CliAdmissionTier, choices=CliAdmissionTier,
        default=None,
        help="Explicit admission tier.",
    )
    spec_wl.add_argument(
        "--override",
        dest="overrides",
        action="append",
        default=argparse.SUPPRESS,
        help="Dotted canonical spec override KEY=VALUE (repeatable; validates canonical names).",
    )


def _add_step_args(sub: argparse.ArgumentParser) -> None:
    step = sub.add_argument_group("step workload")
    step.add_argument("--phase", type=StepPhase, choices=StepPhase, default=StepPhase.DECODE, help="Step execution phase.")
    step.add_argument("--bs", type=int, default=None, help="Step batch size override.")
    step.add_argument("--ctx", "--context", dest="ctx", type=int, default=None, help="KV context length for decode/verify.")
    step.add_argument("--prompt-len", dest="prompt_len", type=int, default=None, help="Prompt length for prefill step.")
    step.add_argument("--prefix-len", dest="prefix_len", type=int, default=None, help="Cached prefix length. Service requests share complete prefix pages within a replica.")
    step.add_argument("--draft-tokens", dest="draft_tokens", type=int, default=None, help="Draft proposal tokens for verify step.")
    step.add_argument("--denoise-steps", dest="denoise_steps", type=int, default=None, help="Denoise step count for diffusion.")
    step.add_argument("--kv-pool-num-blocks", dest="kv_pool_num_blocks", type=int, default=None, help="Override physical KV pool block count.")


def _add_scenario_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # 1. explain
    p_explain = subparsers.add_parser(
        "explain",
        help="Explain causal Spec -> Policy -> Op -> Kernel -> Bottleneck attribution (supports --against-trace).",
        allow_abbrev=False,
    )
    _add_spec_args(p_explain)
    _add_step_args(p_explain)
    eg = p_explain.add_argument_group("causal explanation")
    eg.add_argument("--spec-field", dest="spec_field", default=None, help="Forward impact trace from a Spec field (e.g. opt.fused_mc2).")
    eg.add_argument("--kernel-id", dest="kernel_id", default=None, help="Backward root-cause trace from a physical kernel ID.")
    eg.add_argument("--bottleneck", dest="bottleneck", default=None, help="Backward root-cause trace from a bottleneck resource.")
    eg.add_argument("--against-trace", dest="against_trace", default=None, help="Compare ordered kernels against observed trace CSV/JSON.")
    eg.add_argument(
        "--opportunities",
        dest="opportunities",
        action="store_true",
        default=False,
        help="Run physical lower-bound, Ascend pipe attribution, and MegaKernel/optimization opportunity analysis.",
    )
    eg.add_argument(
        "--max-trials",
        dest="max_trials",
        type=int,
        default=_DEFAULT_OPPORTUNITY_TRIALS,
        help="Maximum counterfactual replay trials for --opportunities discovery.",
    )
    eg.add_argument(
        "--jobs",
        dest="jobs",
        default="auto",
        help="Parallel worker count for --opportunities replays ('auto' or positive integer).",
    )
    _add_output_args(p_explain)

    # 2. predict
    p_predict = subparsers.add_parser(
        "predict",
        help="Predict single-step latency/bottlenecks (--step) or serving KPIs (--service).",
        allow_abbrev=False,
    )
    _add_spec_args(p_predict)
    _add_step_args(p_predict)
    mode_grp = p_predict.add_mutually_exclusive_group()
    mode_grp.add_argument("--step", action="store_true", default=False, help="Run single-step prediction (default).")
    mode_grp.add_argument("--service", action="store_true", default=False, help="Run serving TTFT/TPOT/throughput prediction.")
    _add_output_args(p_predict)

    # 3. compare
    p_compare = subparsers.add_parser(
        "compare",
        help="Run controlled counterfactual interventions against a baseline step.",
        allow_abbrev=False,
    )
    _add_spec_args(p_compare)
    _add_step_args(p_compare)
    cg = p_compare.add_argument_group("counterfactual interventions")
    cg.add_argument(
        "--arm",
        dest="arms",
        action="append",
        default=argparse.SUPPRESS,
        help="Counterfactual arm 'name:field=val[,field2=val2]' (repeatable).",
    )
    cg.add_argument(
        "--combine",
        dest="combines",
        action="append",
        default=argparse.SUPPRESS,
        help="Combined counterfactual 'combo:arm1+arm2' (repeatable).",
    )
    cg.add_argument("--interventions", default=None, help="JSON file defining counterfactual arms.")
    cg.add_argument("--target-reduction-pct", dest="target_reduction_pct", type=float, default=10.0, help="Target step-time reduction percentage.")
    _add_output_args(p_compare)

    # 4. reconcile
    p_reconcile = subparsers.add_parser(
        "reconcile",
        help="Reconcile predicted physical kernels against an observed device trace or capture.",
        allow_abbrev=False,
    )
    _add_spec_args(p_reconcile)
    _add_step_args(p_reconcile)
    rg = p_reconcile.add_argument_group("trace reconciliation")
    rg.add_argument("--trace", default=None, help="Observed kernel_details.csv or trace JSON for ordered launch reconciliation.")
    rg.add_argument("--case", default=None, help="Optional capture case JSON for 4-layer profiler reconciliation.")
    rg.add_argument("--capture", default=None, help="Optional capture metadata JSON for 4-layer profiler reconciliation.")
    rg.add_argument("--kernel-csv", dest="kernel_csv", default=None, help="Optional profiler kernel_details.csv for 4-layer reconciliation.")
    rg.add_argument("--scope", choices=("model", "body", "subgraph"), default="model", help="Reconciliation scope.")
    rg.add_argument("--dvfs-mode", dest="dvfs_mode", choices=("auto", "piecewise", "scalar_callback"), default="scalar_callback", help="DVFS clock replay mode.")
    rg.add_argument("--no-scorecard", dest="no_scorecard", action="store_true", default=False, help="Omit 3D scorecard in capture reconciliation.")
    rg.add_argument("--fit-capture", dest="fit_capture", action="append", default=argparse.SUPPRESS, help="Fit capture URI excluded for disjointness audit.")
    rg.add_argument("--tokens", type=int, default=1, help="Query tokens for capture reconciliation.")
    rg.add_argument("--sequences", type=int, default=1, help="Active sequence count for capture reconciliation.")
    _add_output_args(p_reconcile)


def _add_study_commands(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # 5. sweep
    p_sweep = subparsers.add_parser(
        "sweep",
        help="Sweep parallel/batch/quantization grids while preserving OOM and failure records.",
        allow_abbrev=False,
    )
    _add_spec_args(p_sweep, sweep=True)
    _add_step_args(p_sweep)
    sg = p_sweep.add_argument_group("sweep grid")
    sg.add_argument("--tp-grid", dest="tp_grid", default=None, help="Comma-separated TP degrees (e.g. 1,2,4).")
    sg.add_argument("--dp-grid", dest="dp_grid", default=None, help="Comma-separated DP degrees (e.g. 1,2).")
    sg.add_argument("--ep-grid", dest="ep_grid", default=None, help="Comma-separated EP degrees (e.g. 1,2,4).")
    sg.add_argument("--pp-grid", dest="pp_grid", default=None, help="Comma-separated PP degrees (e.g. 1,2).")
    sg.add_argument("--batch-grid", dest="batch_grid", default=None, help="Comma-separated batch sizes (e.g. 1,4,8).")
    sg.add_argument("--quant-grid", dest="quant_grid", default=None, help="Comma-separated quantization recipes.")
    sg.add_argument("--graph-capture-grid", dest="graph_capture_grid", default=None, help="Comma-separated graph capture modes.")
    sg.add_argument(
        "--override-grid",
        dest="override_grids",
        action="append",
        default=argparse.SUPPRESS,
        help="Repeatable canonical dotted override grid KEY=V1,V2,... (e.g. opt.engram_cpu_offload=false,true).",
    )
    sg.add_argument("--mode", type=SweepMode, choices=SweepMode, default=SweepMode.STEP, help="Evaluate each candidate in step or service mode.")
    sg.add_argument(
        "--rank-by",
        dest="rank_by",
        type=SweepRank,
        choices=SweepRank,
        default=SweepRank.STEP_TIME,
        help="Ranking metric for feasible candidates.",
    )
    sg.add_argument("--budget-s", dest="budget_s", type=float, default=None, help="Time budget in seconds for bounded sweep execution.")
    sg.add_argument(
        "--jobs",
        dest="jobs",
        default="auto",
        help="Parallel worker count for sweep candidate evaluation ('auto' or positive integer).",
    )
    sg.add_argument("--allow-slow-local", dest="allow_slow_local", action="store_true", default=False, help="Allow large local sweeps.")
    _add_output_args(p_sweep)

    # 6. catalog
    p_catalog = subparsers.add_parser(
        "catalog",
        help="Inspect bundled models, Ascend hardware SKUs, architecture presets, and quantization recipes.",
        allow_abbrev=False,
    )
    p_catalog.add_argument("name", nargs="?", default=None, help="Optional model ID or hardware SKU to inspect.")
    p_catalog.add_argument("--models", action="store_true", default=False, help="Include bundled model catalog.")
    p_catalog.add_argument("--hardware", dest="hardware_list", action="store_true", default=False, help="Include Ascend hardware SKUs.")
    p_catalog.add_argument("--presets", action="store_true", default=False, help="Include architecture presets.")
    p_catalog.add_argument("--quant", dest="quant_list", action="store_true", default=False, help="Include quantization presets.")
    p_catalog.add_argument("--search", default=None, help="Filter catalog entries by substring.")
    _add_output_args(p_catalog)

    # 7. calibrate
    p_calibrate = subparsers.add_parser(
        "calibrate",
        help="Inspect SKU primitive calibration status, verify bundles, or fit primitives from captures.",
        allow_abbrev=False,
    )
    p_calibrate.add_argument("--sku", default=None, help="Inspect calibration badge and primitive table for one SKU.")
    p_calibrate.add_argument("--bundle", default=None, help="Verify and summarize a sealed calibration bundle directory.")
    p_calibrate.add_argument(
        "--fit",
        dest="fit_captures",
        action="append",
        default=argparse.SUPPRESS,
        help="Fit primitives from one or more capture JSON files (repeatable).",
    )
    p_calibrate.add_argument("--campaign-id", dest="campaign_id", default="cli_calibration", help="Campaign ID when sealing a calibration bundle.")
    _add_output_args(p_calibrate)

    # 8. ceiling
    p_ceiling = subparsers.add_parser(
        "ceiling",
        help="Multi-SKU, PD-vs-colocated Pareto, 4D efficiency ceiling, and compact agent_brief solver.",
        allow_abbrev=False,
    )
    _add_ceiling_input_args(p_ceiling)
    cg_ceil = p_ceiling.add_argument_group("ceiling Pareto & calibration grid")
    cg_ceil.add_argument("--skus", default=None, help="Comma-separated Ascend SKU IDs or aliases for multi-SKU comparison.")
    cg_ceil.add_argument(
        "--deployment-mode",
        dest="deployment_mode",
        default="colocated",
        help="Deployment mode: colocated, pd_disaggregated, pd_prefill, pd_decode, or compare_colocated_vs_pd ('auto' forbidden).",
    )
    cg_ceil.add_argument("--devices-grid", dest="devices_grid", default=None, help="Comma-separated die counts (e.g. '4,8,16').")
    cg_ceil.add_argument("--contexts", default=None, help="Comma-separated 'PROMPT:OUTPUT' pairs (e.g. '4096:1024,32768:2048').")
    cg_ceil.add_argument("--ttft-grid", dest="ttft_grid", default=None, help="Comma-separated TTFT SLA targets in ms.")
    cg_ceil.add_argument("--tpot-grid", dest="tpot_grid", default=None, help="Comma-separated TPOT SLA targets in ms.")
    cg_ceil.add_argument(
        "--solve-mode",
        dest="solve_mode",
        type=SolverMode, choices=SolverMode,
        default=SolverMode.MODELING,
        help="Solver mode: modeling (default) or simulation.",
    )
    cg_ceil.add_argument("--calibration-bundle", dest="calibration_bundle", default=None, help="Sealed calibration_bundle.v1.json path or directory.")
    cg_ceil.add_argument(
        "--no-auto-calibration",
        dest="no_auto_calibration",
        action="store_true",
        default=False,
        help="Disable automatic SKU-matching bundle discovery under $MINDIE_DATA_HOME/calibrations.",
    )
    cg_ceil.add_argument("--allow-cross-sku-overlay", dest="allow_cross_sku_overlay", action="store_true", default=False, help="Allow cross-SKU calibration overlay (stamped as warning).")
    cg_ceil.add_argument("--agent-brief-out", dest="agent_brief_out", default=None, help="Optional output path for bounded <8 KB agent_brief JSON.")
    cg_ceil.add_argument("--budget-s", dest="budget_s", type=float, default=None, help="Time budget in seconds for bounded ceiling search.")
    cg_ceil.add_argument("--allow-slow-local", dest="allow_slow_local", action="store_true", default=False, help="Allow large local sweeps.")
    _add_output_args(p_ceiling)


def _add_formula_score(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_formula = subparsers.add_parser(
        SimCommand.FORMULA_SCORE.value,
        help="Score a mathematical kernel against per-die resource limits and MFU/MBU thresholds.",
        description="Read symbolic stages or an explicit work ledger. A failed measurement gate exits 3.",
        allow_abbrev=False,
    )
    p_formula.add_argument("--formula-json", required=True, metavar="PATH_OR_JSON",
                           help="JSON object or path to a UTF-8 formula on the execution host.")
    p_formula.add_argument("--hardware", "--sku", required=True, help="Ascend SKU or alias, e.g. Ascend950DT_9582.")
    p_formula.add_argument("--measured-us", type=float, default=argparse.SUPPRESS, metavar="FLOAT",
                           help="Positive measured kernel time in microseconds.")
    p_formula.add_argument("--tier", choices=ROOFLINE_TIERS, default=STRICT_TIER)
    _add_output_args(p_formula)


def build_parser() -> argparse.ArgumentParser:
    """Build the clean-sheet ``mindie sim`` root ArgumentParser."""
    root = argparse.ArgumentParser(
        prog="mindie sim",
        description="Causal Ascend NPU performance simulator, counterfactual comparator, and trace reconciler.",
        allow_abbrev=False,
    )
    root.add_argument("--json", dest="as_json", action="store_true", default=False, help="Emit canonical mindie.result/1 JSON.")
    root.add_argument("--schema", dest="schema", action="store_true", default=False, help="Emit unified mindie-cli-schema/1 JSON and exit.")
    subparsers = root.add_subparsers(dest="command", metavar="<subcommand>")

    _add_scenario_commands(subparsers)
    _add_study_commands(subparsers)
    _add_formula_score(subparsers)
    return root


def _expand_sweep_axes(tokens: list[str], root: argparse.ArgumentParser) -> None:
    """Keep scalar overrides intact and route comma-separated axes to the grid decoder."""
    axes = {
        "--tp": "--tp-grid", "--dp": "--dp-grid", "--ep": "--ep-grid", "--pp": "--pp-grid",
        "--concurrency": "--batch-grid", "--batch": "--batch-grid",
    }
    seen = {token.partition("=")[0] for token in tokens}
    for index, token in enumerate(tokens):
        key, sep, value = token.partition("=")
        if key not in axes:
            continue
        raw = value if sep else tokens[index + 1] if index + 1 < len(tokens) else ""
        if "," in raw:
            grid = axes[key]
            if grid in seen:
                root.error(f"duplicate sweep axis {key} and {grid}")
            tokens[index] = grid + sep + value
            seen.add(grid)


def parse_cli_args(argv: Sequence[str]) -> SimCliArgs:
    """Parse ``argv`` into a strictly typed ``SimCliArgs`` instance."""
    root = build_parser()
    tokens = list(argv)
    command = next((token for token in tokens if not token.startswith("-")), "")
    if command == SimCommand.SWEEP:
        _expand_sweep_axes(tokens, root)
    ns = root.parse_args(tokens, namespace=SimCliArgs())
    if ns.command:
        ns.command = SimCommand(ns.command)
    if ns.service_workload:
        if ns.prompt_len is not None:
            if ns.prompt_tokens is not None and ns.prompt_tokens != ns.prompt_len:
                root.error("--prompt-len and --prompt-tokens disagree")
            ns.prompt_tokens = ns.prompt_len
        if ns.prefix_len is not None:
            if ns.prefix_tokens is not None and ns.prefix_tokens != ns.prefix_len:
                root.error("--prefix-len and --prefix-tokens disagree")
            ns.prefix_tokens = ns.prefix_len
    return ns


parser = build_parser

__all__ = [
    "OutputFormat",
    "SIM_SUBCOMMANDS",
    "SimCommand",
    "SweepMode",
    "SweepRank",
    "SimCliArgs",
    "build_parser",
    "parse_cli_args",
    "parser",
]
