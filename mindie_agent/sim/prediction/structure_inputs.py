# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lower a case into structural graph inputs."""
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_graph import structure_inputs_from_graphs


def prepare_structure_inputs(case, *, phase, tokens, context=0, sequences=1,
                      scope="model", source=None, expand_calls=True,
                      apply_body_defaults=True, replicas=None,
                      draft_prepare=False, media_tokens_per_sequence=None):
    """Bind the complete cohort once before choosing an export consumer."""
    if not isinstance(draft_prepare, bool):
        raise ValueError("structure_draft_prepare_must_be_bool")
    from mindie_agent.sim.compose.runtime import resolve_step_contracts
    from mindie_agent.sim.prediction.spine import default_spine
    from mindie_agent.sim.schema.step import LoweringRequest, StepRequest

    parsed = parse_case(case)
    step = StepRequest(
        phase, tokens, context, sequences, scope,
        draft_prepare=draft_prepare, media_tokens_per_sequence=media_tokens_per_sequence,
    )
    scenario, quant, lowering = resolve_step_contracts(parsed, step)
    spine = default_spine()
    prepared = spine.prepare_base(
        parsed, LoweringRequest(step=step, apply_body_defaults=apply_body_defaults),
        scenario_contract=scenario, runtime_quant_plan=quant, stack_lowering_plan=lowering,
    )
    rewritten = spine.rewrite.apply(prepared)
    return structure_inputs_from_graphs(
        prepared.case, rewritten.target_graphs,
        physical_graphs={entry.replica: entry.ops for entry in rewritten.executable},
        phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope, source=source,
        expand_calls=expand_calls, apply_body_defaults=apply_body_defaults,
        replicas=replicas, draft_prepare=draft_prepare,
        media_tokens_per_sequence=media_tokens_per_sequence,
    )
