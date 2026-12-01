# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Scenario, waterfall and onboarding defaults shared with CLI argument registration."""

DEFAULT_WATERFALL_CONTEXT = 4096
DEFAULT_WATERFALL_SEQUENCES = 8

DEFAULT_SCENARIO_PROMPT_TOKENS = 4096
DEFAULT_SCENARIO_OUTPUT_TOKENS = 128
MODE_SIMULATION = "simulation"
MODE_MODELING = "modeling"

CONTEXT_MIN_TOKENS = 512
CONTEXT_MAX_TOKENS = 409600
DEFAULT_HELDOUT_APE_THRESHOLD_PCT = 10.0
DEFAULT_PROBE_TIMEOUT_S = 30
DEFAULT_L0_BUDGET_S = 360
DEFAULT_FABRIC_BUDGET_S = 240
DEFAULT_CLEANUP_GRACE_S = 60
