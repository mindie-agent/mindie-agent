# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Translate native model configurations into structural records.
[Invariants] Importing this package performs no simulation or device work.
[Timeouts & Locks] No waits or locks.
[Side-Effect Policy] No I/O.
"""
from .loading import load_model, normalize_model
from .obligation_deriver import derive_source_ledger

__all__ = ["derive_source_ledger", "load_model", "normalize_model"]
