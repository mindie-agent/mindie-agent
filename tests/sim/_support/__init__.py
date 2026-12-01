# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Import-only support package shared by the product-orthogonal test domains.

[Role] Hold the single definition of cross-domain test helpers (parametrize
  axes, temp-dir ownership, accelerator/program builders) so no test module
  imports another test module.
[Invariants] Contains no tests; every module has at least one importer;
  SKU / ISA / quant literals live only in ``axes.py``.
[Timeouts & Locks] None.
[Side-Effect Policy] Import has no side effects.
"""
