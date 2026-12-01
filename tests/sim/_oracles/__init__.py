# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent conservation oracles for the model catalog.

[Role]
  Package root for reference implementations that are derived only from raw
  model JSON configs and the pinned constructor-shape declarations.  Nothing in
  this package imports the simulator's weight, cache or ownership helpers.

[Invariants]
  * Oracle modules import only the standard library, the sibling oracle module
    and (lazily) ``torch``.
  * Every parameter is a real ``torch.device("meta")`` ``nn.Parameter``; no
    device context, weight load or raw pointer access happens here.

[Timeouts & Locks]
  Pure process-local parsing and arithmetic; no locks.

[Side-Effect Policy]
  Reads repository config/manifest files; never writes.
"""
