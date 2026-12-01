# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Collective implementations with lazy access to the public pairwise exports."""

__all__ = ["PairwiseCollective", "_joint_complete", "_ready_by_rank"]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    from .ring_pairwise import PairwiseCollective, _joint_complete, _ready_by_rank

    return {
        "PairwiseCollective": PairwiseCollective,
        "_joint_complete": _joint_complete,
        "_ready_by_rank": _ready_by_rank,
    }[name]
