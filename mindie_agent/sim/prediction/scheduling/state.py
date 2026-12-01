# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility imports for the runtime-owned fragment ledger."""

from ..runtime.state_ledger import (
    _DEFAULT_STATE_VERSION_LIMIT as _DEFAULT_STATE_VERSION_LIMIT,
)
from ..runtime.state_ledger import (
    _MISSING as _MISSING,
)
from ..runtime.state_ledger import (
    _STATE_ACTIONS_WRITE as _STATE_ACTIONS_WRITE,
)
from ..runtime.state_ledger import (
    FragmentContractError as FragmentContractError,
)
from ..runtime.state_ledger import (
    StateLedger as StateLedger,
)
from ..runtime.state_ledger import (
    UnsupportedFragmentSemantics as UnsupportedFragmentSemantics,
)
from ..runtime.state_ledger import (
    _nonnegative_int as _nonnegative_int,
)
from ..runtime.state_ledger import (
    _version as _version,
)
