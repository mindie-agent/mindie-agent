# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public CPU-only L1 API for hardware primitive calibration tables.

[Role] Export the L1 primitive table schema, trusted loader, sealer, and TileLang calibration API.
[Invariants] Importing this package performs no calibration or device work and imports strictly downward (L0/L1).
[Timeouts & Locks] None.
[Side-Effect Policy] Imports type definitions and pure calibration table helpers.
"""
from .loader import (
    CalibratedDispatchEnvelope,
    RateRole,
    default_primitives_dir,
    load_manifest,
    load_primitives,
    resolve_dispatch_envelope,
    resolve_primitive_rate,
)
from .schema import (
    MAX_CALIBRATED_CV_PCT,
    PRIMITIVE_IDS,
    PRIMITIVE_SCHEMA_VERSION,
    BoundKind,
    CellStatus,
    PrimitiveCell,
    PrimitiveProvenance,
    PrimitiveTable,
    SiliconFingerprint,
    UncertaintyBand,
    compute_envelope_sha256,
    parse_primitive_table,
)
from .sealer import (
    SKU_DEFAULT_FILES,
    build_primitive_table_payload,
    build_primitive_table_with_diagnostics,
    canonical_capture_bytes,
    sanitize_record_alias,
    summarize_samples,
    summarize_samples_with_reason,
    update_manifest,
)
from .tilelang import (
    TILELANG_ACL_UB_OVERFLOW_CODE,
    TILELANG_CALIBRATION_SCHEMA_VERSION,
    TILELANG_DEFAULT_ARCH_PRESET,
    TILELANG_SEALED_ENVELOPE_SHA256,
    TILELANG_SEALED_FILES,
    TileLangCalibration,
    compute_tilelang_envelope_sha256,
    load_tilelang_calibration,
    parse_tilelang_calibration,
    try_load_tilelang_calibration,
)

__all__ = [
    "MAX_CALIBRATED_CV_PCT",
    "PRIMITIVE_IDS",
    "PRIMITIVE_SCHEMA_VERSION",
    "SKU_DEFAULT_FILES",
    "TILELANG_ACL_UB_OVERFLOW_CODE",
    "TILELANG_CALIBRATION_SCHEMA_VERSION",
    "TILELANG_DEFAULT_ARCH_PRESET",
    "TILELANG_SEALED_ENVELOPE_SHA256",
    "TILELANG_SEALED_FILES",
    "BoundKind",
    "CalibratedDispatchEnvelope",
    "CellStatus",
    "RateRole",
    "TileLangCalibration",
    "UncertaintyBand",
    "SiliconFingerprint",
    "PrimitiveProvenance",
    "PrimitiveCell",
    "PrimitiveTable",
    "build_primitive_table_payload",
    "build_primitive_table_with_diagnostics",
    "canonical_capture_bytes",
    "compute_envelope_sha256",
    "compute_tilelang_envelope_sha256",
    "parse_primitive_table",
    "parse_tilelang_calibration",
    "default_primitives_dir",
    "load_manifest",
    "load_primitives",
    "load_tilelang_calibration",
    "resolve_dispatch_envelope",
    "resolve_primitive_rate",
    "sanitize_record_alias",
    "summarize_samples",
    "summarize_samples_with_reason",
    "try_load_tilelang_calibration",
    "update_manifest",
]
