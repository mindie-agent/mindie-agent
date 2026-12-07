# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Source declarations for FIA and FlashMLA callers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias, TypedDict

if TYPE_CHECKING:
    _WireValue: TypeAlias = (
        str | int | float | bool | None | Mapping[str, "_WireValue"] | Sequence["_WireValue"]
    )
    _Dispatch: TypeAlias = str | dict[str, _WireValue] | None

    class _NativeAbi(TypedDict):
        call: str
        aclnn_symbol: str
        entry: str
        branch: str
        implementation: str
        program_recipe: str
        query_layout: str
        output_layout: str
        cache_layout: str
        query_dtype: str
        cache_dtype: str
        output_dtype: str
        dtype: str
        active_query_shape: tuple[int, ...]
        query_storage_shape: tuple[int, ...]
        query_rope_shape: tuple[int, ...] | None
        output_shape: tuple[int, ...]
        cache_head_shape: tuple[int, ...]
        rope_cache_head_shape: tuple[int, ...] | None
        latent_width: int
        rope_width: int
        page_size: int
        page_table_dtype: str
        page_entries: int
        position_ranges: tuple[tuple[int, int], ...]
        kv_lengths: tuple[int, ...]
        kv_split_source: str
        effective_kv_splits: tuple[int, ...] | None
        retained_kv_rows: int
        retained_kv_layout: str | None
        retained_kv_capacity_owner: str | None
        inactive_sequence_kv_length: int
        quant_scales: None
        attention_scale: float | None
        attention_scale_source: str
        active_sequence_count: int
        native_query_capacity: int
        logical_heads: int
        physical_heads: int
        kv_owner: str
        kv_owner_source: str
        kv_version: int | str | None
        kv_condition: str
        kv_producer: str
        kv_output: str
        kv_storage: str
        kv_span: tuple[tuple[int, ...], ...]
        kv_request_ids: tuple[str, ...]
        kv_request_rank: int | None

    _NativeField: TypeAlias = _WireValue | _NativeAbi

    class _CallMetadata(TypedDict):
        paged_mla_geometry: Mapping[str, _WireValue]
        native_attention_abi: _NativeAbi
        implementation_binding: Mapping[str, _WireValue]
        attention_tensor_view: Mapping[str, _WireValue]
        mla_head_contract: Mapping[str, _WireValue]
        native_state_access: Mapping[str, _WireValue]
        output_view: str

    class _NativeMetadata(_CallMetadata):
        native_kind: str
        aclnn_symbol: str
        native_source: Mapping[str, _WireValue]
        native_call: Mapping[str, _WireValue]

IMPLEMENTATION = 'ascend_paged_mla_decode_arch35'


SOURCE: dict[str, str | dict[str, str]] = {
    'repository': 'cann/ops-transformer',
    'revision': '2d3f4f6db0231ac2e9e487cf62e94f6e173eb946',
    'branch': 'arch35 BF16 noquant FIA MLA',
    'relative_path': 'attention/fused_infer_attention_score/op_kernel/arch35/fia_block_cube_noquant_mla.h',
    'source_sha256': '0ce3c62b573478790b78fe057b5a697d45042c1b7f3d7a9ee582410fe1d1c811',
    'cube': 'attention/fused_infer_attention_score/op_kernel/arch35/fia_block_cube_noquant_mla.h',
    'vector': 'attention/fused_infer_attention_score/op_kernel/arch35/fia_block_vec_noquant_mla.h',
    'sha256': {'cube': '0ce3c62b573478790b78fe057b5a697d45042c1b7f3d7a9ee582410fe1d1c811',
               'vector': 'e62a9d1704937b5a67b1b4e532318d81bff5bd39d76fd2cf7f17e6b5ceb8ea7d'},
    'scope': 'M64/S2_128/D512/rope64; declared split count; source-compatible not binary identity',
}


FLASH_SOURCE: dict[str, str | dict[str, str]] = {
    'repository': 'cann/ops-transformer',
    'revision': '2d3f4f6db0231ac2e9e487cf62e94f6e173eb946',
    'branch': 'arch35 BF16 noquant FlashMLA',
    'relative_path': 'attention/flash_mla/op_kernel/arch35/flash_mla_block_cube.h',
    'source_sha256': 'a6369c827ddca2d5d6a03e8cd058c0331eb9c63b416e3ebb6d83f633b5bf01da',
    'cube': 'attention/flash_mla/op_kernel/arch35/flash_mla_block_cube.h',
    'vector': 'attention/flash_mla/op_kernel/arch35/flash_mla_block_vec.h',
    'sha256': {'cube': 'a6369c827ddca2d5d6a03e8cd058c0331eb9c63b416e3ebb6d83f633b5bf01da',
               'vector': 'e57170b54c8a97e60d2500604c24a4623d7aef3356be49b55a98411d5e7e7a3f'},
    'scope': 'M96/S2_112/D512/rope64; fused TND-576; source-compatible not binary identity',
}


KEY_TILE = 128


FLASH_KEY_TILE = 112
