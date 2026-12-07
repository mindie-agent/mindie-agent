# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical card and chip numbering and placement predicates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def _validate_id(value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}, got {value!r}")


def card_chip_to_phy_id(card_id: int, chip_id: int, *, dies_per_card: int = 2) -> int:
    _validate_id(card_id)
    _validate_id(chip_id)
    _validate_id(dies_per_card, minimum=1)
    if chip_id >= dies_per_card:
        raise ValueError("chip_id exceeds the card width")
    return card_id * dies_per_card + chip_id


def phy_id_to_card_chip(phy_id: int, *, dies_per_card: int = 2) -> tuple[int, int]:
    _validate_id(phy_id)
    _validate_id(dies_per_card, minimum=1)
    return divmod(phy_id, dies_per_card)


def normalize_a3_dual_die_phy_ids(card_count: int, dies_per_card: int = 2) -> tuple[int, ...]:
    """Return normalized physical Die IDs for `card_count` cards with `dies_per_card` dies each."""
    return tuple(range(card_chip_to_phy_id(card_count, 0, dies_per_card=dies_per_card)))




def a3_sibling_phy_id(phy_id: int) -> int:
    _validate_id(phy_id)
    return phy_id ^ 1


def partition_a3_siblings(
    phy_ids: Iterable[int],
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    ids = set(phy_ids)
    pairs: list[tuple[int, int]] = []
    singles: list[int] = []
    for phy_id in sorted(ids):
        sibling = a3_sibling_phy_id(phy_id)
        if sibling not in ids:
            singles.append(phy_id)
        elif phy_id < sibling:
            pairs.append((phy_id, sibling))
    return tuple(pairs), tuple(singles)


def is_a3_dual_die_aligned(phy_ids: Sequence[int], *, allow_single: bool = False) -> bool:
    if len(phy_ids) == 1 and allow_single:
        _validate_id(phy_ids[0])
        return True
    pairs, singles = partition_a3_siblings(phy_ids)
    return bool(pairs) and not singles and 2 * len(pairs) == len(phy_ids)


def is_power_of_two(value: int) -> bool:
    return type(value) is int and value > 0 and value & (value - 1) == 0


def is_contiguous(phy_ids: Sequence[int]) -> bool:
    return bool(phy_ids) and all(phy_ids[i] + 1 == phy_ids[i + 1] for i in range(len(phy_ids) - 1))


def is_contiguous_pow2(phy_ids: Sequence[int]) -> bool:
    width = len(phy_ids)
    return is_power_of_two(width) and is_contiguous(phy_ids) and phy_ids[0] % width == 0


def is_a3_tp_width(width: int) -> bool:
    return type(width) is int and (width == 1 or (width > 0 and width % 2 == 0))
