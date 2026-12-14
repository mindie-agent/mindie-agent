# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
import shutil
import stat
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import pytest
from mindie_agent.core.cli_kit import to_json_compatible
from mindie_agent.core.consent import ConsentTier, write_consent
from mindie_agent.core.outcome import Deadline, OutcomeState, StateCorruptError
from mindie_agent.core.platform import resolve_git
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.knowledge import cli, sync
from mindie_agent.knowledge.api import KbExplainRequest, KbQueryRequest, QuickDistillInput
from mindie_agent.knowledge.conditions import match_conditions
from mindie_agent.knowledge.distill import (
    parse_distill_payload,
    redact_proposal_local,
    run_distill,
    scaffold_distill_proposal,
    validate_proposal_projection,
)
from mindie_agent.knowledge.index import (
    FrozenKnowledgeSnapshot,
    IndexIntegrityError,
    build_frozen_snapshot,
)
from mindie_agent.knowledge.maintenance import (
    RetrievalEvalCase,
    evaluate_retrieval_suite,
    run_publication_check,
)
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import (
    COMPACT_FEED_MANIFEST_NAME,
    SnapshotManager,
    build_snapshot,
    resolve_active_feeds_root,
    write_snapshot,
)
from tests.knowledge.test_kb_readonly import _make_unit_md, _write_unit_file

REPO = Path(__file__).resolve().parents[2]
CORPORA = REPO / "corpora"
pytestmark = pytest.mark.tier1


@pytest.fixture(scope="module")
def corpus_snapshot() -> FrozenKnowledgeSnapshot:
    return build_snapshot(feeds_root=CORPORA)


def _compact_bytes(value: object) -> int:
    return len(
        json.dumps(to_json_compatible(value), ensure_ascii=False, separators=(",", ":")).encode()
    )


def test_explain_serialized_budget_and_minimum_closure(
    corpus_snapshot: FrozenKnowledgeSnapshot,
) -> None:
    engine = create_read_engine(snapshot=corpus_snapshot)
    refs = tuple(unit.ref for unit in corpus_snapshot.units if unit.tier == "L1")[:59]
    assert len(refs) >= 32
    budget = 256
    result = engine.kb_explain(KbExplainRequest(refs=refs, intent="reference", token_budget=budget))
    assert _compact_bytes(result) <= budget * 4
    assert result.usage.estimated_tokens == (_compact_bytes(result) + 3) // 4
    assert not result.budget_met
    assert result.budget_excluded

    individual = [
        engine.kb_explain(KbExplainRequest(refs=(ref,), intent="reference")) for ref in refs
    ]
    assert result.matched_count == result.omitted_count == len(refs)
    assert result.admitted_count == 0
    assert min(item.minimum_tokens for item in individual) <= result.minimum_tokens
    smallest, ref = min(zip(individual, refs, strict=True), key=lambda pair: pair[0].minimum_tokens)
    assert smallest.minimum_tokens == (_compact_bytes(smallest) + 3) // 4
    too_small = engine.kb_explain(
        KbExplainRequest(refs=(ref,), intent="reference", token_budget=smallest.minimum_tokens - 1)
    )
    assert too_small.units == too_small.requires == ()
    assert too_small.budget_excluded == (ref,)
    exact = engine.kb_explain(
        KbExplainRequest(refs=(ref,), intent="reference", token_budget=smallest.minimum_tokens)
    )
    assert (
        exact.budget_met and exact.units == smallest.units and exact.requires == smallest.requires
    )
    larger_ref = max(zip(individual, refs, strict=True), key=lambda pair: pair[0].minimum_tokens)[1]
    mixed = engine.kb_explain(
        KbExplainRequest(
            refs=(larger_ref, ref),
            intent="reference",
            token_budget=smallest.minimum_tokens + 1,
        )
    )
    assert not mixed.budget_met
    assert mixed.units == smallest.units
    assert _compact_bytes(mixed) <= (smallest.minimum_tokens + 1) * 4
    with pytest.raises(ValueError, match="cannot fit the response envelope"):
        engine.kb_explain(KbExplainRequest(refs=(ref,), token_budget=1))


def test_explain_retries_large_closure_at_minimum_budget(tmp_path: Path) -> None:
    prerequisite_id = "unit-aclgraph-foundation"
    target_id = "unit-aclgraph-workflow"
    prerequisite_body = "Verify the capture prerequisites.\n\n" * 600
    target_body = "Verify the graph replay procedure.\n\n" * 600
    _write_unit_file(
        tmp_path,
        "aclgraph",
        prerequisite_id,
        _make_unit_md(prerequisite_id, body=prerequisite_body),
    )
    _write_unit_file(
        tmp_path,
        "aclgraph",
        target_id,
        _make_unit_md(
            target_id,
            tier="L3",
            category="workflow",
            inherits_from=[prerequisite_id],
            body=target_body,
        ),
    )
    snapshot = build_snapshot(feeds_root=tmp_path)
    engine = create_read_engine(snapshot=snapshot)
    ref = snapshot.units[snapshot.id_to_idx[target_id]].ref
    request = KbExplainRequest(refs=(ref,), intent="reference", token_budget=8192)

    tight = engine.kb_explain(request)
    assert tight.minimum_tokens > request.token_budget
    assert not tight.budget_met
    assert tight.budget_excluded == (ref,)
    assert tight.units == tight.requires == ()

    exact = engine.kb_explain(replace(request, token_budget=tight.minimum_tokens))
    assert exact.budget_met
    assert exact.budget_excluded == ()
    assert [(unit.unit_id, unit.body.strip()) for unit in exact.units] == [
        (target_id, target_body.strip())
    ]
    assert [(unit.unit_id, unit.body.strip()) for unit in exact.requires] == [
        (prerequisite_id, prerequisite_body.strip())
    ]
    assert 32 * 1024 < _compact_bytes(exact) <= tight.minimum_tokens * 4


def test_known_fia_target_still_budgets_prerequisites(
    corpus_snapshot: FrozenKnowledgeSnapshot,
) -> None:
    uid = "unit-ascend-fia-gqa-host-tiling-sink-and-bn2s-layout-mutator"
    unit = corpus_snapshot.units[corpus_snapshot.id_to_idx[uid]]
    prerequisites = [corpus_snapshot.units[corpus_snapshot.id_to_idx[aid]] for aid in unit.closure]
    l2 = {item.unit_id for item in prerequisites if item.tier == "L2"}
    assert l2
    engine = create_read_engine(snapshot=corpus_snapshot)
    known = (unit.ref, *(item.ref for item in prerequisites if item.tier == "L1"))
    request = KbExplainRequest(
        refs=(unit.ref,),
        known_refs=known,
        conditions={"soc": "Ascend910_93", "dtype": "float16", "op_family": "fia"},
    )
    full = engine.kb_explain(request)
    assert full.budget_met and full.ready_to_apply and full.units == ()
    assert set(full.known_ref_hits) == set(known)
    assert {item.unit_id for item in full.requires} == l2
    tight = engine.kb_explain(replace(request, token_budget=256))
    assert tight.budget_excluded == (unit.ref,)
    assert tight.units == tight.requires == ()
    assert not tight.ready_to_apply
    assert not tight.budget_met


def test_nixl_session_reemits_card_after_conditions_arrive(
    corpus_snapshot: FrozenKnowledgeSnapshot,
) -> None:
    engine = create_read_engine(snapshot=corpus_snapshot, enable_session_dedup=True)
    request = KbQueryRequest(
        query="NIXL", node_prefix="infer-core/serving/sglang/storage", navigation_only=True
    )
    first = engine.kb_query(request)
    assert first.cards and all(card.applicability_state == "unknown" for card in first.cards)
    refreshed = engine.kb_query(
        replace(
            request,
            conditions={
                "repository": "sgl-project/sglang",
                "revision": "8e7601ae4a48c1127afd1bcdccf0a0ad61dbf043",
            },
        )
    )
    assert any(
        card.unit_id == "unit-sglang-nixl-staging-and-batch-results" and card.ready_to_apply
        for card in refreshed.cards
    )


def test_explore_filters_unknown_workflow_and_promotes_foundation(
    tmp_path: Path,
) -> None:
    _write_unit_file(
        tmp_path,
        "aclgraph",
        "unit-aclgraph-foundation",
        _make_unit_md(
            "unit-aclgraph-foundation",
            conditions={},
        ),
    )
    _write_unit_file(
        tmp_path,
        "aclgraph",
        "unit-aclgraph-workflow",
        _make_unit_md(
            "unit-aclgraph-workflow",
            tier="L3",
            category="workflow",
            inherits_from=["unit-aclgraph-foundation"],
        ),
    )
    snapshot = build_snapshot(feeds_root=tmp_path)
    engine = create_read_engine(snapshot=snapshot)
    reuse = engine.kb_query(KbQueryRequest(query="ACLGraph", navigation_only=True))
    leak = next(card for card in reuse.cards if card.tier == "L3")
    assert leak.applicability_state == "unknown"
    request = KbQueryRequest(query="ACLGraph", mode="explore", navigation_only=True)
    explore = engine.kb_query(request)
    assert explore.stripped_l3_ids == (leak.unit_id,)
    assert {card.unit_id for card in explore.foundation_cards} == {"unit-aclgraph-foundation"}
    assert all(card.tier != "L3" for card in (*explore.cards, *explore.foundation_cards))
    full = engine.kb_query(replace(request, navigation_only=False))
    assert all(item.tier != "L3" for item in (*full.cards, *full.units))

    report = evaluate_retrieval_suite(
        snapshot,
        (
            RetrievalEvalCase(
                "ACLGraph",
                "ACLGraph",
                mode="explore",
                expected_foundation_ids=("unit-aclgraph-foundation",),
                forbidden_unit_ids=(leak.unit_id,),
            ),
        ),
    )
    assert report.foundation_baseline_rate == 1.0
    assert report.explore_l3_strip_rate == 1.0
    assert report.forbidden_leak_rate == 0.0


def test_shipped_scalar_conditions_are_compatible(corpus_snapshot: FrozenKnowledgeSnapshot) -> None:
    conflicts = []
    for unit in corpus_snapshot.units:
        chain = [corpus_snapshot.units[corpus_snapshot.id_to_idx[aid]] for aid in unit.closure]
        for left, right in combinations([*chain, unit], 2):
            for key in left.conditions.keys() & right.conditions.keys():
                a, b = left.conditions[key], right.conditions[key]
                if not (isinstance(a, (str, int, float)) and isinstance(b, (str, int, float))):
                    continue
                if (
                    match_conditions({key: a}, {key: b}).state == "mismatch"
                    and match_conditions({key: b}, {key: a}).state == "mismatch"
                ):
                    conflicts.append((unit.unit_id, left.unit_id, right.unit_id, key, a, b))
    assert not conflicts, conflicts


def _git(repo: Path, *args: str) -> str:
    git_bin = resolve_git()
    assert git_bin is not None
    result = run_owned(
        ProcessSpec(
            argv=(
                str(git_bin),
                "-C",
                str(repo),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                *args,
            ),
            deadline=Deadline.from_timeout(10),
        )
    )
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode()
    return result.stdout.decode().strip()


@pytest.fixture
def corpus_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    corpus = repo / "corpora"
    corpus.mkdir(parents=True)
    shutil.copyfile(CORPORA / "corpus-manifest.json", corpus / "corpus-manifest.json")
    shutil.copyfile(CORPORA / "LICENSE", corpus / "LICENSE")
    shutil.copytree(CORPORA / "vocab", corpus / "vocab")
    (corpus / "evidence").mkdir()
    (corpus / "evidence" / "readme.txt").write_text("Evidence fixtures.\n", encoding="utf-8")
    (corpus / "scripts").mkdir()
    shutil.copyfile(
        CORPORA / "scripts" / "publication_check.py", corpus / "scripts" / "publication_check.py"
    )
    path = _write_unit_file(
        corpus, "aclgraph", "unit-pointer-sop", _make_unit_md("unit-pointer-sop")
    )
    _git(repo, "init")
    _git(repo, "add", "corpora")
    _git(repo, "commit", "-m", "Initial corpus")
    return repo, path


def test_sync_pins_body_release_between_pointer_writes(
    corpus_repo: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    import threading

    repo, unit_path = corpus_repo
    kb_root = tmp_path / "kb"
    first = sync.run_sync(kb_root=kb_root, git_source=str(repo))
    assert first.ok, first.message
    ptr_path = kb_root / "snapshots" / "active-pointer.json"
    first_snap_ptr_bytes = ptr_path.read_bytes()
    ptr = json.loads(first_snap_ptr_bytes.decode("utf-8"))
    old_release = Path(ptr["feed_release_dir"])
    assert (old_release / "LICENSE").is_file()
    assert not any(path.suffix == ".py" for path in old_release.rglob("*"))
    unit_path.write_text(
        _make_unit_md("unit-pointer-sop", revision=2, body="New body."), encoding="utf-8"
    )
    _git(repo, "add", "corpora/nodes")
    _git(repo, "commit", "-m", "Update corpus")

    stop_reader = threading.Event()
    reader_errors: list[BaseException] = []
    observed_pairs: set[tuple[int, bool]] = set()

    def concurrent_reader() -> None:
        mgr = SnapshotManager(kb_root=kb_root)
        while not stop_reader.is_set():
            try:
                snap = mgr.current()
                u = snap.units[0]
                body = mgr.read_unit_body(snap, u)
                observed_pairs.add((u.revision, "Verify stream capture" in body or "New body." in body))
            except BaseException as exc:
                reader_errors.append(exc)
                break

    reader_thread = threading.Thread(target=concurrent_reader, daemon=True)
    reader_thread.start()
    try:
        second = sync.run_sync(kb_root=kb_root, git_source=str(repo))
    finally:
        stop_reader.set()
        reader_thread.join(timeout=5.0)

    assert not reader_errors, f"Concurrent reader failed during sync: {reader_errors[0]!r}"
    assert second.ok, second.message
    assert all(valid_body for _, valid_body in observed_pairs)

    # Verify the post-sync state moved to revision 2 while retaining old_release for pinned readers.
    second_snap_ptr_bytes = ptr_path.read_bytes()
    manager = SnapshotManager(kb_root=kb_root)
    snapshot = manager.current()
    assert snapshot.units[0].revision == 2
    assert "New body." in manager.read_unit_body(snapshot, snapshot.units[0])
    assert (old_release / "LICENSE").is_file()

    # Deterministic mid-swap check: when feeds/active-pointer.json already points to rev 2
    # before snapshots/active-pointer.json swaps, SnapshotManager still pins old_release (rev 1).
    ptr_path.write_bytes(first_snap_ptr_bytes)
    try:
        pinned_mgr = SnapshotManager(kb_root=kb_root)
        pinned_snap = pinned_mgr.current()
        assert pinned_snap.units[0].revision == 1
        assert pinned_snap.feeds_root == old_release
        assert "Verify stream capture" in pinned_mgr.read_unit_body(pinned_snap, pinned_snap.units[0])
    finally:
        ptr_path.write_bytes(second_snap_ptr_bytes)


def test_snapshot_pointer_without_feed_release_dir_fails_closed(
    corpus_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, _ = corpus_repo
    kb_root = tmp_path / "kb"
    assert sync.run_sync(kb_root=kb_root, git_source=str(repo)).ok
    snapshot_pointer = kb_root / "snapshots" / "active-pointer.json"
    feed_pointer = kb_root / "feeds" / "active-pointer.json"
    previous_feed_pointer = feed_pointer.read_bytes()
    pointer = json.loads(snapshot_pointer.read_bytes())
    del pointer["feed_release_dir"]
    snapshot_pointer.write_text(json.dumps(pointer), encoding="utf-8")

    with pytest.raises(StateCorruptError, match="missing feed_release_dir"):
        SnapshotManager(kb_root=kb_root).current()
    with pytest.raises(StateCorruptError, match="missing feed_release_dir"):
        sync.run_sync(kb_root=kb_root, git_source=str(repo))
    assert feed_pointer.read_bytes() == previous_feed_pointer
    assert json.loads(snapshot_pointer.read_bytes()) == pointer


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ({"release_sha": "not-an-object-id"}, "invalid release_sha"),
        ({"release_dir": "r/../escape"}, "invalid release_dir"),
        ({}, "missing pinned feed release"),
    ],
)
def test_active_feed_pointer_never_resolves_a_dangling_or_invalid_release(
    corpus_repo: tuple[Path, Path], tmp_path: Path, damage: dict[str, str], message: str
) -> None:
    repo, _ = corpus_repo
    kb_root = tmp_path / "kb"
    receipt = sync.run_sync(kb_root=kb_root, git_source=str(repo))
    assert receipt.ok, receipt.message
    feeds = kb_root / "feeds"
    pointer = feeds / "active-pointer.json"
    data = json.loads(pointer.read_bytes())
    release = feeds / "r" / data["release_dir"]
    legacy = feeds / "releases" / data["release_sha"]
    legacy.parent.mkdir()
    release.rename(legacy)
    pointer.write_text(json.dumps(data | damage), encoding="utf-8")
    with pytest.raises(StateCorruptError, match=message):
        resolve_active_feeds_root(kb_root, allow_env_override=False)
    (kb_root / "snapshots" / "active-pointer.json").unlink()
    engine = create_read_engine(kb_root=kb_root)
    with pytest.raises(StateCorruptError, match=message):
        engine.kb_query(KbQueryRequest(query="pointer capture"))


@pytest.mark.parametrize("blocked_dir", ("snapshots", "feeds", "."))
def test_snapshot_pointer_io_failure_blocks_rebuild_unless_feed_is_explicit(
    tmp_path: Path, blocked_dir: str
) -> None:
    kb_root = tmp_path / "kb"
    feeds_root = tmp_path / "override"
    uid = "unit-explicit-capture"
    _write_unit_file(
        feeds_root, "aclgraph", uid,
        _make_unit_md(uid, body="Check the explicit feed capture guard."),
    )
    blocked_path = kb_root / blocked_dir
    blocked_path.parent.mkdir(exist_ok=True)
    blocked_path.write_text("This path should be a directory.", encoding="utf-8")
    request = KbExplainRequest(refs=(f"{uid}@1",), intent="reference")
    with pytest.raises(NotADirectoryError):
        create_read_engine(kb_root=kb_root).kb_explain(request)
    explained = create_read_engine(kb_root=kb_root, feeds_root=feeds_root).kb_explain(request)
    assert "explicit feed capture guard" in explained.units[0].body


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("units", "'units' array"),
        ("unit_count", "'unit_count'"),
        ("conditions", "'conditions' object"),
        ("status", "Invalid status"),
        ("unknown_status", "Invalid status"),
        ("closure", "Unresolved ancestor 'unit-missing-guard'"),
        ("omitted_ancestor", "Invalid dependency closure"),
        ("doc_freq", "'doc_freq'.*IDF"),
        ("digest", "SHA-256 digest"),
    ],
)
def test_persisted_index_corruption_cannot_admit_a_workflow(
    tmp_path: Path, damage: str, message: str
) -> None:
    kb_root = tmp_path / "kb"
    local = kb_root / "local"
    ancestor = "unit-capture-prerequisite"
    target = "unit-capture-start"
    _write_unit_file(local, "aclgraph", ancestor, _make_unit_md(ancestor))
    _write_unit_file(
        local, "aclgraph", target,
        _make_unit_md(target, inherits_from=[ancestor], body="Run guarded capture."),
    )
    index = write_snapshot(build_snapshot(local_root=local), kb_root / "snapshots")
    engine = create_read_engine(kb_root=kb_root)
    request = KbExplainRequest(refs=(f"{target}@1",), conditions={"soc": "Ascend910_93"})
    intact = engine.kb_explain(request)
    assert intact.ready_to_apply
    assert [unit.unit_id for unit in intact.requires] == [ancestor]
    payload = json.loads(index.read_bytes())
    unit = next(unit for unit in payload["units"] if unit["unit_id"] == target)
    if damage in {"units", "conditions", "status"}:
        fields = payload if damage == "units" else unit
        del fields[damage]
    elif damage == "unit_count":
        payload["unit_count"] += 1
    elif damage == "closure":
        unit["closure"].append("unit-missing-guard")
    elif damage == "omitted_ancestor":
        unit["closure"].clear()
    elif damage == "unknown_status":
        unit["status"] = "unsupported"
    elif damage == "doc_freq":
        matched = engine.kb_query(KbQueryRequest(
            query="guarded capture", conditions={"soc": "Ascend910_93"}, navigation_only=True
        ))
        assert target in {card.unit_id for card in matched.cards}
        snapshot = engine.snapshot_manager.current()
        idf = dict(snapshot.idf)
        indexed_term = next(iter(snapshot.inverted))
        del idf[indexed_term]
        with pytest.raises(IndexIntegrityError, match="Missing IDF for indexed term"):
            replace(snapshot, idf=idf)
        del payload["doc_freq"][indexed_term]
    elif damage == "digest":
        payload["snapshot_digest"] = "sha256:" + "f" * 64
    index.write_text(json.dumps(payload), encoding="utf-8")
    damaged = create_read_engine(kb_root=kb_root)
    if damage == "doc_freq":
        with pytest.raises(IndexIntegrityError, match=message):
            damaged.kb_query(KbQueryRequest(query="guarded capture"))
    else:
        with pytest.raises(IndexIntegrityError, match=message):
            damaged.kb_explain(request)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (" " * (4 * 1024 * 1024 + 1), "exceeds"),
        ("{", "Expecting property name"),
        ("[]", "expected a JSON object"),
        ('{"units": []}', "'units' must be a JSON object"),
        ('{"units": {"unit-public-capture": {"origin_tier": "invalid"}}}', "Invalid origin_tier"),
        ('{"units": {"unit-public-capture": {}}}', "Invalid origin_tier"),
    ],
    ids=("truncated", "json", "root", "units", "tier", "missing-tier"),
)
def test_index_refresh_rejects_damaged_local_provenance(
    tmp_path: Path, contents: str, message: str
) -> None:
    kb_root = tmp_path / "kb"
    local = kb_root / "local"
    uid = "unit-public-capture"
    _write_unit_file(local, "aclgraph", uid, _make_unit_md(uid))
    _write_unit_file(local, "aclgraph", "unit-unregistered", _make_unit_md("unit-unregistered"))
    registry = local / "local-registry.json"
    registry.write_text(json.dumps({"units": {uid: {"origin_tier": "contribute"}}}), encoding="utf-8")
    snapshot = build_snapshot(local_root=local)
    assert {unit.unit_id: unit.origin_tier for unit in snapshot.units} == {
        uid: "contribute", "unit-unregistered": "local-only"
    }
    write_snapshot(snapshot, kb_root / "snapshots")
    registry.write_text(contents, encoding="utf-8")
    with pytest.raises(StateCorruptError, match=message):
        build_snapshot(local_root=local)
    assert SnapshotManager(kb_root=kb_root).current().units[snapshot.id_to_idx[uid]].origin_tier == "contribute"


@pytest.mark.parametrize("damage", ("unregistered", "missing-file", "missing-manifest"))
def test_compact_body_lookup_requires_its_registered_path(
    corpus_repo: tuple[Path, Path], tmp_path: Path, damage: str
) -> None:
    repo, unit_path = corpus_repo
    kb_root = tmp_path / "kb"
    result = sync.run_sync(kb_root=kb_root, git_source=str(repo))
    assert result.ok, result.message
    manager = SnapshotManager(kb_root=kb_root)
    snapshot = manager.current()
    unit = snapshot.units[0]
    release = kb_root / "feeds" / "r" / result.feeds_digest[:16]
    manifest_path = release / COMPACT_FEED_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_bytes())
    compact_file = release / manifest["files"][unit.relative_path]
    direct_file = release / unit.relative_path
    direct_file.parent.mkdir(parents=True)
    shutil.copyfile(unit_path, direct_file)
    if damage == "unregistered":
        del manifest["files"][unit.relative_path]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        message = "no registered path"
    elif damage == "missing-file":
        compact_file.unlink()
        message = "Missing indexed unit"
    else:
        manifest_path.unlink()
        message = "Missing compact feed manifest"
    fresh = create_read_engine(kb_root=kb_root)
    with pytest.raises(IndexIntegrityError, match=message):
        fresh.kb_explain(KbExplainRequest(refs=(unit.ref,), intent="reference"))


def test_sync_git_empty_clone_fails_revision_lookup_without_switching_feed(
    corpus_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, _ = corpus_repo
    kb_root = tmp_path / "kb"
    first = sync.run_sync(kb_root=kb_root, git_source=str(repo))
    assert first.ok, first.message
    assert first.feeds_digest == _git(repo, "rev-parse", "HEAD")
    pointer = kb_root / "feeds" / "active-pointer.json"
    original = pointer.read_bytes()

    empty = tmp_path / "empty-git"
    empty.mkdir()
    _git(empty, "init")
    failed = sync.run_sync(kb_root=kb_root, git_source=str(empty))
    assert not failed.ok
    assert failed.error_code == "sync_transport_failed"
    assert "git rev-parse failed" in failed.message
    assert pointer.read_bytes() == original
    assert sorted(p.name for p in (kb_root / "feeds" / "r").iterdir()) == [first.feeds_digest[:16]]


@pytest.mark.parametrize("damage", ("invalid-unit", "missing-blob"))
def test_publication_check_fails_for_unusable_tracked_base_unit(
    corpus_repo: tuple[Path, Path], damage: str
) -> None:
    repo, unit_path = corpus_repo
    valid = unit_path.read_bytes()
    rel = unit_path.relative_to(repo / "corpora").as_posix()
    if damage == "invalid-unit":
        unit_path.write_bytes(b"Invalid tracked unit.\n")
        _git(repo, "add", "corpora/nodes")
        _git(repo, "commit", "-m", "Record invalid unit")
        unit_path.write_bytes(valid)
        message = "Invalid tracked unit"
    else:
        oid = _git(repo, "rev-parse", f"HEAD:corpora/{rel}")
        blob = repo / ".git" / "objects" / oid[:2] / oid[2:]
        blob.chmod(blob.stat().st_mode | stat.S_IWUSR)
        blob.unlink()
        message = "git show failed"
    base = _git(repo, "rev-parse", "HEAD")
    unit_path.write_bytes(valid + b"\nChange with the same revision.\n")
    report = run_publication_check(repo / "corpora", base_revision=base)
    assert not report.ok
    assert any(message in error and f"{base}:{rel}" in error for error in report.errors)


def test_git_staging_still_rejects_scripts_in_data(
    corpus_repo: tuple[Path, Path], tmp_path: Path
) -> None:
    repo, unit_path = corpus_repo
    unit_path.with_suffix(".py").write_text("# Test data\n", encoding="utf-8")
    _git(repo, "add", "corpora/nodes")
    _git(repo, "commit", "-m", "Add forbidden staged file")
    result = sync.run_sync(kb_root=tmp_path / "kb", git_source=str(repo))
    assert not result.ok and "Executable/script file forbidden" in result.message


def test_publication_check_compares_nested_git_root_and_rejects_invalid_base(
    corpus_repo: tuple[Path, Path],
) -> None:
    repo, unit_path = corpus_repo
    unit_path.write_text(
        unit_path.read_text(encoding="utf-8") + "\nAn unbumped change.\n",
        encoding="utf-8",
        newline="\n",
    )
    argv = (
        sys.executable,
        str(CORPORA / "scripts" / "publication_check.py"),
        "--root",
        str(repo / "corpora"),
        "--base-revision",
    )
    for base, err in [
        ("HEAD", b"Revision bump required"),
        ("no-such-revision", b"Cannot check base revision"),
    ]:
        result = run_owned(ProcessSpec(argv=(*argv, base), deadline=Deadline.from_timeout(10)))
        assert result.exit_code == 2 and err in result.stderr

    unit_path.write_bytes(unit_path.read_bytes().replace(b"\n", b"\r\n"))
    result = run_owned(ProcessSpec(argv=(*argv, "HEAD"), deadline=Deadline.from_timeout(10)))
    assert result.exit_code == 2 and b"UTF-8 BOM or CR forbidden" in result.stderr


def test_quick_distill_cli_update_preserves_snapshot_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kb_root = tmp_path / "kb"
    local = kb_root / "local"
    cfg = tmp_path / "config"
    write_consent(
        tier=ConsentTier.LOCAL_ONLY,
        project_roots=[str(tmp_path)],
        updated_by="tester",
        config_home=cfg,
    )
    uid = "unit-update-axiom"
    parent = "unit-update-parent"
    node_path = "ascend/validation"
    _write_unit_file(local, node_path, parent, _make_unit_md(parent, conditions={}))
    _write_unit_file(
        local,
        node_path,
        uid,
        _make_unit_md(
            uid,
            revision=4,
            tier="L1",
            evidence_strength="software_contract",
            category="axiom",
            inherits_from=[parent],
            conditions={"soc": "Ascend910_93"},
        ),
    )
    snapshot = build_snapshot(local_root=local)
    write_snapshot(snapshot, kb_root / "snapshots")
    evidence = tmp_path / "measurement.txt"
    evidence.write_text("Repeated capture measurements at the same batch size.\n", encoding="utf-8")
    argv = [
        "distill",
        "--kb-root",
        str(kb_root),
        "--config-home",
        str(cfg),
        "--workspace-root",
        str(tmp_path),
        "--title",
        "Updated capture invariant",
        "--observation",
        "Capture remained stable across three trials.",
        "--evidence",
        str(evidence),
        "--json",
        "--update",
    ]
    assert cli.main([*argv, f"{uid}@99"]) != 0
    assert "Stale --update ref" in capsys.readouterr().out
    assert cli.main([*argv, uid]) == 0, capsys.readouterr()
    updated = SnapshotManager(kb_root=kb_root).current()
    unit = updated.units[updated.id_to_idx[uid]]
    assert (unit.revision, unit.node_path, unit.tier, unit.category) == (
        5,
        node_path,
        "L1",
        "axiom",
    )
    assert unit.conditions == {"soc": "Ascend910_93"}
    assert unit.inherits_from == (parent,)


def test_distill_payload_requires_explicit_non_conflicting_write_intent(tmp_path: Path) -> None:
    source = dict(
        schema="mindie-distill-input/2",
        title="图模式 Graph 捕获",
        observation="Capture succeeded for the second request.",
        workspace_root=str(tmp_path),
    )
    for invalid in (0, 1, "false", None):
        with pytest.raises(ValueError, match="force_new must be a boolean"):
            parse_distill_payload(dict(source, force_new=invalid))
    with pytest.raises(ValueError, match="--force-new"):
        parse_distill_payload(dict(source, force_new=True, update_ref="unit-graph@1"))
    _, _, _, plain = parse_distill_payload(source)
    _, _, _, forced = parse_distill_payload(dict(source, force_new=True, title="算子 Graph 捕获"))
    assert plain is not None and forced is not None
    assert plain.unit_id == forced.unit_id
    assert plain.id_policy == "from_title"
    assert forced.id_policy == "force_new"


def test_quick_distill_titles_never_silently_replace_local_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kb = tmp_path / "kb"
    cfg = tmp_path / "config"
    write_consent(
        tier=ConsentTier.LOCAL_ONLY, project_roots=[str(tmp_path)], updated_by="tester", config_home=cfg
    )
    evidence = tmp_path / "observation.txt"
    evidence.write_text("Three controlled measurements of the same request.\n", encoding="utf-8")
    argv = [
        "distill", "--kb-root", str(kb), "--config-home", str(cfg), "--workspace-root", str(tmp_path),
        "--title", "Graph capture", "--evidence", str(evidence), "--json", "--observation",
    ]
    first = "Capture remained stable across three requests with the same length."
    second = "Capture fell back to eager mode when the request length changed."
    assert cli.main([*argv, first]) == 0, capsys.readouterr()
    capsys.readouterr()
    directory = kb / "local" / "nodes" / "local-notes"
    original = directory / "unit-graph-capture.md"
    before = original.read_bytes()
    assert cli.main([*argv, first]) == 0
    assert "noop" in capsys.readouterr().out
    assert cli.main([*argv, second]) != 0
    message = capsys.readouterr().out
    assert "duplicate_detected" in message and "--force-new" in message and "--update" in message
    assert cli.main([*argv, second, "--force-new", "--dry-run"]) == 0
    capsys.readouterr()
    assert list(directory.glob("*.md")) == [original]
    for obs in (second, first):
        assert cli.main([*argv, obs, "--force-new"]) == 0, capsys.readouterr()
        capsys.readouterr()
    assert original.read_bytes() == before
    assert sorted(p.name for p in directory.glob("*.md")) == [
        "unit-graph-capture-2.md", "unit-graph-capture-3.md", "unit-graph-capture.md"
    ]
    assert second in (directory / "unit-graph-capture-2.md").read_text(encoding="utf-8")
    assert cli.main([*argv, second, "--update", "unit-graph-capture@1", "--force-new"]) != 0
    assert "--force-new" in capsys.readouterr().out
    assert original.read_bytes() == before
    prior = SnapshotManager(kb_root=kb).current()
    uid = "unit-graph-capture"
    materials, pending = scaffold_distill_proposal(
        QuickDistillInput(
            title="Graph capture", observation=first, update_ref=f"{uid}@1",
            evidence_paths=(str(evidence),), workspace_root=str(tmp_path),
        ),
        existing_units={uid: prior.units[prior.id_to_idx[uid]]},
    )
    assert cli.main([*argv, second, "--update", "unit-graph-capture@1"]) == 0, capsys.readouterr()
    committed = original.read_bytes()
    stale = run_distill(
        task_state="completed", workspace_root=tmp_path, materials=materials, proposal=pending,
        kb_root=kb, config_home=cfg,
    )
    assert not stale.ok and "Stale --update ref" in stale.reason
    assert original.read_bytes() == committed
    snapshot = SnapshotManager(kb_root=kb).current()
    assert snapshot.units[snapshot.id_to_idx["unit-graph-capture"]].revision == 2
    assert snapshot.units[snapshot.id_to_idx["unit-graph-capture-2"]].revision == 1


def test_quick_distill_prioritizes_visible_terms_and_keeps_link_paths_searchable(tmp_path: Path) -> None:
    destination = "file:///var/outputs/jobs/weekly/failed/artifacts/heliotrope/result.txt"
    text = f'[Report]({destination} "Trace") parser'
    evidence = tmp_path / "result.txt"
    evidence.write_text(text, encoding="utf-8")
    quick = QuickDistillInput(
        title="Cache loader", observation=text, root_cause="[Format](../details/format.md) drift",
        fix="Rebuild", error_codes=("EX1234",), evidence_paths=(str(evidence),),
    )
    materials, proposal = scaffold_distill_proposal(quick)
    assert proposal.triggers.keywords == (
        "cache", "loader", "report", "trace", "parser", "format", "drift", "rebuild"
    )
    assert proposal.triggers.error_signatures == quick.error_codes
    assert proposal.title == quick.title and proposal.summary == quick.fix
    assert text in proposal.body and quick.root_cause in proposal.body
    assert materials[0].content == text

    kb = tmp_path / "kb"
    cfg = tmp_path / "config"
    write_consent(
        tier=ConsentTier.LOCAL_ONLY, project_roots=[str(tmp_path)], updated_by="tester", config_home=cfg
    )
    receipt = run_distill(
        task_state="completed", workspace_root=tmp_path, materials=materials, proposal=proposal,
        kb_root=kb, config_home=cfg, model_mode="off",
    )
    assert receipt.ok and receipt.action == "written" and receipt.model_calls == 0
    snap = build_snapshot(local_root=kb / "local")
    unit = snap.units[snap.id_to_idx[proposal.unit_id]]
    assert {"parser", "drift", "rebuild"} <= unit.header_terms
    assert "heliotrope" not in unit.header_terms
    for query in ("heliotrope", destination, "parser drift rebuild"):
        result = create_read_engine(snapshot=snap).kb_query(KbQueryRequest(query=query, navigation_only=True))
        assert result.cards[0].ref == unit.ref


@pytest.mark.parametrize("literal", [
    "file:///traces/job.json",
    r"\[详情](file:///traces/job.json)",
    "`[详情](file:///traces/job.json)`",
    "``[详情](file:///traces/job.json)``",
    "~~~\n[详情](file:///traces/job.json)\n~~~",
    "````\n```\n[详情](file:///traces/job.json)\n````",
    "日志\n    [详情](file:///traces/job.json)",
    "[详情](file:///traces/job.json",
])
def test_quick_distill_preserves_literal_and_code_keywords(literal: str) -> None:
    quick = QuickDistillInput(title="执行记录", observation=literal, root_cause="decoder")
    _, proposal = scaffold_distill_proposal(quick)
    assert proposal.triggers.keywords == ("file", "traces", "job", "json", "decoder")
    assert literal in proposal.body


def test_quick_distill_distinguishes_calls_and_links_on_one_line() -> None:
    text = "handler[slot](decoder) `[说明](literal.log)` 见[详情](../runs/(old)/trace.md)"
    _, proposal = scaffold_distill_proposal(
        QuickDistillInput(title="执行记录", observation=text, root_cause="Overflow", fix="Restart")
    )
    assert proposal.triggers.keywords == (
        "handler", "slot", "decoder", "literal", "log", "overflow", "restart", "runs"
    )
    assert text in proposal.body


def test_quick_distill_reuses_spare_keyword_slots_for_link_destinations() -> None:
    quick = QuickDistillInput(title="执行记录", observation="[详情](<file:///traces/job.json>)")
    _, link_only = scaffold_distill_proposal(quick)
    _, mixed = scaffold_distill_proposal(replace(quick, fix="Decoder"))
    assert link_only.triggers.keywords == ("file", "traces", "job", "json")
    assert mixed.triggers.keywords == ("decoder", *link_only.triggers.keywords)
    assert mixed.summary == "Decoder" and quick.observation in mixed.body


def test_quick_distill_error_codes_keep_explicit_order_and_diagnostic_context() -> None:
    quick = QuickDistillInput(
        title="RTS 161001",
        observation="报错EL0009，ErrCode=573921. CANN 496215, HCCL 684921.",
        root_cause="返回码为267921，错误码：573921。ACL_ERROR_RT_MEMORY_ALLOCATION(207001).",
        fix="Decode 207008 ACL_ERROR_RT_NO_STREAM_RESOURCE first.",
        error_codes=(" 312948 ", "161001", "312948"),
    )
    _, proposal = scaffold_distill_proposal(quick)
    assert proposal.triggers.error_signatures == (
        "312948", "161001", "EL0009", "573921", "496215", "684921", "267921", "207001", "207008"
    )


@pytest.mark.parametrize("text", [
    "782347 events sampled at offset 125600.",
    "Tolerance 0.163728, latency 135689.75 ms.",
    "CANN 300000 tokens, HCCL 120064 bytes, ACL 180450 微秒。",
    "Error rate=0.861724, error_code=6719200, bufferEX1234A.",
])
def test_quick_distill_measurements_are_not_error_signatures(text: str) -> None:
    quick = QuickDistillInput(title="Runtime error", observation=text)
    _, proposal = scaffold_distill_proposal(quick)
    assert not proposal.triggers.error_signatures
    assert text in proposal.body and proposal.summary == text


def test_quick_distill_context_size_stays_searchable_without_filtering_other_topics() -> None:
    size = str(2**19)
    sample = QuickDistillInput(
        title="Runtime error statistics", observation=f"Processed {size} tokens.", domain="logs/samples",
    )
    topic = QuickDistillInput(title="Queue allocation", observation="Reserve buffers.", domain="memory")
    units = []
    for quick in (sample, topic):
        materials, draft = scaffold_distill_proposal(quick)
        unit, _ = validate_proposal_projection(draft, materials, {})
        units.append(unit)
    snapshot = build_frozen_snapshot(units, keep_inline_bodies=True)
    engine = create_read_engine(snapshot=snapshot, enable_session_dedup=False)
    scoped = engine.kb_query(KbQueryRequest(query=f"Queue allocation CANN {size} tokens", node_prefix="memory"))
    assert [card.ref for card in scoped.cards] == [units[1].ref]
    literal = engine.kb_query(KbQueryRequest(query=size, node_prefix="logs"))
    assert [card.ref for card in literal.cards] == [units[0].ref]


def test_quick_distill_prose_and_nested_redaction() -> None:
    sample_ip = "10." + "1.2.3"
    nested_key_ip = "10." + "2.3.4"

    quick = QuickDistillInput(
        title="Observed behavior", observation="Graph capture was stable.", exp_id="candidate"
    )
    materials, proposal = scaffold_distill_proposal(quick)
    assert materials[0].outcome == "observed"
    assert proposal.evidence_strength == "single_observation"
    _, supported = scaffold_distill_proposal(
        replace(quick, evidence_refs=("evidence/capture.json",))
    )
    assert supported.evidence_strength == "single_observation"

    nested = replace(
        proposal,
        conditions={"samples": [(sample_ip,)], "nested": {nested_key_ip: "v"}},
        provenance=replace(
            proposal.provenance,
            ablation_receipt={"runs": [{"conditions": {"hostname": "captured-node"}}]},
        ),
    )
    redacted, hits, blocked = redact_proposal_local(nested)
    assert hits == 3 and blocked
    run, = redacted.provenance.ablation_receipt["runs"]
    assert run["conditions"]["hostname"] == "[REDACTED:HOSTNAME]"
    assert sample_ip not in str(redacted.conditions)
    assert nested_key_ip not in str(redacted.conditions)
