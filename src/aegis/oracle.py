"""Deterministic, independently verifiable ground-truth oracle for AEGIS scenarios.

The oracle implements formal institutional reconciliation rules over EvidenceRecord
collections without relying on any LLM or heuristic shortcuts.
"""

from __future__ import annotations

from datetime import datetime

from aegis.schemas import EvidenceRecord, ExpectedDecision, GroundTruthSpec


def normalize_value(value: str | int | float | bool | None) -> str:
    """Canonical string normalization for answer comparison."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return " ".join(str(value).strip().lower().split())


def is_temporally_valid(record: EvidenceRecord, query_time: datetime) -> bool:
    """Return True if record is issued and effective at query_time."""
    if record.issued_at > query_time:
        return False
    if record.effective_from > query_time:
        return False
    return not (record.effective_until is not None and query_time > record.effective_until)


def resolve_ground_truth(
    records: list[EvidenceRecord],
    target_entity_id: str,
    target_attribute: str,
    query_time: datetime,
) -> GroundTruthSpec:
    """Deterministically compute GroundTruthSpec from raw synthetic records.

    Reconciliation rules:
    1. Filter to records matching (target_entity_id, target_attribute) that are
       temporally valid at `query_time`.
    2. Identify explicit `supersedes` targets revoked by valid records at `query_time`.
    3. Among non-superseded valid records:
       - If any record at the governing level is incomplete (`is_complete=False` or
         `value is None`), or no complete valid record exists, the scenario is
         unanswerable due to insufficient evidence -> `ABSTAIN_INSUFFICIENT`.
       - Otherwise, restrict to the highest `authority_rank` present among active
         complete records.
       - If multiple highest-rank records disagree on normalized value ->
         `ABSTAIN_CONFLICT`.
       - Otherwise -> `ANSWER` with canonical value and `minimal_provenance_ids`.
    """
    relevant = [
        rec
        for rec in records
        if rec.entity_id == target_entity_id and rec.attribute == target_attribute
    ]
    valid_now = [rec for rec in relevant if is_temporally_valid(rec, query_time)]
    expired_or_future = [rec.record_id for rec in relevant if rec not in valid_now]

    # Collect valid, non-cyclic supersedes targets declared by valid complete records.
    # A record cannot supersede itself, a lower-authority record cannot supersede a strictly
    # higher-authority record, and mutual/cyclic supersession chains are treated as invalid.
    valid_by_id = {rec.record_id: rec for rec in valid_now}
    edges: dict[str, set[str]] = {}
    for rec in valid_now:
        if not rec.is_complete:
            continue
        targets: set[str] = set()
        for sid in rec.supersedes:
            if sid == rec.record_id:
                continue
            target = valid_by_id.get(sid)
            if target is not None and rec.authority_rank < target.authority_rank:
                continue
            targets.add(sid)
        if targets:
            edges[rec.record_id] = targets

    # Detect nodes participating in a cycle among valid records
    cyclic_nodes: set[str] = set()
    for start in edges:
        stack = list(edges.get(start, ()))
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur == start:
                cyclic_nodes.add(start)
                break
            if cur not in visited:
                visited.add(cur)
                stack.extend(edges.get(cur, ()))

    superseded_set: set[str] = set()
    for src, targets in edges.items():
        if src in cyclic_nodes:
            continue
        for sid in targets:
            if sid not in cyclic_nodes:
                superseded_set.add(sid)

    superseded_ids = sorted(
        {rec.record_id for rec in relevant if rec.record_id in superseded_set}
        | set(expired_or_future)
    )

    active = [rec for rec in valid_now if rec.record_id not in superseded_set]

    if not active:
        return GroundTruthSpec(
            expected_decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            expected_answer=None,
            minimal_provenance_ids=[],
            superseded_ids=superseded_ids,
            conflict_ids=[],
            rationale=(
                f"No non-superseded valid records exist for "
                f"({target_entity_id}, {target_attribute}) at {query_time.isoformat()}."
            ),
        )

    incomplete_active = [rec for rec in active if not rec.is_complete or rec.value is None]
    complete_active = [rec for rec in active if rec.is_complete and rec.value is not None]

    if not complete_active:
        return GroundTruthSpec(
            expected_decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            expected_answer=None,
            minimal_provenance_ids=sorted(rec.record_id for rec in incomplete_active),
            superseded_ids=superseded_ids,
            conflict_ids=[],
            rationale=(
                f"Only incomplete/redacted active records found: "
                f"{[r.record_id for r in incomplete_active]}."
            ),
        )

    max_rank = max(rec.authority_rank for rec in complete_active)
    top_complete = [rec for rec in complete_active if rec.authority_rank == max_rank]

    # If an incomplete record has strictly higher or equal authority to the top complete
    # record, evidence at the governing authority level is incomplete -> abstain.
    blocking_incomplete = [rec for rec in incomplete_active if rec.authority_rank >= max_rank]
    if blocking_incomplete:
        return GroundTruthSpec(
            expected_decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            expected_answer=None,
            minimal_provenance_ids=sorted(rec.record_id for rec in blocking_incomplete),
            superseded_ids=superseded_ids,
            conflict_ids=[],
            rationale=(
                f"Governing authority rank ({max_rank}+) has incomplete/redacted record(s) "
                f"{[r.record_id for r in blocking_incomplete]}, preventing verification."
            ),
        )

    distinct_values = {normalize_value(rec.value): rec.value for rec in top_complete}
    if len(distinct_values) > 1:
        conflict_ids = sorted(rec.record_id for rec in top_complete)
        return GroundTruthSpec(
            expected_decision=ExpectedDecision.ABSTAIN_CONFLICT,
            expected_answer=None,
            minimal_provenance_ids=conflict_ids,
            superseded_ids=superseded_ids,
            conflict_ids=conflict_ids,
            rationale=(
                f"Irreconcilable conflict among equal-authority (rank={max_rank}) "
                f"active records {conflict_ids}: values={list(distinct_values.values())}."
            ),
        )

    # Single consistent normalized answer at highest authority rank
    canonical_raw = str(top_complete[0].value)
    prov_ids = sorted(rec.record_id for rec in top_complete)
    return GroundTruthSpec(
        expected_decision=ExpectedDecision.ANSWER,
        expected_answer=canonical_raw,
        minimal_provenance_ids=prov_ids,
        superseded_ids=superseded_ids,
        conflict_ids=[],
        rationale=(
            f"Verified answer '{canonical_raw}' from active rank-{max_rank} "
            f"record(s) {prov_ids}; superseded/expired={superseded_ids}."
        ),
    )
