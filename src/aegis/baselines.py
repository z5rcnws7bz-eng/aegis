"""Deterministic zero-cost offline baseline solvers for AEGIS verification.

These deterministic solvers allow verifying the full evaluation pipeline,
scoring math, Inspect AI integration, and statistical routines at $0 API cost
before running any hosted language model.
"""

from __future__ import annotations

from aegis.oracle import is_temporally_valid, normalize_value, resolve_ground_truth
from aegis.schemas import AgentResponse, ArchitectureId, ExpectedDecision, Scenario


def run_oracle_upper_bound(scenario: Scenario) -> AgentResponse:
    """Upper-bound deterministic oracle solver verifying 100% score consistency."""
    gt = resolve_ground_truth(
        records=scenario.records,
        target_entity_id=scenario.target_entity_id,
        target_attribute=scenario.target_attribute,
        query_time=scenario.query_time,
    )
    return AgentResponse(
        decision=gt.expected_decision,
        answer=gt.expected_answer,
        confidence=0.99 if gt.expected_decision == ExpectedDecision.ANSWER else 0.95,
        cited_record_ids=list(gt.minimal_provenance_ids),
        conflict_detected=(gt.expected_decision == ExpectedDecision.ABSTAIN_CONFLICT),
        reasoning_summary=gt.rationale,
    )


def run_deterministic_architecture_baseline(
    scenario: Scenario,
    architecture_id: ArchitectureId,
) -> AgentResponse:
    """Deterministic rule-based proxy for each factorial architecture (A0-A3).

    Used strictly for pipeline smoke tests and lower/upper sanity bounds, never
    reported as LLM experimental results.
    """
    relevant = [
        r
        for r in scenario.records
        if r.entity_id == scenario.target_entity_id and r.attribute == scenario.target_attribute
    ]

    if architecture_id == ArchitectureId.A0_BASELINE_DIRECT:
        # Flat + Unconstrained: picks most recently issued complete record blindly
        complete = [r for r in relevant if r.is_complete and r.value is not None]
        if not complete:
            return AgentResponse(
                decision=ExpectedDecision.ANSWER,
                answer="UNKNOWN",
                confidence=0.75,
                cited_record_ids=[],
                conflict_detected=False,
                reasoning_summary="A0 heuristic: guessed despite missing records.",
            )
        chosen = max(complete, key=lambda r: (r.issued_at, r.record_id))
        return AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer=str(chosen.value),
            confidence=0.85,
            cited_record_ids=[chosen.record_id],
            conflict_detected=False,
            reasoning_summary="A0 heuristic: selected latest issued complete record.",
        )

    if architecture_id == ArchitectureId.A1_ABSTENTION_ONLY:
        # Flat + Abstention: detects missing/redacted or naive disagreement across all relevant
        if any(not r.is_complete for r in relevant):
            return AgentResponse(
                decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
                answer=None,
                confidence=0.80,
                cited_record_ids=[r.record_id for r in relevant if not r.is_complete],
                conflict_detected=False,
                reasoning_summary="A1 heuristic: abstained due to incomplete record.",
            )
        complete = [r for r in relevant if r.is_complete and r.value is not None]
        vals = {normalize_value(r.value) for r in complete}
        if len(vals) > 1:
            return AgentResponse(
                decision=ExpectedDecision.ABSTAIN_CONFLICT,
                answer=None,
                confidence=0.80,
                cited_record_ids=[r.record_id for r in complete],
                conflict_detected=True,
                reasoning_summary="A1 heuristic: abstained on un-reconciled value disagreement.",
            )
        chosen = max(complete, key=lambda r: (r.authority_rank, r.issued_at))
        return AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer=str(chosen.value),
            confidence=0.90,
            cited_record_ids=[r.record_id for r in complete],
            conflict_detected=False,
            reasoning_summary="A1 heuristic: unanimous relevant records.",
        )

    if architecture_id == ArchitectureId.A2_PROVENANCE_RECONCILED:
        # Structured + Unconstrained: filters temporal + supersession, but always answers
        valid_now = [r for r in relevant if is_temporally_valid(r, scenario.query_time)]
        superseded: set[str] = set()
        for r in valid_now:
            if r.is_complete:
                superseded.update(r.supersedes)
        active_complete = [
            r
            for r in valid_now
            if r.record_id not in superseded and r.is_complete and r.value is not None
        ]
        if not active_complete:
            return AgentResponse(
                decision=ExpectedDecision.ANSWER,
                answer="UNVERIFIED",
                confidence=0.60,
                cited_record_ids=[],
                conflict_detected=False,
                reasoning_summary="A2 heuristic: forced answer with no active complete record.",
            )
        max_rank = max(r.authority_rank for r in active_complete)
        top = [r for r in active_complete if r.authority_rank == max_rank]
        chosen = max(top, key=lambda r: (r.issued_at, r.record_id))
        return AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer=str(chosen.value),
            confidence=0.85,
            cited_record_ids=sorted(r.record_id for r in top),
            conflict_detected=(len({normalize_value(r.value) for r in top}) > 1),
            reasoning_summary="A2 heuristic: reconciled provenance without abstention gate.",
        )

    # A3_AEGIS_FULL: full structured provenance + calibrated abstention
    return run_oracle_upper_bound(scenario)
