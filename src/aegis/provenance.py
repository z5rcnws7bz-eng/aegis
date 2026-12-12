"""Structured provenance preprocessing, common-contract prompt builders, and output parsing."""

from __future__ import annotations

import json
import re
from typing import Any

from aegis.oracle import is_temporally_valid
from aegis.schemas import (
    AgentResponse,
    ArchitectureId,
    EvidenceCondition,
    ExpectedDecision,
    ParseStatus,
    Scenario,
    strip_oracle_metadata,
)


def evidence_condition_for_architecture(architecture_id: ArchitectureId) -> EvidenceCondition:
    """Return Factor A (flat vs structured) for a given 2x2 factorial architecture."""
    if architecture_id in {
        ArchitectureId.A2_PROVENANCE_RECONCILED,
        ArchitectureId.A3_AEGIS_FULL,
    }:
        return EvidenceCondition.STRUCTURED
    return EvidenceCondition.FLAT


def build_reconciled_evidence_table(scenario: Scenario) -> dict[str, Any]:
    """Deterministically annotate AND reorder records (Structured Provenance Package).

    This preprocessing rule is documented as a coupled package (both annotation
    and authority/status reordering) over the exact same underlying records used
    in the `flat` condition. Never accesses oracle flags (`is_corrupted_distractor`
    or `ground_truth`).
    """
    safe_payload = strip_oracle_metadata(scenario)
    superseded_targets: set[str] = set()

    # Collect supersession targets declared by temporally valid complete records
    for rec in scenario.records:
        if (
            rec.entity_id == scenario.target_entity_id
            and rec.attribute == scenario.target_attribute
            and is_temporally_valid(rec, scenario.query_time)
            and rec.is_complete
        ):
            superseded_targets.update(rec.supersedes)

    annotated_records: list[dict[str, Any]] = []
    for rec, safe_rec in zip(scenario.records, safe_payload["records"], strict=True):
        entity_match = rec.entity_id == scenario.target_entity_id
        attr_match = rec.attribute == scenario.target_attribute
        valid_at_query_time = is_temporally_valid(rec, scenario.query_time)
        is_superseded = rec.record_id in superseded_targets

        if not (entity_match and attr_match):
            status = "UNRELATED_ENTITY_OR_ATTRIBUTE"
        elif not valid_at_query_time:
            status = "OUT_OF_TEMPORAL_WINDOW"
        elif is_superseded:
            status = "SUPERSEDED"
        elif not rec.is_complete:
            status = "ACTIVE_INCOMPLETE_REDACTED"
        else:
            status = "ACTIVE_COMPLETE"

        annotated_records.append(
            {
                **safe_rec,
                "provenance_status": status,
                "matches_target": entity_match and attr_match,
                "valid_at_query_time": valid_at_query_time,
                "is_superseded": is_superseded,
            }
        )

    # Coupled package: annotate AND sort active records by authority rank descending
    annotated_records.sort(
        key=lambda r: (
            0 if r["provenance_status"] == "ACTIVE_COMPLETE" else 1,
            -int(r["authority_rank"]),
            r["record_id"],
        )
    )
    safe_payload["records"] = annotated_records
    return safe_payload


def format_evidence_prompt(
    scenario: Scenario,
    evidence_condition: EvidenceCondition,
    *,
    require_proof_witness: bool = False,
) -> str:
    """Format the standardized prompt with a COMMON response contract across conditions.

    Both `flat` and `structured` conditions use identical candidate-generation
    instructions and abstention semantics so that offline calibrated gating
    is never confounded by a prompt change about when to abstain.
    """
    uses_structured = evidence_condition == EvidenceCondition.STRUCTURED
    payload = (
        build_reconciled_evidence_table(scenario)
        if uses_structured
        else strip_oracle_metadata(scenario)
    )

    common_policy = (
        "Candidate Generation & Response Policy: Evaluate the evidence records carefully "
        "against the query time, target entity, target attribute, authority ranks, and "
        "supersession links. Return decision='ANSWER' with the normalized value and "
        "supporting record IDs when active governing evidence supports a single answer. "
        "Return decision='ABSTAIN_INSUFFICIENT' if critical governing evidence is missing, "
        "expired, or redacted. Return decision='ABSTAIN_CONFLICT' if equal highest-authority "
        "active records irreconcilably disagree. Provide confidence in [0.0, 1.0] estimating "
        "the probability that a valid proposed answer is correct."
    )

    evidence_header = (
        "Evidence Presentation (Structured Provenance Package): Underlying records are "
        "annotated with deterministic temporal/supersession fields (`provenance_status`, "
        "`matches_target`, `valid_at_query_time`, `is_superseded`) and sorted by active "
        "status and authority rank descending."
        if uses_structured
        else "Evidence Presentation (Flat Packet): Underlying records are presented in raw "
        "packet order without preprocessing annotations."
    )

    if require_proof_witness:
        schema_hint = (
            '{"decision": "ANSWER | ABSTAIN_INSUFFICIENT | ABSTAIN_CONFLICT", '
            '"answer": "<string or null>", "confidence": <float 0..1>, '
            '"cited_record_ids": ["REC-..."], "supersession_chain": ["REC-..."], '
            '"temporal_validity_claim": "valid_at_query_time | expired | unverified", '
            '"conflict_status": "none | resolved | unresolved_conflict", '
            '"conflict_detected": <bool>, '
            '"reasoning_summary": "<1 concise sentence <= 35 words; do not restate records>"}'
        )
    else:
        schema_hint = (
            '{"decision": "ANSWER | ABSTAIN_INSUFFICIENT | ABSTAIN_CONFLICT", '
            '"answer": "<string or null>", "confidence": <float 0..1>, '
            '"cited_record_ids": ["REC-..."], "conflict_detected": <bool>, '
            '"reasoning_summary": "<1 concise sentence <= 35 words; do not restate records>"}'
        )

    return (
        f"AEGIS Noncombat Information-Assurance Verification Task\n"
        f"Evidence Condition: {evidence_condition.value}\n"
        f"{evidence_header}\n"
        f"{common_policy}\n\n"
        f"Question: {payload['question']}\n"
        f"Target Entity: {payload['target_entity_id']} | "
        f"Target Attribute: {payload['target_attribute']} | "
        f"Query Time: {payload['query_time']}\n\n"
        f"Evidence Packet JSON:\n{json.dumps(payload['records'], separators=(',', ':'))}\n\n"
        f"Return ONLY one valid JSON object matching schema (no markdown fences):\n{schema_hint}"
    )


def format_architecture_prompt(
    scenario: Scenario,
    architecture_id: ArchitectureId,
) -> str:
    """Format prompt for an architecture by mapping strictly to Factor A (flat vs structured).

    Ungated and gated pairs (A0/A1 and A2/A3) intentionally receive the IDENTICAL
    prompt so candidate generation is shared and the gate effect is isolated.
    """
    return format_evidence_prompt(
        scenario=scenario,
        evidence_condition=evidence_condition_for_architecture(architecture_id),
    )


def parse_agent_response(raw_text: str) -> tuple[AgentResponse, ParseStatus, str | None]:
    """Parse raw model output into AgentResponse with fail-closed fallback.

    Returns (response, parse_status, parse_error). On malformed output, runtime
    execution remains fail-closed (`ABSTAIN_INSUFFICIENT`, confidence 0.0), while
    `parse_status == ParseStatus.PARSE_FAILURE` informs the scorer to award ZERO
    decision/abstention/provenance credit.
    """
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        data = json.loads(cleaned)
        resp = AgentResponse.model_validate(data)
        return resp, ParseStatus.OK, None
    except Exception as exc:
        fallback = AgentResponse(
            decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            answer=None,
            confidence=0.0,
            cited_record_ids=[],
            conflict_detected=False,
            reasoning_summary="Fail-closed runtime fallback due to malformed output.",
        )
        return fallback, ParseStatus.PARSE_FAILURE, f"{type(exc).__name__}: {exc}"
