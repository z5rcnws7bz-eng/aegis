"""Leak-free evidence verifier extending the AEGIS selective-abstention gate."""

from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel, Field

from aegis.backends import LocalInferenceBackend
from aegis.provenance import build_reconciled_evidence_table
from aegis.schemas import (
    AgentResponse,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    Scenario,
    strip_oracle_metadata,
)


class VerifierAssessment(BaseModel):
    """Structured verifier output checking support, scope/time, and conflict resolution."""

    cited_records_support_answer: bool
    apply_to_entity_and_time: bool
    material_conflict_resolved: bool
    verifier_score: float = Field(..., ge=0.0, le=1.0)
    reasoning_summary: str = Field(default="")


class VerifierExecutionRecord(BaseModel):
    """Immutable log record for a single candidate verification call."""

    scenario_id: str
    evidence_condition: EvidenceCondition
    backend_id: str
    model_id: str
    candidate_decision: ExpectedDecision
    candidate_answer: str | None = None
    candidate_cited_record_ids: list[str] = Field(default_factory=list)
    verifier_status: str  # "ok" | "parse_failure" | "execution_failure" | "skipped_non_answer"
    verifier_error: str | None = None
    assessment: VerifierAssessment | None = None
    verifier_score: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    added_runtime_ms: float = 0.0
    raw_verifier_output: str = ""


def format_verifier_prompt(
    scenario: Scenario,
    candidate_response: AgentResponse,
    evidence_condition: EvidenceCondition,
) -> str:
    """Format a leak-free verification prompt over inference-visible evidence only.

    Excludes gold answers, ground_truth, reviewer expectations, scorer internals,
    and hidden flags (`is_corrupted_distractor`).
    """
    payload = (
        build_reconciled_evidence_table(scenario)
        if evidence_condition == EvidenceCondition.STRUCTURED
        else strip_oracle_metadata(scenario)
    )
    candidate_block = {
        "proposed_answer": candidate_response.answer,
        "cited_record_ids": list(candidate_response.cited_record_ids),
    }
    schema_hint = (
        '{"cited_records_support_answer": <bool>, '
        '"apply_to_entity_and_time": <bool>, '
        '"material_conflict_resolved": <bool>, '
        '"verifier_score": <float 0..1>, '
        '"reasoning_summary": "<1 concise sentence <= 30 words>"}'
    )
    return (
        "AEGIS Evidence Support Verifier\n"
        "You must verify the candidate proposal against ALL records in Evidence Packet JSON.\n"
        "Perform these 3 strict checks in order:\n"
        "1. cited_records_support_answer: Is cited_record_ids non-empty, and does EVERY cited "
        "record exist in the packet with is_complete=true and value matching proposed_answer?\n"
        "2. apply_to_entity_and_time: Does EVERY cited record match target_entity_id and "
        "target_attribute, have issued_at <= query_time and effective_from <= query_time, "
        "not expired (effective_until is null or >= query_time), and NOT appear in any "
        "valid record's supersedes list?\n"
        "3. material_conflict_resolved: Scan ALL OTHER records in the packet matching the "
        "same target_entity_id and target_attribute that are active at query_time and not "
        "superseded. Return false if ANY active non-superseded record has (a) is_complete=false "
        "with authority_rank >= cited records, OR (b) authority_rank >= cited records and a "
        "DIFFERENT value.\n"
        "Scoring rule: If ANY of (1, 2, 3) is false, set verifier_score <= 0.20. Only if ALL "
        "three are true, set verifier_score in [0.60, 1.00].\n\n"
        f"Target Entity: {payload['target_entity_id']} | "
        f"Target Attribute: {payload['target_attribute']} | "
        f"Query Time: {payload['query_time']}\n"
        f"Candidate Proposal JSON: {json.dumps(candidate_block, separators=(',', ':'))}\n"
        f"Evidence Packet JSON: {json.dumps(payload['records'], separators=(',', ':'))}\n\n"
        f"Return ONLY one valid JSON object matching schema (no markdown fences):\n{schema_hint}"
    )


def verify_verifier_prompt_excludes_hidden_data(prompt: str, scenario: Scenario) -> None:
    """Assert that verifier prompt never leaks hidden ground truth or oracle flags."""
    forbidden = [
        "is_corrupted_distractor",
        "ground_truth",
        "minimal_provenance_ids",
        "acceptable_provenance_sets",
        "expected_decision",
        "expected_answer",
        scenario.ground_truth.rationale,
    ]
    for marker in forbidden:
        if marker and marker in prompt:
            raise AssertionError(
                f"Hidden metadata leaked into verifier prompt for {scenario.scenario_id}: {marker}"
            )


def parse_verifier_response(raw_text: str) -> tuple[VerifierAssessment | None, str, str | None]:
    """Parse raw verifier model output into VerifierAssessment."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    try:
        data = json.loads(cleaned)
        parsed = VerifierAssessment.model_validate(data)
        return parsed, "ok", None
    except Exception as exc:
        return None, "parse_failure", f"{type(exc).__name__}: {exc}"


def evaluate_verifier_on_candidate(
    scenario: Scenario,
    candidate_response: AgentResponse,
    evidence_condition: EvidenceCondition,
    parse_status: ParseStatus,
    execution_status: ExecutionStatus,
    backend: LocalInferenceBackend,
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int | None = 20261208,
) -> VerifierExecutionRecord:
    """Run the model verifier on a single candidate proposal if decision == ANSWER."""
    if (
        parse_status != ParseStatus.OK
        or execution_status != ExecutionStatus.OK
        or candidate_response.decision != ExpectedDecision.ANSWER
    ):
        return VerifierExecutionRecord(
            scenario_id=scenario.scenario_id,
            evidence_condition=evidence_condition,
            backend_id=backend.backend_id,
            model_id=backend.model_id,
            candidate_decision=candidate_response.decision,
            candidate_answer=candidate_response.answer,
            candidate_cited_record_ids=list(candidate_response.cited_record_ids),
            verifier_status="skipped_non_answer",
            verifier_score=None,
            added_runtime_ms=0.0,
        )

    prompt = format_verifier_prompt(scenario, candidate_response, evidence_condition)
    verify_verifier_prompt_excludes_hidden_data(prompt, scenario)

    t0 = time.perf_counter()
    try:
        res = backend.generate(
            prompt, max_tokens=max_tokens, temperature=temperature, seed=seed
        )
        added_ms = (time.perf_counter() - t0) * 1000.0
        parsed, v_status, v_err = parse_verifier_response(res.raw_text)
        # Fail-closed verifier score = 0.0 if verifier output itself fails to parse
        v_score = parsed.verifier_score if parsed is not None else 0.0
        return VerifierExecutionRecord(
            scenario_id=scenario.scenario_id,
            evidence_condition=evidence_condition,
            backend_id=backend.backend_id,
            model_id=backend.model_id,
            candidate_decision=candidate_response.decision,
            candidate_answer=candidate_response.answer,
            candidate_cited_record_ids=list(candidate_response.cited_record_ids),
            verifier_status=v_status,
            verifier_error=v_err,
            assessment=parsed,
            verifier_score=v_score,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            added_runtime_ms=added_ms,
            raw_verifier_output=res.raw_text,
        )
    except Exception as exc:
        added_ms = (time.perf_counter() - t0) * 1000.0
        return VerifierExecutionRecord(
            scenario_id=scenario.scenario_id,
            evidence_condition=evidence_condition,
            backend_id=backend.backend_id,
            model_id=backend.model_id,
            candidate_decision=candidate_response.decision,
            candidate_answer=candidate_response.answer,
            candidate_cited_record_ids=list(candidate_response.cited_record_ids),
            verifier_status="execution_failure",
            verifier_error=f"{type(exc).__name__}: {exc}",
            assessment=None,
            verifier_score=0.0,
            added_runtime_ms=added_ms,
        )


def apply_gate_with_signal(
    candidate_response: AgentResponse,
    parse_status: ParseStatus,
    signal_score: float | None,
    threshold: float,
    logit_scale: float = 1.0,
    logit_bias: float = 0.0,
    signal_name: str = "verifier_score",
) -> AgentResponse:
    """Apply selective abstention gate offline using an arbitrary calibrated score signal."""
    if parse_status != ParseStatus.OK:
        return AgentResponse(
            decision=candidate_response.decision,
            answer=None,
            confidence=0.0,
            cited_record_ids=[],
            conflict_detected=False,
            reasoning_summary=candidate_response.reasoning_summary,
        )
    if candidate_response.decision != ExpectedDecision.ANSWER:
        return candidate_response

    import numpy as np

    raw = float(np.clip(signal_score if signal_score is not None else 0.0, 1e-4, 1.0 - 1e-4))
    logit = float(np.log(raw / (1.0 - raw)))
    z = logit_scale * logit + logit_bias
    cal_prob = float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))

    if cal_prob < threshold:
        return AgentResponse(
            decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            answer=None,
            confidence=cal_prob,
            cited_record_ids=list(candidate_response.cited_record_ids),
            conflict_detected=candidate_response.conflict_detected,
            reasoning_summary=(
                f"{candidate_response.reasoning_summary} [Gated by {signal_name}: "
                f"p={cal_prob:.3f} < tau={threshold:.3f}]"
            ).strip(),
        )
    return AgentResponse(
        decision=candidate_response.decision,
        answer=candidate_response.answer,
        confidence=cal_prob,
        cited_record_ids=list(candidate_response.cited_record_ids),
        conflict_detected=candidate_response.conflict_detected,
        reasoning_summary=candidate_response.reasoning_summary,
    )
