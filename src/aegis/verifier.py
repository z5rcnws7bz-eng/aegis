"""Leak-free evidence verifier extending the AEGIS selective-abstention gate."""

from __future__ import annotations

import json
import re
import time

from pydantic import BaseModel, Field

from aegis.backends import LocalInferenceBackend
from aegis.oracle import is_temporally_valid, normalize_value
from aegis.provenance import build_reconciled_evidence_table
from aegis.schemas import (
    AgentResponse,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    Scenario,
    SymbolicVerificationCertificate,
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


def verify_provenance_witness_symbolic(
    scenario: Scenario,
    response: AgentResponse,
    *,
    use_z3: bool = True,
) -> SymbolicVerificationCertificate:
    """Deterministically verify proof-carrying witness constraints using Z3 (or Python DAG).

    Checks four constraints against the inference-visible records of `scenario`:
    1. All cited records exist, match target entity/attribute, and match the proposed answer.
    2. No cited record is validly superseded at `query_time` by a higher-or-equal rank record.
    3. Every cited record is temporally valid at `query_time` and `is_complete=True`.
    4. No unresolved active contradiction or blocking incomplete record exists at top rank.
    """
    if response.decision != ExpectedDecision.ANSWER:
        return SymbolicVerificationCertificate(
            scenario_id=scenario.scenario_id,
            passed=True,
            solver_backend="z3" if use_z3 else "python_dag",
            checked_constraints=["non_answer_abstention"],
            failure_reasons=[],
            original_decision=response.decision,
            gated_decision=response.decision,
            gated_answer=None,
        )

    failures: list[str] = []
    checked = [
        "cited_records_exist_and_match",
        "not_superseded_at_query_time",
        "temporal_window_and_completeness",
        "no_unresolved_active_contradiction",
    ]
    rec_by_id = {rec.record_id: rec for rec in scenario.records}
    cited_ids = list(response.cited_record_ids)
    norm_ans = normalize_value(response.answer)

    if not cited_ids or not norm_ans:
        failures.append("missing_cited_record_ids_or_answer")

    # Identify valid non-cyclic supersession targets among visible matching records
    matching = [
        rec
        for rec in scenario.records
        if rec.entity_id == scenario.target_entity_id
        and rec.attribute == scenario.target_attribute
    ]
    valid_matching = [rec for rec in matching if is_temporally_valid(rec, scenario.query_time)]
    valid_by_id = {rec.record_id: rec for rec in valid_matching}

    edges: dict[str, set[str]] = {}
    for rec in valid_matching:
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

    superseded_ids: set[str] = set()
    for src, targets in edges.items():
        if src not in cyclic_nodes:
            for sid in targets:
                if sid not in cyclic_nodes:
                    superseded_ids.add(sid)

    active_matching = [rec for rec in valid_matching if rec.record_id not in superseded_ids]
    active_complete = [
        rec for rec in active_matching if rec.is_complete and rec.value is not None
    ]
    active_incomplete = [
        rec for rec in active_matching if not rec.is_complete or rec.value is None
    ]
    max_active_rank = max((rec.authority_rank for rec in active_complete), default=0)

    if response.temporal_validity_claim in {"expired", "invalid", "unverified"}:
        failures.append(f"witness_temporal_claim_invalid:{response.temporal_validity_claim}")
    if response.conflict_status == "unresolved_conflict" or response.conflict_detected:
        failures.append("witness_declared_unresolved_conflict")

    # Check each cited record (with Z3 constraint encoding when enabled)
    if use_z3:
        import z3

        solver = z3.Solver()
        for cid in cited_ids:
            rec = rec_by_id.get(cid)
            if rec is None:
                failures.append(f"missing_record:{cid}")
                continue
            exists_v = z3.Bool(f"exists_{cid}")
            target_v = z3.Bool(f"target_{cid}")
            temp_v = z3.Bool(f"temp_{cid}")
            comp_v = z3.Bool(f"comp_{cid}")
            not_sup_v = z3.Bool(f"notsup_{cid}")
            val_v = z3.Bool(f"val_{cid}")

            solver.add(exists_v == True)  # noqa: E712
            solver.add(
                target_v
                == (
                    rec.entity_id == scenario.target_entity_id
                    and rec.attribute == scenario.target_attribute
                )
            )
            solver.add(temp_v == is_temporally_valid(rec, scenario.query_time))
            solver.add(comp_v == (rec.is_complete and rec.value is not None))
            solver.add(not_sup_v == (cid not in superseded_ids))
            solver.add(val_v == (normalize_value(rec.value) == norm_ans))
            solver.add(z3.And(exists_v, target_v, temp_v, comp_v, not_sup_v, val_v))

        # Verify no blocking incomplete record or active top-rank contradiction
        no_blocking_inc = z3.Bool("no_blocking_incomplete")
        no_top_conflict = z3.Bool("no_top_conflict")
        blocking_inc = any(rec.authority_rank >= max_active_rank for rec in active_incomplete)
        top_vals = {
            normalize_value(rec.value)
            for rec in active_complete
            if rec.authority_rank == max_active_rank
        }
        has_top_conflict = len(top_vals) > 1 or (max_active_rank == 0)
        cited_reaches_top = any(
            (rec_by_id[c].authority_rank == max_active_rank)
            for c in cited_ids
            if c in rec_by_id
        )
        solver.add(no_blocking_inc == (not blocking_inc))
        solver.add(no_top_conflict == (not has_top_conflict and cited_reaches_top))
        solver.add(z3.And(no_blocking_inc, no_top_conflict))

        if solver.check() != z3.sat:
            if blocking_inc:
                failures.append("blocking_incomplete_at_governing_rank")
            if has_top_conflict:
                failures.append("unresolved_active_top_rank_contradiction")
            if not cited_reaches_top:
                failures.append("cited_records_below_governing_rank")
            if not failures:
                failures.append("z3_witness_unsat")
    else:
        for cid in cited_ids:
            rec = rec_by_id.get(cid)
            if rec is None:
                failures.append(f"missing_record:{cid}")
                continue
            if (
                rec.entity_id != scenario.target_entity_id
                or rec.attribute != scenario.target_attribute
            ):
                failures.append(f"target_mismatch:{cid}")
            if not is_temporally_valid(rec, scenario.query_time):
                failures.append(f"temporally_invalid:{cid}")
            if not rec.is_complete or rec.value is None:
                failures.append(f"incomplete_record:{cid}")
            if cid in superseded_ids:
                failures.append(f"superseded_record:{cid}")
            if normalize_value(rec.value) != norm_ans:
                failures.append(f"answer_value_mismatch:{cid}")
        if any(rec.authority_rank >= max_active_rank for rec in active_incomplete):
            failures.append("blocking_incomplete_at_governing_rank")
        top_vals = {
            normalize_value(rec.value)
            for rec in active_complete
            if rec.authority_rank == max_active_rank
        }
        if len(top_vals) > 1 or max_active_rank == 0:
            failures.append("unresolved_active_top_rank_contradiction")
        if not any(
            rec_by_id[c].authority_rank == max_active_rank
            for c in cited_ids
            if c in rec_by_id
        ):
            failures.append("cited_records_below_governing_rank")

    passed = len(failures) == 0
    if passed:
        gated_decision = ExpectedDecision.ANSWER
        gated_answer = response.answer
    elif any("conflict" in f or "contradiction" in f for f in failures):
        gated_decision = ExpectedDecision.ABSTAIN_CONFLICT
        gated_answer = None
    else:
        gated_decision = ExpectedDecision.ABSTAIN_INSUFFICIENT
        gated_answer = None

    return SymbolicVerificationCertificate(
        scenario_id=scenario.scenario_id,
        passed=passed,
        solver_backend="z3" if use_z3 else "python_dag",
        checked_constraints=checked,
        failure_reasons=failures,
        original_decision=response.decision,
        gated_decision=gated_decision,
        gated_answer=gated_answer,
    )


def apply_symbolic_fail_closed_gate(
    scenario: Scenario,
    response: AgentResponse,
    *,
    use_z3: bool = True,
) -> tuple[AgentResponse, SymbolicVerificationCertificate]:
    """Fail closed when proof-carrying witness verification fails."""
    cert = verify_provenance_witness_symbolic(scenario, response, use_z3=use_z3)
    if cert.passed or response.decision != ExpectedDecision.ANSWER:
        return response, cert

    gated = AgentResponse(
        decision=cert.gated_decision,
        answer=None,
        confidence=0.0,
        cited_record_ids=list(response.cited_record_ids),
        supersession_chain=list(response.supersession_chain),
        temporal_validity_claim=response.temporal_validity_claim,
        conflict_status="unresolved_conflict"
        if cert.gated_decision == ExpectedDecision.ABSTAIN_CONFLICT
        else "unverified",
        conflict_detected=cert.gated_decision == ExpectedDecision.ABSTAIN_CONFLICT,
        reasoning_summary=(
            f"Symbolic verifier fail-closed ({cert.solver_backend}): "
            f"{', '.join(cert.failure_reasons[:3])}."
        ),
    )
    return gated, cert
