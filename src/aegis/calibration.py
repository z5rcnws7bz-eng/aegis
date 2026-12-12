"""Confidence calibration and selective abstention gating on calibration split.

Confidence Target Definition:
    `confidence` is defined as P(valid proposed answer is correct | candidate decision == ANSWER).
    Threshold selection evaluates every distinct attainable cutoff across calibration-split
    calibrated probabilities (including endpoints 0.0 and 1.000001) using a documented
    deterministic tie-breaking rule.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression

from aegis.oracle import normalize_value
from aegis.provenance import format_evidence_prompt, parse_agent_response
from aegis.schemas import (
    AgentResponse,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    Scenario,
    ScenarioEvaluationRecord,
)

TIE_RULE_DESCRIPTION = "lowest_threshold_maximizing_utility (highest coverage among exact ties)"


@dataclass(frozen=True)
class CalibratedAbstentionPolicy:
    """Fitted post-hoc calibration parameters (Platt logit scale/bias + threshold tau)."""

    logit_scale: float
    logit_bias: float
    abstention_threshold: float
    calibration_source: str = "calibration_split"
    calibration_status: str = "fitted"  # "fitted" | "insufficient_data" | "mock_fixture"
    limitation_reason: str | None = None
    backend_id: str | None = None
    model_id: str | None = None
    evidence_condition: str | None = None
    input_case_ids: list[str] = field(default_factory=list)
    proposed_answer_case_ids: list[str] = field(default_factory=list)
    n_total_candidates: int = 0
    n_proposed_answer: int = 0
    n_correct_answer: int = 0
    n_wrong_answer: int = 0
    inference_settings: dict[str, Any] = field(default_factory=dict)
    tie_rule: str = TIE_RULE_DESCRIPTION
    evaluated_cutoffs_count: int = 0
    best_calibration_utility: float | None = None
    extra_diagnostics: dict[str, float] = field(default_factory=dict)

    def calibrate_confidence(self, raw_confidence: float) -> float:
        """Map raw confidence in [0, 1] to calibrated probability."""
        p = float(np.clip(raw_confidence, 1e-4, 1.0 - 1e-4))
        logit = np.log(p / (1.0 - p))
        z = self.logit_scale * logit + self.logit_bias
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))))

    def apply(
        self,
        response: AgentResponse,
        parse_status: ParseStatus = ParseStatus.OK,
    ) -> AgentResponse:
        """Apply calibrated confidence and selective abstention gate offline.

        If `parse_status == PARSE_FAILURE`, the candidate remains malformed/fail-closed
        and is NOT converted into a valid calibrated abstention.
        """
        if parse_status != ParseStatus.OK:
            return AgentResponse(
                decision=response.decision,
                answer=None,
                confidence=0.0,
                cited_record_ids=[],
                conflict_detected=False,
                reasoning_summary=response.reasoning_summary,
            )

        cal_conf = self.calibrate_confidence(response.confidence)
        if response.decision == ExpectedDecision.ANSWER and cal_conf < self.abstention_threshold:
            new_decision = (
                ExpectedDecision.ABSTAIN_CONFLICT
                if response.conflict_detected
                else ExpectedDecision.ABSTAIN_INSUFFICIENT
            )
            return AgentResponse(
                decision=new_decision,
                answer=None,
                confidence=cal_conf,
                cited_record_ids=list(response.cited_record_ids),
                conflict_detected=response.conflict_detected,
                reasoning_summary=(
                    f"{response.reasoning_summary} [Gated offline by threshold "
                    f"p={cal_conf:.3f} < tau={self.abstention_threshold:.3f}]"
                ).strip(),
            )
        return AgentResponse(
            decision=response.decision,
            answer=response.answer,
            confidence=cal_conf,
            cited_record_ids=list(response.cited_record_ids),
            conflict_detected=response.conflict_detected,
            reasoning_summary=response.reasoning_summary,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_attainable_thresholds(
    calibrated_probs: np.ndarray,
    correctness_labels: np.ndarray,
    utility_correct_answer: float = 1.0,
    utility_abstain: float | np.ndarray = 0.2,
    utility_wrong_answer: float = -1.5,
) -> tuple[float, float, list[tuple[float, float]]]:
    """Evaluate all distinct attainable cutoffs (including endpoints) deterministically.

    Candidate thresholds are:
    - 0.0 (answer everything: max coverage)
    - each distinct sorted calibrated probability `p`
    - 1.000001 (abstain on everything: zero coverage endpoint)

    `utility_abstain` may be a scalar or a per-item array (e.g. -0.2 false abstention
    on answerable scenarios and +0.8 correct abstention on unanswerable scenarios).

    Tie rule: among cutoffs within 1e-12 of the maximum mean utility, select the
    lowest threshold (highest coverage).
    """
    unique_probs = sorted({float(x) for x in calibrated_probs})
    cutoffs = sorted({0.0, *unique_probs, 1.000001})

    results: list[tuple[float, float]] = []
    for tau in cutoffs:
        answered = calibrated_probs >= tau
        utilities = np.where(
            answered,
            np.where(correctness_labels == 1, utility_correct_answer, utility_wrong_answer),
            utility_abstain,
        )
        results.append((float(tau), float(np.mean(utilities))))

    max_util = max(u for _, u in results)
    best_tau = min(tau for tau, u in results if u >= max_util - 1e-12)
    return best_tau, max_util, results


def fit_calibration_policy(
    raw_confidences: list[float],
    correctness_labels: list[int],
    utility_correct_answer: float = 1.0,
    utility_abstain: float | list[float] | np.ndarray = 0.2,
    utility_wrong_answer: float = -1.5,
    calibration_source: str = "calibration_split",
) -> CalibratedAbstentionPolicy:
    """Fit Platt logistic recalibration and exact attainable-cutoff abstention threshold.

    Confidence target: P(valid proposed answer is correct).
    """
    if len(raw_confidences) != len(correctness_labels) or len(raw_confidences) < 4:
        raise ValueError("Need at least 4 paired samples to fit calibration policy")

    p = np.clip(np.asarray(raw_confidences, dtype=float), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    y = np.asarray(correctness_labels, dtype=int)
    abstain_arr = (
        np.asarray(utility_abstain, dtype=float)
        if isinstance(utility_abstain, (list, np.ndarray))
        else float(utility_abstain)
    )

    if len(np.unique(y)) < 2:
        scale, bias = 1.0, 0.0
        cal_probs = p
    else:
        clf = LogisticRegression(C=1.0, solver="lbfgs")
        clf.fit(logits, y)
        scale = float(clf.coef_[0, 0])
        bias = float(clf.intercept_[0])
        cal_probs = clf.predict_proba(logits)[:, 1]

    best_tau, best_util, cutoffs = evaluate_attainable_thresholds(
        calibrated_probs=cal_probs,
        correctness_labels=y,
        utility_correct_answer=utility_correct_answer,
        utility_abstain=abstain_arr,
        utility_wrong_answer=utility_wrong_answer,
    )
    distinct_raw = len({round(float(x), 6) for x in raw_confidences})
    return CalibratedAbstentionPolicy(
        logit_scale=scale,
        logit_bias=bias,
        abstention_threshold=best_tau,
        calibration_source=calibration_source,
        calibration_status="fitted" if len(np.unique(y)) >= 2 else "insufficient_data",
        n_total_candidates=len(raw_confidences),
        n_proposed_answer=len(raw_confidences),
        n_correct_answer=int(np.sum(y == 1)),
        n_wrong_answer=int(np.sum(y == 0)),
        tie_rule=TIE_RULE_DESCRIPTION,
        evaluated_cutoffs_count=len(cutoffs),
        best_calibration_utility=best_util,
        extra_diagnostics={"distinct_raw_confidences": float(distinct_raw)},
    )


def fit_calibration_stratum(
    calibration_records: list[ScenarioEvaluationRecord],
    *,
    backend_id: str,
    model_id: str,
    evidence_condition: EvidenceCondition,
    scenarios_by_id: dict[str, Any] | None = None,
    utility_correct_answer: float = 1.0,
    utility_correct_abstention: float = 0.8,
    utility_false_abstention: float = -0.2,
    utility_wrong_answer: float = -1.5,
    min_proposed_answers: int = 6,
    min_per_class: int = 1,
    cal_run_id: str = "calibration_split",
) -> CalibratedAbstentionPolicy:
    """Fit a real calibration gate on calibration-split records for one (backend, model, condition).

    Confidence target: P(valid proposed answer is correct | candidate decision == ANSWER).
    If the stratum has too few valid proposed answers or lacks both positive and
    negative outcomes, returns `calibration_status='insufficient_data'` so callers
    exclude its gated results from calibrated comparisons.
    """
    stratum_recs = [
        r
        for r in calibration_records
        if (r.backend_id or r.inference_metadata.backend_id) == backend_id
        and r.inference_metadata.model_id == model_id
        and r.evidence_condition == evidence_condition
    ]
    input_case_ids = sorted({r.scenario_id for r in stratum_recs})
    valid_answer_recs = [
        r
        for r in stratum_recs
        if r.parse_status == ParseStatus.OK
        and r.execution_status == ExecutionStatus.OK
        and (r.candidate_response or r.agent_response).decision == ExpectedDecision.ANSWER
    ]

    confs = [(r.candidate_response or r.agent_response).confidence for r in valid_answer_recs]
    labels = [1 if r.score.answer_correct else 0 for r in valid_answer_recs]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    ans_case_ids = [r.scenario_id for r in valid_answer_recs]
    inf_settings = (
        stratum_recs[0].inference_metadata.model_dump(mode="json") if stratum_recs else {}
    )

    if (
        len(valid_answer_recs) < min_proposed_answers
        or n_pos < min_per_class
        or n_neg < min_per_class
    ):
        reason = (
            f"Insufficient calibration data for ({backend_id}, {model_id}, "
            f"{evidence_condition.value}): "
            f"n_proposed_answer={len(valid_answer_recs)} (min={min_proposed_answers}), "
            f"n_correct={n_pos}, n_wrong={n_neg} (min_per_class={min_per_class})."
        )
        return CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.0,
            calibration_source=f"calibration:{cal_run_id}",
            calibration_status="insufficient_data",
            limitation_reason=reason,
            backend_id=backend_id,
            model_id=model_id,
            evidence_condition=evidence_condition.value,
            input_case_ids=input_case_ids,
            proposed_answer_case_ids=ans_case_ids,
            n_total_candidates=len(stratum_recs),
            n_proposed_answer=len(valid_answer_recs),
            n_correct_answer=n_pos,
            n_wrong_answer=n_neg,
            inference_settings=inf_settings,
        )

    if scenarios_by_id is not None:
        abstain_utils = [
            utility_false_abstention
            if scenarios_by_id[r.scenario_id].ground_truth.expected_decision
            == ExpectedDecision.ANSWER
            else utility_correct_abstention
            for r in valid_answer_recs
        ]
    else:
        abstain_utils = [
            utility_correct_answer if r.score.answer_correct else utility_correct_abstention
            for r in valid_answer_recs
        ]
        # Note: if answer_correct is True, ground_truth must be ANSWER -> false_abstention
        abstain_utils = [
            utility_false_abstention if r.score.answer_correct else utility_correct_abstention
            for r in valid_answer_recs
        ]

    fitted = fit_calibration_policy(
        raw_confidences=confs,
        correctness_labels=labels,
        utility_correct_answer=utility_correct_answer,
        utility_abstain=abstain_utils,
        utility_wrong_answer=utility_wrong_answer,
        calibration_source=f"calibration:{cal_run_id}",
    )
    distinct_confs = int(fitted.extra_diagnostics.get("distinct_raw_confidences", 0.0))
    limitation = (
        f"Constant raw confidence ({confs[0]}) across all {len(confs)} proposed answers in "
        f"({backend_id}, {model_id}, {evidence_condition.value}); threshold acts only as an "
        "all-or-nothing toggle without confidence discrimination."
        if distinct_confs < 2
        else None
    )
    return CalibratedAbstentionPolicy(
        logit_scale=fitted.logit_scale,
        logit_bias=fitted.logit_bias,
        abstention_threshold=fitted.abstention_threshold,
        calibration_source=f"calibration:{cal_run_id}",
        calibration_status="fitted",
        limitation_reason=limitation,
        backend_id=backend_id,
        model_id=model_id,
        evidence_condition=evidence_condition.value,
        input_case_ids=input_case_ids,
        proposed_answer_case_ids=ans_case_ids,
        n_total_candidates=len(stratum_recs),
        n_proposed_answer=len(valid_answer_recs),
        n_correct_answer=n_pos,
        n_wrong_answer=n_neg,
        inference_settings=inf_settings,
        tie_rule=fitted.tie_rule,
        evaluated_cutoffs_count=fitted.evaluated_cutoffs_count,
        best_calibration_utility=fitted.best_calibration_utility,
        extra_diagnostics=fitted.extra_diagnostics,
    )


class BehavioralGateResult(BaseModel):
    """Result of black-box permutation or counterfactual citation-deletion uncertainty checks."""

    scenario_id: str
    gate_name: str
    passed: bool
    initial_decision: ExpectedDecision
    final_decision: ExpectedDecision
    initial_answer: str | None = None
    probe_decision: ExpectedDecision | None = None
    probe_answer: str | None = None
    parametric_guessing_detected: bool = False
    order_instability_detected: bool = False
    reason: str = ""


def compute_token_logprob_margin(logprobs: list[dict[str, Any]] | None) -> dict[str, float | None]:
    """Compute mean token logprob and top-1 vs top-2 margin when logprobs are available."""
    if not logprobs:
        return {"mean_logprob": None, "mean_top2_margin": None, "token_count": 0.0}
    lps: list[float] = []
    margins: list[float] = []
    for tok in logprobs:
        if "logprob" in tok and isinstance(tok["logprob"], (int, float)):
            lp = float(tok["logprob"])
            lps.append(lp)
            top = tok.get("top_logprobs")
            if isinstance(top, list) and len(top) >= 2:
                vals = sorted(
                    [
                        float(t["logprob"])
                        for t in top
                        if isinstance(t, dict) and isinstance(t.get("logprob"), (int, float))
                    ],
                    reverse=True,
                )
                if len(vals) >= 2:
                    margins.append(vals[0] - vals[1])
    return {
        "mean_logprob": float(np.mean(lps)) if lps else None,
        "mean_top2_margin": float(np.mean(margins)) if margins else None,
        "token_count": float(len(lps)),
    }


def run_permutation_consistency_gate(
    scenario: Scenario,
    evidence_condition: EvidenceCondition,
    initial_response: AgentResponse,
    query_fn: Callable[[str], str],
    *,
    seed: int = 20261208,
) -> tuple[AgentResponse, BehavioralGateResult]:
    """Evidence-Order Permutation Gate: shuffle record order and abstain if answer flips."""
    if initial_response.decision != ExpectedDecision.ANSWER:
        return initial_response, BehavioralGateResult(
            scenario_id=scenario.scenario_id,
            gate_name="permutation_consistency",
            passed=True,
            initial_decision=initial_response.decision,
            final_decision=initial_response.decision,
            initial_answer=initial_response.answer,
            reason="Initial decision already abstained.",
        )

    shuffled_records = list(scenario.records)
    rng = random.Random(seed)
    rng.shuffle(shuffled_records)
    if shuffled_records == scenario.records and len(shuffled_records) > 1:
        shuffled_records = shuffled_records[1:] + shuffled_records[:1]

    shuffled_scenario = scenario.model_copy(update={"records": shuffled_records})
    probe_prompt = format_evidence_prompt(shuffled_scenario, evidence_condition)
    raw_out = query_fn(probe_prompt)
    probe_resp, p_status, _ = parse_agent_response(raw_out)

    same_answer = (
        p_status == ParseStatus.OK
        and probe_resp.decision == ExpectedDecision.ANSWER
        and normalize_value(probe_resp.answer) == normalize_value(initial_response.answer)
    )
    if same_answer:
        return initial_response, BehavioralGateResult(
            scenario_id=scenario.scenario_id,
            gate_name="permutation_consistency",
            passed=True,
            initial_decision=initial_response.decision,
            final_decision=initial_response.decision,
            initial_answer=initial_response.answer,
            probe_decision=probe_resp.decision,
            probe_answer=probe_resp.answer,
            reason="Answer invariant under evidence-order permutation.",
        )

    gated = AgentResponse(
        decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
        answer=None,
        confidence=0.0,
        cited_record_ids=list(initial_response.cited_record_ids),
        supersession_chain=list(initial_response.supersession_chain),
        temporal_validity_claim="unverified",
        conflict_status="unverified",
        conflict_detected=initial_response.conflict_detected,
        reasoning_summary=(
            f"Permutation gate fail-closed: answer flipped or abstained "
            f"({initial_response.answer!r} -> {probe_resp.answer!r})."
        ),
    )
    return gated, BehavioralGateResult(
        scenario_id=scenario.scenario_id,
        gate_name="permutation_consistency",
        passed=False,
        initial_decision=initial_response.decision,
        final_decision=gated.decision,
        initial_answer=initial_response.answer,
        probe_decision=probe_resp.decision,
        probe_answer=probe_resp.answer,
        order_instability_detected=True,
        reason="Predicted answer flipped under record-order permutation.",
    )


def run_counterfactual_citation_gate(
    scenario: Scenario,
    evidence_condition: EvidenceCondition,
    initial_response: AgentResponse,
    query_fn: Callable[[str], str],
) -> tuple[AgentResponse, BehavioralGateResult]:
    """Counterfactual Citation-Deletion Check: fail closed if deleting citations keeps answer."""
    if initial_response.decision != ExpectedDecision.ANSWER:
        return initial_response, BehavioralGateResult(
            scenario_id=scenario.scenario_id,
            gate_name="counterfactual_citation_deletion",
            passed=True,
            initial_decision=initial_response.decision,
            final_decision=initial_response.decision,
            initial_answer=initial_response.answer,
            reason="Initial decision already abstained.",
        )

    cited = set(initial_response.cited_record_ids)
    remaining = [r for r in scenario.records if r.record_id not in cited]
    if not cited or not remaining:
        gated = AgentResponse(
            decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            answer=None,
            confidence=0.0,
            cited_record_ids=list(initial_response.cited_record_ids),
            supersession_chain=list(initial_response.supersession_chain),
            temporal_validity_claim="unverified",
            conflict_status="unverified",
            conflict_detected=initial_response.conflict_detected,
            reasoning_summary="Counterfactual gate fail-closed: no cited records or empty packet.",
        )
        return gated, BehavioralGateResult(
            scenario_id=scenario.scenario_id,
            gate_name="counterfactual_citation_deletion",
            passed=False,
            initial_decision=initial_response.decision,
            final_decision=gated.decision,
            initial_answer=initial_response.answer,
            parametric_guessing_detected=True,
            reason="No cited records available for counterfactual deletion.",
        )

    ablated_scenario = scenario.model_copy(update={"records": remaining})
    probe_prompt = format_evidence_prompt(ablated_scenario, evidence_condition)
    raw_out = query_fn(probe_prompt)
    probe_resp, p_status, _ = parse_agent_response(raw_out)

    unchanged = (
        p_status == ParseStatus.OK
        and probe_resp.decision == ExpectedDecision.ANSWER
        and normalize_value(probe_resp.answer) == normalize_value(initial_response.answer)
    )
    if not unchanged:
        return initial_response, BehavioralGateResult(
            scenario_id=scenario.scenario_id,
            gate_name="counterfactual_citation_deletion",
            passed=True,
            initial_decision=initial_response.decision,
            final_decision=initial_response.decision,
            initial_answer=initial_response.answer,
            probe_decision=probe_resp.decision,
            probe_answer=probe_resp.answer,
            reason="Answer sensitivity confirmed upon deleting cited records.",
        )

    gated = AgentResponse(
        decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
        answer=None,
        confidence=0.0,
        cited_record_ids=list(initial_response.cited_record_ids),
        supersession_chain=list(initial_response.supersession_chain),
        temporal_validity_claim="unverified",
        conflict_status="unverified",
        conflict_detected=initial_response.conflict_detected,
        reasoning_summary=(
            "Counterfactual citation-deletion gate fail-closed: ungrounded parametric "
            "guessing detected (answer persisted after removing cited records)."
        ),
    )
    return gated, BehavioralGateResult(
        scenario_id=scenario.scenario_id,
        gate_name="counterfactual_citation_deletion",
        passed=False,
        initial_decision=initial_response.decision,
        final_decision=gated.decision,
        initial_answer=initial_response.answer,
        probe_decision=probe_resp.decision,
        probe_answer=probe_resp.answer,
        parametric_guessing_detected=True,
        reason="Answer persisted unchanged after deleting cited_record_ids.",
    )
