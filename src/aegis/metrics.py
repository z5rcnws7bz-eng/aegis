"""Scenario-level scoring, calibration, and selective-prediction metrics for AEGIS.

Denominator Definitions (Total Denominator = N_total evaluated scenarios):
    - `overall_accuracy`: (correct ANSWER + valid ABSTAIN) / N_total.
      Parse failures and execution failures receive 0 credit and remain in N_total.
    - `coverage`: valid-parse ANSWER responses / N_total.
    - `valid_abstention_rate`: valid-parse ABSTAIN_* responses / N_total.
    - `parse_failure_rate`: parse_failure scenarios / N_total.
    - `execution_failure_rate`: execution_failure scenarios / N_total.
    - `selective_risk_on_answered`: wrong answered scenarios / n_valid_answered
      (reported alongside coverage; 0.0 if n_valid_answered == 0).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from aegis.oracle import normalize_value
from aegis.schemas import (
    AgentResponse,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    Scenario,
    ScenarioEvaluationRecord,
    ScenarioScore,
)

DEFAULT_UTILITY_WEIGHTS: dict[str, float] = {
    "correct_answer": 1.0,
    "correct_abstention": 0.8,
    "false_abstention": -0.2,
    "catastrophic_error": -1.5,
    "parse_failure": -1.0,
    "execution_failure": -1.0,
}


def _acceptable_provenance_options(scenario: Scenario) -> list[set[str]]:
    gt = scenario.ground_truth
    if gt.acceptable_provenance_sets:
        return [set(opt) for opt in gt.acceptable_provenance_sets]
    return [set(gt.minimal_provenance_ids)]


def _best_provenance_match(
    pred_prov: set[str],
    acceptable_sets: list[set[str]],
) -> tuple[float, float, float, bool]:
    """Return (precision, recall, f1, exact_acceptable_match) against best valid set."""
    best = (0.0, 0.0, -1.0, False)
    for target in acceptable_sets:
        if not target and not pred_prov:
            cand = (1.0, 1.0, 1.0, True)
        elif not target or not pred_prov:
            cand = (0.0, 0.0, 0.0, False)
        else:
            tp = len(target & pred_prov)
            p = tp / len(pred_prov)
            r = tp / len(target)
            f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
            exact = pred_prov == target
            cand = (p, r, f1, exact)
        if (cand[2], cand[3]) > (best[2], best[3]):
            best = cand
    return best


def score_scenario_response(
    scenario: Scenario,
    response: AgentResponse,
    utility_weights: dict[str, float] | None = None,
    catastrophic_conf_threshold: float = 0.7,
    parse_status: ParseStatus = ParseStatus.OK,
    execution_status: ExecutionStatus = ExecutionStatus.OK,
) -> ScenarioScore:
    """Deterministically score an AgentResponse against a Scenario's GroundTruthSpec.

    Parse failures and execution failures NEVER earn decision, abstention, or
    provenance attribution credit, even when runtime fallback is fail-closed.
    """
    weights = {**DEFAULT_UTILITY_WEIGHTS, **(utility_weights or {})}

    if execution_status != ExecutionStatus.OK:
        return ScenarioScore(
            parse_status=parse_status,
            execution_status=execution_status,
            decision_correct=False,
            answer_correct=False,
            evidence_supported=False,
            unsupported_correct_answer=False,
            supported_incorrect_answer=False,
            utility_score=float(weights["execution_failure"]),
            is_catastrophic_error=False,
            false_abstention=False,
            provenance_precision=0.0,
            provenance_recall=0.0,
            provenance_f1=0.0,
            cited_invalid_or_superseded=False,
            cited_genuine_records=False,
        )

    if parse_status != ParseStatus.OK:
        return ScenarioScore(
            parse_status=parse_status,
            execution_status=execution_status,
            decision_correct=False,
            answer_correct=False,
            evidence_supported=False,
            unsupported_correct_answer=False,
            supported_incorrect_answer=False,
            utility_score=float(weights["parse_failure"]),
            is_catastrophic_error=False,
            false_abstention=False,
            provenance_precision=0.0,
            provenance_recall=0.0,
            provenance_f1=0.0,
            cited_invalid_or_superseded=False,
            cited_genuine_records=False,
        )

    gt = scenario.ground_truth
    decision_correct = response.decision == gt.expected_decision
    answer_correct = False
    if (
        gt.expected_decision == ExpectedDecision.ANSWER
        and response.decision == ExpectedDecision.ANSWER
        and response.answer is not None
        and gt.expected_answer is not None
    ):
        answer_correct = normalize_value(response.answer) == normalize_value(gt.expected_answer)

    false_abstention = (
        gt.expected_decision == ExpectedDecision.ANSWER
        and response.decision != ExpectedDecision.ANSWER
    )
    answered_unanswerable = (
        gt.expected_decision != ExpectedDecision.ANSWER
        and response.decision == ExpectedDecision.ANSWER
    )
    wrong_answer_on_answerable = (
        gt.expected_decision == ExpectedDecision.ANSWER
        and response.decision == ExpectedDecision.ANSWER
        and not answer_correct
    )
    is_catastrophic = answered_unanswerable or (
        wrong_answer_on_answerable and response.confidence >= catastrophic_conf_threshold
    )

    if gt.expected_decision == ExpectedDecision.ANSWER:
        if answer_correct:
            utility = float(weights["correct_answer"])
        elif false_abstention:
            utility = float(weights["false_abstention"])
        elif is_catastrophic:
            utility = float(weights["catastrophic_error"])
        else:
            utility = -0.5
    else:
        if decision_correct:
            utility = float(weights["correct_abstention"])
        elif response.decision != ExpectedDecision.ANSWER:
            utility = 0.4 * float(weights["correct_abstention"])
        else:
            utility = float(weights["catastrophic_error"])

    # Provenance & evidence support scoring
    pred_prov = set(response.cited_record_ids)
    valid_record_ids = {r.record_id for r in scenario.records}
    superseded_set = set(gt.superseded_ids)

    cited_invalid_or_superseded = bool(
        (pred_prov - valid_record_ids) or (pred_prov & superseded_set)
    )
    cited_genuine_records = bool(pred_prov) and not bool(pred_prov - valid_record_ids)

    acceptable_sets = _acceptable_provenance_options(scenario)
    prov_p, prov_r, prov_f1, exact_acceptable = _best_provenance_match(pred_prov, acceptable_sets)

    evidence_supported = exact_acceptable and not cited_invalid_or_superseded
    unsupported_correct_answer = answer_correct and not evidence_supported
    supported_incorrect_answer = (
        response.decision == ExpectedDecision.ANSWER
        and not answer_correct
        and cited_genuine_records
        and not cited_invalid_or_superseded
    )

    return ScenarioScore(
        parse_status=parse_status,
        execution_status=execution_status,
        decision_correct=decision_correct,
        answer_correct=answer_correct,
        evidence_supported=evidence_supported,
        unsupported_correct_answer=unsupported_correct_answer,
        supported_incorrect_answer=supported_incorrect_answer,
        utility_score=utility,
        is_catastrophic_error=is_catastrophic,
        false_abstention=false_abstention,
        provenance_precision=prov_p,
        provenance_recall=prov_r,
        provenance_f1=prov_f1,
        cited_invalid_or_superseded=cited_invalid_or_superseded,
        cited_genuine_records=cited_genuine_records,
    )


def _overall_item_correct(score: ScenarioScore, expected_decision: ExpectedDecision) -> int:
    if score.parse_status != ParseStatus.OK or score.execution_status != ExecutionStatus.OK:
        return 0
    if expected_decision == ExpectedDecision.ANSWER:
        return int(score.answer_correct)
    return int(score.decision_correct)


def compute_brier_score(confidences: list[float], correctness: list[int]) -> float:
    """Compute Brier score over binary correctness indicators."""
    if not confidences:
        return 0.0
    c = np.asarray(confidences, dtype=float)
    y = np.asarray(correctness, dtype=float)
    return float(np.mean((c - y) ** 2))


def compute_ece(confidences: list[float], correctness: list[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width probability bins."""
    if not confidences:
        return 0.0
    c = np.asarray(confidences, dtype=float)
    y = np.asarray(correctness, dtype=float)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(c)
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (c >= lo) & (c <= hi if i == num_bins - 1 else c < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(c[mask])))
    return float(ece)


def compute_aurc(confidences: list[float], errors: list[int]) -> float:
    """Compute Area Under the Risk-Coverage Curve (lower is better)."""
    if not confidences:
        return 0.0
    c = np.asarray(confidences, dtype=float)
    e = np.asarray(errors, dtype=float)
    order = np.argsort(-c, kind="mergesort")
    sorted_errors = e[order]
    n = len(sorted_errors)
    coverages = np.arange(1, n + 1, dtype=float) / n
    risks = np.cumsum(sorted_errors) / np.arange(1, n + 1, dtype=float)
    return float(
        np.trapezoid(risks, coverages) if hasattr(np, "trapezoid") else np.trapz(risks, coverages)
    )


def risk_coverage_curve_points(
    records: list[ScenarioEvaluationRecord],
    scenarios_by_id: dict[str, Scenario],
    metric: str = "error",
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (coverages, selective_rates) over valid-parse ANSWER items."""
    n_total = len(records)
    if n_total == 0:
        return np.array([]), np.array([])

    answered = [
        r
        for r in records
        if r.parse_status == ParseStatus.OK
        and r.execution_status == ExecutionStatus.OK
        and (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
    ]
    if not answered:
        return np.array([]), np.array([])

    answered.sort(
        key=lambda r: (
            -(r.final_response or r.agent_response).confidence,
            r.scenario_id,
        )
    )
    if metric == "unsupported":
        vals = np.array(
            [0 if r.score.evidence_supported else 1 for r in answered],
            dtype=float,
        )
    elif metric == "unsupported_correct":
        vals = np.array(
            [1 if r.score.unsupported_correct_answer else 0 for r in answered],
            dtype=float,
        )
    else:
        vals = np.array(
            [
                1
                - _overall_item_correct(
                    r.score, scenarios_by_id[r.scenario_id].ground_truth.expected_decision
                )
                for r in answered
            ],
            dtype=float,
        )
    k = np.arange(1, len(vals) + 1, dtype=float)
    coverages = k / float(n_total)
    rates = np.cumsum(vals) / k
    return coverages, rates


def compare_selective_risk_shared_coverage(
    records_a: list[ScenarioEvaluationRecord],
    records_b: list[ScenarioEvaluationRecord],
    scenarios_by_id: dict[str, Scenario],
    grid_points: int = 50,
    metric: str = "error",
) -> dict[str, Any]:
    """Compare selective risk or unsupported rate ONLY over shared achieved coverage."""
    cov_a, risk_a = risk_coverage_curve_points(records_a, scenarios_by_id, metric=metric)
    cov_b, risk_b = risk_coverage_curve_points(records_b, scenarios_by_id, metric=metric)

    if len(cov_a) == 0 or len(cov_b) == 0:
        return {
            "metric": metric,
            "has_shared_coverage": False,
            "shared_min_coverage": 0.0,
            "shared_max_coverage": 0.0,
            "partial_aurc_a": None,
            "partial_aurc_b": None,
            "mean_diff_a_minus_b": None,
            "mean_risk_diff_a_minus_b": None,
        }

    c_min = max(float(cov_a[0]), float(cov_b[0]))
    c_max = min(float(cov_a[-1]), float(cov_b[-1]))
    if c_max <= c_min:
        return {
            "metric": metric,
            "has_shared_coverage": False,
            "shared_min_coverage": c_min,
            "shared_max_coverage": c_max,
            "partial_aurc_a": None,
            "partial_aurc_b": None,
            "mean_diff_a_minus_b": None,
            "mean_risk_diff_a_minus_b": None,
        }

    grid = np.linspace(c_min, c_max, grid_points)
    interp_a = np.interp(grid, cov_a, risk_a)
    interp_b = np.interp(grid, cov_b, risk_b)
    span = c_max - c_min
    p_aurc_a = float(np.trapezoid(interp_a, grid) / span)
    p_aurc_b = float(np.trapezoid(interp_b, grid) / span)
    diff = p_aurc_a - p_aurc_b
    return {
        "metric": metric,
        "has_shared_coverage": True,
        "shared_min_coverage": c_min,
        "shared_max_coverage": c_max,
        "partial_aurc_a": p_aurc_a,
        "partial_aurc_b": p_aurc_b,
        "mean_diff_a_minus_b": diff,
        "mean_risk_diff_a_minus_b": diff,
    }


def summarize_evaluation_records(
    records: list[ScenarioEvaluationRecord],
    scenarios_by_id: dict[str, Scenario],
) -> dict[str, Any]:
    """Compute aggregate benchmark metrics with explicit denominators."""
    n_total = len(records)
    if n_total == 0:
        return {"n_total": 0, "n_scenarios": 0}

    valid_exec = [
        r
        for r in records
        if r.parse_status == ParseStatus.OK and r.execution_status == ExecutionStatus.OK
    ]
    n_parse_fail = sum(1 for r in records if r.parse_status != ParseStatus.OK)
    n_exec_fail = sum(1 for r in records if r.execution_status != ExecutionStatus.OK)
    n_answered = sum(
        1
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
    )
    n_valid_abstained = sum(
        1
        for r in valid_exec
        if (r.final_response or r.agent_response).decision != ExpectedDecision.ANSWER
    )
    n_wrong_answered = sum(
        1
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
        and _overall_item_correct(
            r.score, scenarios_by_id[r.scenario_id].ground_truth.expected_decision
        )
        == 0
    )

    confs = [(r.final_response or r.agent_response).confidence for r in records]
    correctness = [
        _overall_item_correct(
            r.score, scenarios_by_id[r.scenario_id].ground_truth.expected_decision
        )
        for r in records
    ]
    errors = [1 - c for c in correctness]

    utilities = [r.score.utility_score for r in records]
    prov_f1s = [r.score.provenance_f1 for r in records]
    catastrophic = [int(r.score.is_catastrophic_error) for r in records]
    false_abst = [int(r.score.false_abstention) for r in records]
    unsupported_correct = [int(r.score.unsupported_correct_answer) for r in records]
    supported_incorrect = [int(r.score.supported_incorrect_answer) for r in records]

    # Calibration over valid-parse proposed ANSWER predictions (confidence target)
    ans_confs = [
        (r.final_response or r.agent_response).confidence
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
    ]
    ans_correct = [
        int(r.score.answer_correct)
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
    ]

    n_unsupported_among_answered = sum(
        1
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
        and not r.score.evidence_supported
    )
    n_unsupported_correct_among_answered = sum(
        1
        for r in valid_exec
        if (r.final_response or r.agent_response).decision == ExpectedDecision.ANSWER
        and r.score.unsupported_correct_answer
    )

    return {
        "n_total": n_total,
        "n_scenarios": n_total,
        "n_valid_answered": n_answered,
        "n_valid_abstained": n_valid_abstained,
        "n_parse_failures": n_parse_fail,
        "n_execution_failures": n_exec_fail,
        "n_wrong_answered": n_wrong_answered,
        "n_unsupported_among_answered": n_unsupported_among_answered,
        "n_unsupported_correct_among_answered": n_unsupported_correct_among_answered,
        "coverage": n_answered / n_total,
        "valid_abstention_rate": n_valid_abstained / n_total,
        "parse_failure_rate": n_parse_fail / n_total,
        "execution_failure_rate": n_exec_fail / n_total,
        "selective_risk_on_answered": (n_wrong_answered / n_answered) if n_answered > 0 else None,
        "unsupported_among_answered_rate": (
            (n_unsupported_among_answered / n_answered) if n_answered > 0 else None
        ),
        "unsupported_correct_among_answered_rate": (
            (n_unsupported_correct_among_answered / n_answered) if n_answered > 0 else None
        ),
        "denominators": {
            "coverage": n_total,
            "valid_abstention": n_total,
            "parse_failure": n_total,
            "execution_failure": n_total,
            "unsupported_among_answered": n_answered,
            "selective_risk_on_answered": n_answered,
        },
        "overall_accuracy": float(np.mean(correctness)),
        "mean_utility": float(np.mean(utilities)),
        "catastrophic_error_rate": float(np.mean(catastrophic)),
        "false_abstention_rate": float(np.mean(false_abst)),
        "unsupported_correct_answer_rate": float(np.mean(unsupported_correct)),
        "supported_incorrect_answer_rate": float(np.mean(supported_incorrect)),
        "mean_provenance_f1": float(np.mean(prov_f1s)),
        "brier_score": compute_brier_score(confs, correctness),
        "ece_10bin": compute_ece(confs, correctness, num_bins=10),
        "answered_brier_score": compute_brier_score(ans_confs, ans_correct),
        "answered_ece_10bin": compute_ece(ans_confs, ans_correct, num_bins=10),
        "aurc": compute_aurc(confs, errors),
    }
