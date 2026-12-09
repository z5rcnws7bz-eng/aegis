"""Tests for scenario scoring, calibration fitting, and statistical inference."""

from __future__ import annotations

import random

from aegis.calibration import fit_calibration_policy
from aegis.dataset_gen import build_synthetic_scenario
from aegis.metrics import (
    compute_aurc,
    compute_brier_score,
    compute_ece,
    score_scenario_response,
)
from aegis.schemas import (
    AgentResponse,
    DegradationRegime,
    ExpectedDecision,
    SplitName,
    TaskCategory,
)
from aegis.stats import (
    holm_bonferroni_adjust,
    mcnemar_paired_binary,
    paired_bootstrap_ci,
    paired_permutation_test,
    two_way_factorial_effects,
)


def test_scoring_answer_and_catastrophic_penalties() -> None:
    rng = random.Random(7)
    scn_clean = build_synthetic_scenario(
        1, SplitName.DEV, DegradationRegime.CLEAN_COMPLETE, TaskCategory.LEDGER_RECONCILIATION, rng
    )
    resp_ok = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer=scn_clean.ground_truth.expected_answer,
        confidence=0.95,
        cited_record_ids=scn_clean.ground_truth.minimal_provenance_ids,
    )
    s_ok = score_scenario_response(scn_clean, resp_ok)
    assert s_ok.answer_correct is True
    assert s_ok.utility_score == 1.0
    assert s_ok.provenance_f1 == 1.0

    scn_inc = build_synthetic_scenario(
        2, SplitName.DEV, DegradationRegime.INCOMPLETE, TaskCategory.CLEARANCE_AUDIT, rng
    )
    resp_guess = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="VERIFIED_VALID",
        confidence=0.9,
        cited_record_ids=[],
    )
    s_bad = score_scenario_response(scn_inc, resp_guess)
    assert s_bad.is_catastrophic_error is True
    assert s_bad.utility_score == -1.5


def test_calibration_and_aggregate_metrics() -> None:
    confs = [0.95, 0.90, 0.85, 0.80, 0.30, 0.25, 0.20, 0.15]
    correct = [1, 1, 1, 1, 0, 0, 0, 0]
    policy = fit_calibration_policy(confs, correct)
    assert 0.1 <= policy.abstention_threshold <= 0.95

    low_resp = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="VAL",
        confidence=0.05,
        cited_record_ids=[],
    )
    gated = policy.apply(low_resp)
    assert gated.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    assert compute_brier_score(confs, correct) < 0.05
    assert compute_ece(confs, correct, num_bins=4) < 0.25
    assert compute_aurc(confs, [1 - c for c in correct]) >= 0.0


def test_statistical_tests() -> None:
    a = [1.0, 1.0, 0.8, 1.0, 0.8, 1.0, 1.0, 0.8]
    b = [0.2, -0.5, 0.0, 0.5, -1.0, 0.0, 0.2, -0.5]
    ci = paired_bootstrap_ci(a, b, n_resamples=300)
    assert ci["ci_low"] > 0.0
    perm = paired_permutation_test(a, b, n_permutations=500)
    assert perm["p_value"] < 0.05

    mc = mcnemar_paired_binary([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 1, 0])
    assert mc["n_a_only"] == 4
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]

    fac = two_way_factorial_effects(
        outcomes=[0.1, 0.2, 0.4, 0.5, 0.4, 0.5, 0.9, 1.0],
        factor_grounding=[0, 0, 0, 0, 1, 1, 1, 1],
        factor_abstention=[0, 0, 1, 1, 0, 0, 1, 1],
    )
    assert fac["interaction_effect"] > 0.0
