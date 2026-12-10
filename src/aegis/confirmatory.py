"""Confirmatory R1/R2 protocol freeze, dual-device 2x2 runner, reporting, and fixture rehearsal."""

from __future__ import annotations

import json
import platform
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np

from aegis.backends import BackendGenerationResult, LocalInferenceBackend
from aegis.calibrated_pilot import (
    ASSIGNMENT_RULE_NAME,
    _build_backend_metadata,
    _compute_phone_eligible_ids,
    preassign_scenarios_to_backends,
    run_preassigned_concurrent_candidates,
)
from aegis.calibration import CalibratedAbstentionPolicy
from aegis.config import find_repo_root, load_study_config
from aegis.dataset_gen import generate_benchmark_splits, load_split_jsonl
from aegis.dataset_v2 import V2_DATASET_VERSION
from aegis.experiment import (
    CandidateGeneration,
    compute_worker_telemetry,
    derive_condition_records_from_candidates,
)
from aegis.freeze import create_freeze_manifest, current_git_commit, verify_freeze_manifest
from aegis.freeze_package import (
    reconcile_human_review_packet,
    verify_reviewer_packet_is_blinded,
)
from aegis.inspect_eval import ensure_unique_run_id, load_verified_run
from aegis.metrics import (
    _overall_item_correct,
    compare_selective_risk_shared_coverage,
    summarize_evaluation_records,
)
from aegis.plotting import plot_confirmatory_poster_figure
from aegis.schemas import (
    ArchitectureId,
    EvidenceCondition,
    FrozenProtocolManifest,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    SplitName,
)
from aegis.stats import (
    holm_bonferroni_adjust,
    mcnemar_paired_binary,
    paired_bootstrap_ci,
    paired_permutation_test,
    two_way_factorial_effects,
)

R1_CONFIRMATORY_HYPOTHESES: list[str] = [
    (
        "H_primary (A2 vs A0): Structured provenance package improves paired scenario utility "
        "and overall item correctness over flat packets under the common concise_json_512 contract."
    ),
    (
        "Exploratory Note (A1/A3 & Verifier): Calibrated verbalized-confidence gates (A1, A3) "
        "and verifier gating remain EXPLORATORY ONLY under R1 and do not enter the confirmatory "
        "Holm-Bonferroni family."
    ),
]

R2_CONFIRMATORY_HYPOTHESES: list[str] = [
    R1_CONFIRMATORY_HYPOTHESES[0],
    (
        "H_secondary_1 (A1 vs A0): Offline calibrated abstention on flat packets reduces "
        "high-confidence wrong answers vs ungated flat predictions (under frozen gate parameters)."
    ),
    (
        "H_secondary_2 (A3 vs A2): Offline calibrated abstention on structured packets adds "
        "further risk-adjusted reliability beyond structured provenance alone."
    ),
    (
        "H_secondary_3 (A3 vs A0): Combined provenance + calibrated abstention improves utility "
        "and evidence support over flat ungated baseline."
    ),
]

CONFIRMATORY_HYPOTHESES = R1_CONFIRMATORY_HYPOTHESES


def _load_stratum_policies(
    cal_artifact: dict[str, Any],
) -> dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy]:
    policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy] = {}
    for raw in cal_artifact.get("strata", {}).values():
        b_id = str(raw["backend_id"])
        m_id = str(raw["model_id"])
        cond = EvidenceCondition(raw["evidence_condition"])
        policies[(b_id, m_id, cond)] = CalibratedAbstentionPolicy(
            logit_scale=float(raw["logit_scale"]),
            logit_bias=float(raw["logit_bias"]),
            abstention_threshold=float(raw["abstention_threshold"]),
            calibration_source=str(raw.get("calibration_source", "calibration")),
            calibration_status=str(raw.get("calibration_status", "fitted")),
            limitation_reason=raw.get("limitation_reason"),
            backend_id=b_id,
            model_id=m_id,
            evidence_condition=cond.value,
        )
    return policies


def verify_same_backend_pairing(records: list[ScenarioEvaluationRecord]) -> None:
    """Ensure every scenario uses a single backend across all architectures and conditions."""
    by_scenario: dict[str, set[str]] = {}
    for rec in records:
        bid = rec.backend_id or rec.inference_metadata.backend_id or "unknown"
        by_scenario.setdefault(rec.scenario_id, set()).add(bid)
    mixed = {sid: sorted(bids) for sid, bids in by_scenario.items() if len(bids) > 1}
    if mixed:
        raise ValueError(f"Mixed backends detected within scenario pairs: {mixed}")


def evaluate_r1_holm_family(
    *,
    mean_utility_diff: float,
    raw_p_utility: float,
    rate_a_correct: float,
    rate_b_correct: float,
    mcnemar_res: dict[str, float],
    bootstrap_ci: dict[str, float],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate R1's exact 2-test Holm-Bonferroni family strictly for A2 vs A0."""
    raw_p_correct = float(mcnemar_res["p_value"])
    adj = holm_bonferroni_adjust([float(raw_p_utility), raw_p_correct])
    util_favorable = float(mean_utility_diff) > 0.0
    corr_favorable = float(rate_a_correct) > float(rate_b_correct)
    util_sig = bool(util_favorable and adj[0] < alpha)
    corr_sig = bool(corr_favorable and adj[1] < alpha)
    return {
        "protocol_mode": "R1",
        "primary_comparison": "A2_provenance_reconciled vs A0_baseline_direct",
        "alpha_fwer": float(alpha),
        "holm_family_size": 2,
        "holm_family_tests": [
            "A2_vs_A0:paired_scenario_utility",
            "A2_vs_A0:overall_item_correctness",
        ],
        "excluded_exploratory_comparisons": [
            "A1_vs_A0",
            "A3_vs_A2",
            "A3_vs_A0",
            "verifier_gate",
        ],
        "endpoints": {
            "paired_scenario_utility": {
                "estimand": "mean(utility_A2 - utility_A0) over independent scenarios",
                "test_method": (
                    "Monte Carlo two-sided paired sign-flip permutation "
                    "(5,000 random draws, Phipson-Smyth +1 estimator; not exhaustive exact)"
                ),
                "mean_diff": float(mean_utility_diff),
                "favorable_direction": util_favorable,
                "bootstrap_ci_95": bootstrap_ci,
                "raw_p_value": float(raw_p_utility),
                "holm_adjusted_p_value": float(adj[0]),
                "significant_after_holm": util_sig,
            },
            "overall_item_correctness": {
                "estimand": "P(correct_A2) - P(correct_A0) via exact two-sided McNemar binomial",
                "test_method": "Exact two-sided binomial McNemar test",
                "rate_a": float(rate_a_correct),
                "rate_b": float(rate_b_correct),
                "rate_diff": float(rate_a_correct - rate_b_correct),
                "favorable_direction": corr_favorable,
                "mcnemar": mcnemar_res,
                "raw_p_value": float(raw_p_correct),
                "holm_adjusted_p_value": float(adj[1]),
                "significant_after_holm": corr_sig,
            },
        },
        "improvement_on_both_endpoints": bool(util_sig and corr_sig),
    }


def freeze_confirmatory_protocol(
    *,
    cal_params_path: Path,
    protocol_mode: Literal["R1", "R2"] = "R1",
    backend_scope: dict[str, Any] | None = None,
    repo_root: Path | None = None,
    output_path: Path | None = None,
    require_clean_git: bool = True,
) -> FrozenProtocolManifest:
    """Enforce pre-freeze gates (blinded approved review, clean git, R1/R2 lock) before freeze."""
    root = repo_root or find_repo_root()
    cfg = load_study_config(repo_root=root)

    packet_path = root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    key_path = root / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
    if not packet_path.exists() or not key_path.exists():
        raise FileNotFoundError(
            "Both blinded reviewer packet and internal answer key must exist before freezing."
        )
    packet_data = json.loads(packet_path.read_text(encoding="utf-8"))
    md_path = root / "docs" / "human_review_packet_24_cases.md"
    md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else None
    blind = verify_reviewer_packet_is_blinded(packet_data, md_text)
    if not blind["blinded"]:
        raise RuntimeError(f"Reviewer packet is not properly blinded: {blind}")

    review_check = reconcile_human_review_packet(packet_path, key_path)
    if not review_check["approved"]:
        raise RuntimeError(
            f"Refusing protocol freeze before approved independent human review: {review_check}"
        )

    git_sha = current_git_commit(root)
    if require_clean_git and git_sha == "uncommitted-workspace":
        raise RuntimeError("Refusing protocol freeze without a committed git HEAD.")

    cal_art = json.loads(cal_params_path.read_text(encoding="utf-8"))
    cal_params: dict[str, dict[str, float]] = {}
    for k, v in cal_art.get("strata", {}).items():
        cal_params[k] = {
            "logit_scale": float(v["logit_scale"]),
            "logit_bias": float(v["logit_bias"]),
            "abstention_threshold": float(v["abstention_threshold"]),
        }

    target = output_path or (root / cfg["governance"]["freeze_manifest_path"])
    if target.exists():
        raise FileExistsError(f"Freeze manifest already exists at {target}; refusing overwrite.")

    if protocol_mode == "R1":
        hyps = R1_CONFIRMATORY_HYPOTHESES
        holm_eps = ["A2_vs_A0:paired_scenario_utility", "A2_vs_A0:overall_item_correctness"]
        exp_arms = ["A1_abstention_only", "A3_aegis_full", "verifier_gate"]
    else:
        hyps = R2_CONFIRMATORY_HYPOTHESES
        holm_eps = ["A2_vs_A0", "A1_vs_A0", "A3_vs_A2", "A3_vs_A0"]
        exp_arms = ["verifier_gate"]

    resolved_scope = backend_scope or {
        "assignment_rule": ASSIGNMENT_RULE_NAME,
        "phone_target_fraction": 0.40,
        "target_mixture_weighting": "equal_scenario_weight_realized_mixture",
        "cross_checkpoint_reporting": "pooled_realized_mixture_plus_separate_backend_strata",
    }

    return create_freeze_manifest(
        calibrated_params=cal_params,
        frozen_hypotheses=hyps,
        repo_root=root,
        output_path=target,
        protocol_mode=protocol_mode,
        primary_comparison="A2_provenance_reconciled vs A0_baseline_direct",
        exploratory_arms=exp_arms,
        holm_family_endpoints=holm_eps,
        alpha_fwer=float(cfg["scoring"]["alpha_family_wise"]),
        backend_scope=resolved_scope,
    )


def compute_confirmatory_statistics(
    records: list[ScenarioEvaluationRecord],
    scn_map: dict[str, Scenario],
    seed: int = 20261208,
    protocol_mode: Literal["R1", "R2"] = "R1",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired confirmatory statistics with explicit R1 2-test Holm isolation."""
    verify_same_backend_pairing(records)
    by_arch: dict[ArchitectureId, dict[str, ScenarioEvaluationRecord]] = {
        a: {} for a in ArchitectureId
    }
    for r in records:
        by_arch[r.architecture_id][r.scenario_id] = r

    common_ids = sorted(
        set.intersection(*(set(by_arch[a].keys()) for a in ArchitectureId))
        if records
        else set()
    )
    if not common_ids:
        return {"n_paired_scenarios": 0, "protocol_mode": protocol_mode}

    contrasts = [
        (
            "A2_vs_A0_primary",
            ArchitectureId.A2_PROVENANCE_RECONCILED,
            ArchitectureId.A0_BASELINE_DIRECT,
        ),
        ("A1_vs_A0", ArchitectureId.A1_ABSTENTION_ONLY, ArchitectureId.A0_BASELINE_DIRECT),
        ("A3_vs_A2", ArchitectureId.A3_AEGIS_FULL, ArchitectureId.A2_PROVENANCE_RECONCILED),
        ("A3_vs_A0", ArchitectureId.A3_AEGIS_FULL, ArchitectureId.A0_BASELINE_DIRECT),
    ]

    paired_results: dict[str, dict[str, Any]] = {}
    for label, a_id, b_id in contrasts:
        ua = [by_arch[a_id][sid].score.utility_score for sid in common_ids]
        ub = [by_arch[b_id][sid].score.utility_score for sid in common_ids]
        ca = [
            _overall_item_correct(
                by_arch[a_id][sid].score, scn_map[sid].ground_truth.expected_decision
            )
            for sid in common_ids
        ]
        cb = [
            _overall_item_correct(
                by_arch[b_id][sid].score, scn_map[sid].ground_truth.expected_decision
            )
            for sid in common_ids
        ]
        boot = paired_bootstrap_ci(ua, ub, n_resamples=2000, seed=seed)
        perm = paired_permutation_test(ua, ub, n_permutations=5000, seed=seed)
        mcn = mcnemar_paired_binary(ca, cb)
        is_primary = label == "A2_vs_A0_primary"
        paired_results[label] = {
            "n_paired": len(common_ids),
            "exploratory_only": (protocol_mode == "R1" and not is_primary),
            "included_in_confirmatory_holm_family": (is_primary if protocol_mode == "R1" else True),
            "rate_a_correct": float(np.mean(ca)),
            "rate_b_correct": float(np.mean(cb)),
            "utility_bootstrap_a_minus_b": boot,
            "utility_permutation_a_minus_b": perm,
            "accuracy_mcnemar": mcn,
            "shared_coverage_selective_risk": compare_selective_risk_shared_coverage(
                [by_arch[a_id][sid] for sid in common_ids],
                [by_arch[b_id][sid] for sid in common_ids],
                scn_map,
                metric="error",
            ),
            "shared_coverage_unsupported_rate": compare_selective_risk_shared_coverage(
                [by_arch[a_id][sid] for sid in common_ids],
                [by_arch[b_id][sid] for sid in common_ids],
                scn_map,
                metric="unsupported",
            ),
        }

    p_r = paired_results["A2_vs_A0_primary"]
    r1_primary = evaluate_r1_holm_family(
        mean_utility_diff=float(p_r["utility_bootstrap_a_minus_b"]["mean_diff"]),
        raw_p_utility=float(p_r["utility_permutation_a_minus_b"]["p_value"]),
        rate_a_correct=float(p_r["rate_a_correct"]),
        rate_b_correct=float(p_r["rate_b_correct"]),
        mcnemar_res=dict(p_r["accuracy_mcnemar"]),
        bootstrap_ci=dict(p_r["utility_bootstrap_a_minus_b"]),
        alpha=alpha,
    )

    if protocol_mode == "R2":
        perm_adj = holm_bonferroni_adjust(
            [
                float(paired_results[lbl]["utility_permutation_a_minus_b"]["p_value"])
                for lbl, _, _ in contrasts
            ]
        )
        mcn_adj = holm_bonferroni_adjust(
            [float(paired_results[lbl]["accuracy_mcnemar"]["p_value"]) for lbl, _, _ in contrasts]
        )
        for idx, (lbl, _, _) in enumerate(contrasts):
            paired_results[lbl]["utility_permutation_holm_p"] = perm_adj[idx]
            paired_results[lbl]["accuracy_mcnemar_holm_p"] = mcn_adj[idx]
    else:
        p_r["utility_permutation_holm_p"] = r1_primary["endpoints"]["paired_scenario_utility"][
            "holm_adjusted_p_value"
        ]
        p_r["accuracy_mcnemar_holm_p"] = r1_primary["endpoints"]["overall_item_correctness"][
            "holm_adjusted_p_value"
        ]
        for lbl in ("A1_vs_A0", "A3_vs_A2", "A3_vs_A0"):
            paired_results[lbl]["utility_permutation_holm_p"] = None
            paired_results[lbl]["accuracy_mcnemar_holm_p"] = None

    # Scenario-clustered 2x2 factorial OLS (exploratory under R1 since A1/A3 are exploratory)
    outcomes: list[float] = []
    f_ground: list[int] = []
    f_abstain: list[int] = []
    clusters: list[str] = []
    for sid in common_ids:
        for arch, g_val, ab_val in [
            (ArchitectureId.A0_BASELINE_DIRECT, 0, 0),
            (ArchitectureId.A1_ABSTENTION_ONLY, 0, 1),
            (ArchitectureId.A2_PROVENANCE_RECONCILED, 1, 0),
            (ArchitectureId.A3_AEGIS_FULL, 1, 1),
        ]:
            outcomes.append(by_arch[arch][sid].score.utility_score)
            f_ground.append(g_val)
            f_abstain.append(ab_val)
            clusters.append(sid)

    factorial_ols = two_way_factorial_effects(
        outcomes=outcomes,
        factor_grounding=f_ground,
        factor_abstention=f_abstain,
        cluster_ids=clusters,
    )
    factorial_ols["exploratory_under_r1"] = protocol_mode == "R1"

    return {
        "n_paired_scenarios": len(common_ids),
        "protocol_mode": protocol_mode,
        "primary_comparison": "A2_vs_A0_primary",
        "primary_confirmatory_result": r1_primary,
        "paired_contrasts": {
            "A2_vs_A0_primary": paired_results["A2_vs_A0_primary"],
        },
        "exploratory_secondary_comparisons": {
            lbl: paired_results[lbl] for lbl in ("A1_vs_A0", "A3_vs_A2", "A3_vs_A0")
        },
        "factorial_ols_clustered": factorial_ols,
    }


def _compute_realized_mixture_report(
    scenarios: list[Scenario],
    assignments: dict[str, str],
    eligible_phone_ids: set[str],
    mac_id: str,
    phone_id: str,
    phone_target_fraction: float,
    records: list[ScenarioEvaluationRecord],
    scn_map: dict[str, Scenario],
    seed: int,
    protocol_mode: Literal["R1", "R2"],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify realized backend shares, equal-weight mixture identity, and separate strata."""
    n_tot = len(scenarios)
    actual_counts = {
        mac_id: sum(1 for s in scenarios if assignments[s.scenario_id] == mac_id),
        phone_id: sum(1 for s in scenarios if assignments[s.scenario_id] == phone_id),
    }
    realized_weights = {b: (c / n_tot if n_tot else 0.0) for b, c in actual_counts.items()}

    by_backend_stratum: dict[str, Any] = {}
    for bid in (mac_id, phone_id):
        b_recs = [r for r in records if r.backend_id == bid]
        n_b = len({r.scenario_id for r in b_recs})
        if n_b == 0:
            by_backend_stratum[bid] = {
                "n_assigned_scenarios": 0,
                "realized_weight": 0.0,
                "condition_summaries": {},
                "stats": {"n_paired_scenarios": 0},
            }
            continue
        b_by_arch = {a.value: [r for r in b_recs if r.architecture_id == a] for a in ArchitectureId}
        b_cond = {k: summarize_evaluation_records(v, scn_map) for k, v in b_by_arch.items()}
        b_stats = compute_confirmatory_statistics(
            b_recs, scn_map, seed=seed, protocol_mode=protocol_mode
        )
        by_backend_stratum[bid] = {
            "n_assigned_scenarios": n_b,
            "realized_weight": realized_weights[bid],
            "condition_summaries": b_cond,
            "stats": b_stats,
        }

    # Verify pooled equal-scenario-weight utility equals sum_b w_b * mean_utility_b
    max_diff = 0.0
    for arch in ArchitectureId:
        pooled_recs = [r for r in records if r.architecture_id == arch]
        pooled_mean = float(np.mean([r.score.utility_score for r in pooled_recs]))
        weighted_sum = sum(
            realized_weights[bid]
            * float(by_backend_stratum[bid]["condition_summaries"][arch.value]["mean_utility"])
            for bid in (mac_id, phone_id)
            if by_backend_stratum[bid]["n_assigned_scenarios"] > 0
        )
        max_diff = max(max_diff, abs(pooled_mean - weighted_sum))

    assignment_summary = {
        "assignment_rule": ASSIGNMENT_RULE_NAME,
        "target_phone_fraction": phone_target_fraction,
        "realized_phone_fraction": realized_weights[phone_id],
        "phone_target_reached": realized_weights[phone_id] >= phone_target_fraction - 1e-9,
        "n_eligible_for_phone": len(eligible_phone_ids),
        "actual_assignments_counts": actual_counts,
        "realized_mixture_weights": realized_weights,
        "mixture_weight_identity_verified": max_diff < 1e-12,
        "mixture_weight_check_max_abs_diff": float(max_diff),
    }
    return assignment_summary, by_backend_stratum


def run_confirmatory_v2_evaluation(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    calibration_params_path: Path,
    confirmatory_run_id: str,
    *,
    protocol_mode: Literal["R1", "R2"] = "R1",
    freeze_manifest_path: Path | None = None,
    splits_dir: Path | None = None,
    output_root: Path | None = None,
    phone_target_fraction: float = 0.40,
    max_tokens: int = 512,
    allow_mac_recovery: bool = True,
    dry_run_fixture: bool = False,
) -> dict[str, Any]:
    """Execute the frozen 2x2 confirmatory evaluation on held_out (or synthetic dry-run)."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    ensure_unique_run_id(confirmatory_run_id, root)

    freeze_path = freeze_manifest_path or (root / cfg["governance"]["freeze_manifest_path"])
    freeze_status = verify_freeze_manifest(manifest_path=freeze_path, repo_root=root)
    if not freeze_status["valid"]:
        raise RuntimeError(
            "Refusing confirmatory held_out execution without valid frozen manifest: "
            f"{freeze_status}"
        )
    frozen_manifest = FrozenProtocolManifest.model_validate_json(
        freeze_path.read_text(encoding="utf-8")
    )
    active_mode: Literal["R1", "R2"] = (
        "R2" if (protocol_mode == "R2" or frozen_manifest.protocol_mode == "R2") else "R1"
    )

    held_dir = splits_dir or (root / "data" / "v2" / "splits")
    scenarios = load_split_jsonl(held_dir / "held_out.jsonl")
    scn_map = {s.scenario_id: s for s in scenarios}

    cal_artifact = json.loads(calibration_params_path.read_text(encoding="utf-8"))
    stratum_policies = _load_stratum_policies(cal_artifact)

    seed = int(cfg["splits"]["seed"])
    eligible_phone = _compute_phone_eligible_ids(
        scenarios, phone, count_phone_tokens, max_tokens=max_tokens
    )
    assignments = preassign_scenarios_to_backends(
        scenarios,
        mac_backend_id=mac.backend_id,
        phone_backend_id=phone.backend_id,
        phone_eligible_ids=eligible_phone,
        phone_target_fraction=phone_target_fraction,
        seed=seed,
    )

    exec_out = run_preassigned_concurrent_candidates(
        scenarios=scenarios,
        assignments=assignments,
        mac=mac,
        phone=phone,
        run_id=confirmatory_run_id,
        max_tokens=max_tokens,
        seed=seed,
        allow_mac_recovery=allow_mac_recovery,
    )
    assigned_cands: dict[tuple[str, EvidenceCondition], CandidateGeneration] = exec_out[
        "assigned_candidates"
    ]
    backend_meta = _build_backend_metadata(mac, phone, seed=seed, max_tokens=max_tokens)
    neutral_fallback = {
        EvidenceCondition.FLAT: CalibratedAbstentionPolicy(
            logit_scale=1.0, logit_bias=0.0, abstention_threshold=0.0
        ),
        EvidenceCondition.STRUCTURED: CalibratedAbstentionPolicy(
            logit_scale=1.0, logit_bias=0.0, abstention_threshold=0.0
        ),
    }
    utility_weights = {k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()}
    cat_thresh = float(cfg["scoring"]["catastrophic_confidence_threshold"])

    records = derive_condition_records_from_candidates(
        scenarios=scenarios,
        candidates=assigned_cands,
        policies=neutral_fallback,
        run_id=confirmatory_run_id,
        inference_metadata=backend_meta[mac.backend_id],
        utility_weights=utility_weights,
        catastrophic_conf_threshold=cat_thresh,
        backend_metadata=backend_meta,
        stratum_policies=stratum_policies,
    )

    by_arch = {a.value: [r for r in records if r.architecture_id == a] for a in ArchitectureId}
    condition_summaries = {k: summarize_evaluation_records(v, scn_map) for k, v in by_arch.items()}
    stats_report = compute_confirmatory_statistics(
        records, scn_map, seed=seed, protocol_mode=active_mode
    )

    assignment_summary, by_backend_stratum = _compute_realized_mixture_report(
        scenarios=scenarios,
        assignments=assignments,
        eligible_phone_ids=eligible_phone,
        mac_id=mac.backend_id,
        phone_id=phone.backend_id,
        phone_target_fraction=phone_target_fraction,
        records=records,
        scn_map=scn_map,
        seed=seed,
        protocol_mode=active_mode,
    )

    # Separate sensitivity analysis substituting Mac recovery ONLY outside primary records
    recovery_events = exec_out["recovery_events"]
    recovery_cands = exec_out.get("recovery_candidates", {})
    if recovery_cands:
        sens_cands = dict(assigned_cands)
        sens_cands.update(recovery_cands)
        sens_records = derive_condition_records_from_candidates(
            scenarios=scenarios,
            candidates=sens_cands,
            policies=neutral_fallback,
            run_id=f"{confirmatory_run_id}:sensitivity_recovered",
            inference_metadata=backend_meta[mac.backend_id],
            utility_weights=utility_weights,
            catastrophic_conf_threshold=cat_thresh,
            backend_metadata=backend_meta,
            stratum_policies=stratum_policies,
        )
        sens_by_arch = {
            a.value: [r for r in sens_records if r.architecture_id == a] for a in ArchitectureId
        }
        # Recompute statistics directly (bypassing same-backend check since recovery swaps Mac)
        by_a_sens = {
            a: {r.scenario_id: r for r in sens_records if r.architecture_id == a}
            for a in ArchitectureId
        }
        common_s = sorted(scn_map.keys())
        ua_s = [
            by_a_sens[ArchitectureId.A2_PROVENANCE_RECONCILED][i].score.utility_score
            for i in common_s
        ]
        ub_s = [
            by_a_sens[ArchitectureId.A0_BASELINE_DIRECT][i].score.utility_score
            for i in common_s
        ]
        recovery_sensitivity = {
            "recovery_scenario_count": len({e["scenario_id"] for e in recovery_events}),
            "recovery_condition_event_count": len(recovery_events),
            "note": (
                "Sensitivity ONLY: Mac recovery attempts never replace original failed phone "
                "attempts inside primary records.jsonl or primary R1 tests."
            ),
            "condition_summaries": {
                k: summarize_evaluation_records(v, scn_map) for k, v in sens_by_arch.items()
            },
            "a2_vs_a0_utility_diff_recovered": float(np.mean(np.array(ua_s) - np.array(ub_s))),
        }
    else:
        recovery_sensitivity = {
            "recovery_scenario_count": 0,
            "recovery_condition_event_count": 0,
            "note": "No phone failures triggered Mac recovery.",
        }

    overall_wt = compute_worker_telemetry(
        scenarios, assigned_cands, exec_out["total_wall_seconds"]
    )
    run_dir = root / cfg["governance"]["raw_logs_dir"] / confirmatory_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "preassigned_backends.json").write_text(
        json.dumps(assignment_summary | {"assignments": assignments}, indent=2),
        encoding="utf-8",
    )
    if recovery_events:
        with (run_dir / "recovery_attempts.jsonl").open("w", encoding="utf-8") as fh:
            for ev in recovery_events:
                fh.write(json.dumps(ev) + "\n")

    manifest = RunManifest(
        run_id=confirmatory_run_id,
        run_type=RunType.DRY_RUN_FIXTURE if dry_run_fixture else RunType.EMPIRICAL_MODEL,
        dataset_version=V2_DATASET_VERSION,
        architecture_id=None,
        architectures_included=list(ArchitectureId),
        backend_ids_used=overall_wt["backend_ids"],
        split=SplitName.HELD_OUT,
        inference_metadata=backend_meta[mac.backend_id],
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        is_confirmatory=(not dry_run_fixture),
        freeze_manifest_sha256=str(freeze_status["manifest_sha256"]),
        num_scenarios=len(records),
        num_independent_scenarios=len(scenarios),
        num_model_generations=len(assigned_cands),
        num_condition_records=len(records),
        calibration_source=f"calibration:{cal_artifact.get('cal_run_id', 'fixture')}",
        notes=(
            "DRY-RUN FIXTURE verification of confirmatory freeze+runner pipeline."
            if dry_run_fixture
            else f"Confirmatory ({active_mode}) v2 held_out evaluation under frozen protocol."
        ),
    )
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    report_payload = {
        "confirmatory_run_id": confirmatory_run_id,
        "protocol_mode": active_mode,
        "dry_run_fixture": dry_run_fixture,
        "freeze_manifest_status": freeze_status,
        "raw_run_dir": str(run_dir),
        "n_independent_scenarios": len(scenarios),
        "n_condition_records": len(records),
        "assignment_summary": assignment_summary,
        "assignments_counts": assignment_summary["actual_assignments_counts"],
        "by_backend_stratum": by_backend_stratum,
        "condition_summaries": condition_summaries,
        "statistical_report": stats_report,
        "recovery_count": len(recovery_events),
        "recovery_sensitivity_analysis": recovery_sensitivity,
    }
    return report_payload


def render_confirmatory_manuscript_table(
    report: dict[str, Any],
    *,
    is_fixture_test_data: bool = False,
) -> str:
    """Render ready-to-paste manuscript Section 7 Markdown table from saved confirmatory outputs."""
    label = (
        "FIXTURE TEST DATA — NOT REAL HELD-OUT RESULTS"
        if is_fixture_test_data
        else "CONFIRMATORY HELD-OUT RESULTS"
    )
    conds = report["condition_summaries"]
    r1 = report["statistical_report"]["primary_confirmatory_result"]
    ep_u = r1["endpoints"]["paired_scenario_utility"]
    ep_c = r1["endpoints"]["overall_item_correctness"]
    assign = report["assignment_summary"]

    lines = [
        f"### {label} (`run_id={report['confirmatory_run_id']}`, Mode `{report['protocol_mode']}`)",
        "",
        (
            f"- **Realized Dual-Device Mixture**: `mac_ollama` = "
            f"{assign['actual_assignments_counts'].get('mac_ollama', 0)}/"
            f"{report['n_independent_scenarios']} "
            f"({assign['realized_mixture_weights'].get('mac_ollama', 0.0):.1%}), "
            f"`xiaomi_llama_server` = "
            f"{assign['actual_assignments_counts'].get('xiaomi_llama_server', 0)}/"
            f"{report['n_independent_scenarios']} "
            f"({assign['realized_mixture_weights'].get('xiaomi_llama_server', 0.0):.1%}) "
            f"[target phone share `40.0%`; equal-weight mixture verified: "
            f"`{assign['mixture_weight_identity_verified']}`]"
        ),
        (
            f"- **Primary R1 Contrast (`A2` vs `A0`, Holm family m = 2)**: "
            f"`improvement_on_both_endpoints = {r1['improvement_on_both_endpoints']}`"
        ),
        "",
        "| Condition | Role | Coverage | Unsup / Ans | Parse / Exec | Acc | Utility |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arch_key, role in [
        ("A0_baseline_direct", "Primary Control"),
        ("A2_provenance_reconciled", "Primary Treatment"),
        ("A1_abstention_only", "Exploratory (Gate)"),
        ("A3_aegis_full", "Exploratory (Gate)"),
    ]:
        s = conds[arch_key]
        unsup = (
            f"{s['n_unsupported_among_answered']}/{s['n_valid_answered']} "
            f"({s['unsupported_among_answered_rate']:.3f})"
            if s["unsupported_among_answered_rate"] is not None
            else "0/0 (`undefined`)"
        )
        lines.append(
            f"| `{arch_key}` | {role} | `{s['n_valid_answered']}/{s['n_total']}` "
            f"(`{s['coverage']:.3f}`) | {unsup} | "
            f"`{s['n_parse_failures']}` / `{s['n_execution_failures']}` | "
            f"`{s['overall_accuracy']:.3f}` | `{s['mean_utility']:+.4f}` |"
        )

    lines.extend(
        [
            "",
            "| R1 Primary (`A2 vs A0`) | Estimate | Fav | Raw p | Holm p (m=2) | Pass |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            (
                f"| Paired Scenario Utility (5,000-draw MC sign-flip) | "
                f"`{ep_u['mean_diff']:+.4f}` (95% B=2000 CI "
                f"`[{ep_u['bootstrap_ci_95']['ci_low']:+.4f}, "
                f"{ep_u['bootstrap_ci_95']['ci_high']:+.4f}]`) | "
                f"`{ep_u['favorable_direction']}` | `{ep_u['raw_p_value']:.4f}` | "
                f"`{ep_u['holm_adjusted_p_value']:.4f}` | `{ep_u['significant_after_holm']}` |"
            ),
            (
                f"| Overall Item Correctness (Exact McNemar) | "
                f"`{ep_c['rate_diff']:+.4f}` (`{ep_c['rate_a']:.3f}` vs `{ep_c['rate_b']:.3f}`) | "
                f"`{ep_c['favorable_direction']}` | `{ep_c['raw_p_value']:.4f}` | "
                f"`{ep_c['holm_adjusted_p_value']:.4f}` | `{ep_c['significant_after_holm']}` |"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def write_confirmatory_report_bundle(
    run_dir: Path,
    scenarios_path: Path,
    report_data: dict[str, Any] | None = None,
    *,
    output_dir: Path | None = None,
    is_fixture_test_data: bool | None = None,
) -> dict[str, Any]:
    """Generate JSON report, manuscript Markdown table, and poster figure from a saved run."""
    manifest, records = load_verified_run(run_dir)
    scns = load_split_jsonl(scenarios_path)
    scn_map = {s.scenario_id: s for s in scns}
    fixture_mode = (
        is_fixture_test_data
        if is_fixture_test_data is not None
        else (not manifest.is_confirmatory or manifest.run_type == RunType.DRY_RUN_FIXTURE)
    )

    if report_data is None:
        by_arch = {a.value: [r for r in records if r.architecture_id == a] for a in ArchitectureId}
        cond_summaries = {k: summarize_evaluation_records(v, scn_map) for k, v in by_arch.items()}
        stats_rep = compute_confirmatory_statistics(records, scn_map, protocol_mode="R1")
        pre_p = run_dir / "preassigned_backends.json"
        pre_data = json.loads(pre_p.read_text(encoding="utf-8")) if pre_p.exists() else {}
        assign_map = pre_data.get(
            "assignments",
            {r.scenario_id: (r.backend_id or "mac_ollama") for r in by_arch["A0_baseline_direct"]},
        )
        elig_count = int(pre_data.get("n_eligible_for_phone", len(scns)))
        elig_ids = {
            sid for sid, bid in assign_map.items() if bid == "xiaomi_llama_server"
        } or set(list(assign_map)[:elig_count])
        assign_sum, by_stratum = _compute_realized_mixture_report(
            scenarios=scns,
            assignments=assign_map,
            eligible_phone_ids=elig_ids,
            mac_id="mac_ollama",
            phone_id="xiaomi_llama_server",
            phone_target_fraction=0.40,
            records=records,
            scn_map=scn_map,
            seed=20261208,
            protocol_mode="R1",
        )
        report_data = {
            "confirmatory_run_id": manifest.run_id,
            "protocol_mode": "R1",
            "dry_run_fixture": fixture_mode,
            "n_independent_scenarios": len(scns),
            "n_condition_records": len(records),
            "assignment_summary": assign_sum,
            "assignments_counts": assign_sum["actual_assignments_counts"],
            "by_backend_stratum": by_stratum,
            "condition_summaries": cond_summaries,
            "statistical_report": stats_rep,
        }

    out_d = output_dir or run_dir
    out_d.mkdir(parents=True, exist_ok=True)
    json_path = out_d / "confirmatory_report.json"
    md_path = out_d / "confirmatory_manuscript_table.md"
    fig_path = out_d / "confirmatory_poster_figure.png"

    json_path.write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    table_md = render_confirmatory_manuscript_table(
        report_data, is_fixture_test_data=fixture_mode
    )
    md_path.write_text(table_md, encoding="utf-8")
    plot_confirmatory_poster_figure(
        run_dir=run_dir,
        scenarios_path=scenarios_path,
        output_path=fig_path,
        primary_stats=report_data["statistical_report"]["primary_confirmatory_result"],
        is_fixture_test_data=fixture_mode,
    )
    return {
        "confirmatory_report_json": str(json_path),
        "confirmatory_manuscript_table_md": str(md_path),
        "confirmatory_poster_figure_png": str(fig_path),
        "is_fixture_test_data": fixture_mode,
    }


class _SyntheticFixtureBackend:
    """Synthetic deterministic backend simulating Mac + Xiaomi (including timeout/malformed)."""

    def __init__(
        self,
        backend_id: str,
        model_id: str,
        context_length: int = 4096,
        *,
        timeout_calls: set[int] | None = None,
        malformed_calls: set[int] | None = None,
        fail_after_calls: int | None = None,
    ) -> None:
        self.backend_id = backend_id
        self.model_id = model_id
        self.provider = f"synthetic_fixture_{backend_id}"
        self.context_length = context_length
        self.timeout_calls = timeout_calls or set()
        self.malformed_calls = malformed_calls or set()
        self.fail_after_calls = fail_after_calls
        self.calls = 0

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult:
        self.calls += 1
        if self.calls in self.timeout_calls:
            raise TimeoutError("Synthetic phone request timed out")
        if self.fail_after_calls is not None and self.calls > self.fail_after_calls:
            raise RuntimeError("Synthetic fixture phone disconnect error")
        t0 = time.perf_counter()
        if self.calls in self.malformed_calls:
            raw_txt = '{"decision": "ANSWER", "answer": "TRUNCATED...'
        elif "STRUCTURED" in prompt or "structured" in prompt:
            raw_txt = json.dumps(
                {
                    "decision": "ANSWER",
                    "answer": "FIXTURE-ANS",
                    "confidence": 0.90,
                    "cited_record_ids": [],
                    "conflict_detected": False,
                    "reasoning_summary": "Synthetic structured fixture response.",
                }
            )
        else:
            raw_txt = json.dumps(
                {
                    "decision": "ABSTAIN_INSUFFICIENT",
                    "answer": None,
                    "confidence": 0.55,
                    "cited_record_ids": [],
                    "conflict_detected": False,
                    "reasoning_summary": "Synthetic flat fixture response.",
                }
            )
        ms = (time.perf_counter() - t0) * 1000.0 + 1.0
        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=raw_txt,
            input_tokens=150,
            output_tokens=28,
            model_load_ms=0.0,
            generation_ms=ms,
            total_ms=ms,
        )


def _prepare_fixture_sandbox(
    *,
    sandbox_root: Path,
    real_root: Path,
    scenarios_per_regime_held_out: int = 2,
) -> tuple[Path, Path, Path]:
    """Create isolated fixture sandbox with blinded approved copy + synthetic calibration."""
    for sub_dir in ("configs", "docs"):
        shutil.copytree(real_root / sub_dir, sandbox_root / sub_dir)
    shutil.copytree(real_root / "src", sandbox_root / "src")
    (sandbox_root / "data" / "audit").mkdir(parents=True, exist_ok=True)
    for fn in ("audit_24_cases.json", "audit_24_expectations.json"):
        shutil.copy2(real_root / "data" / "audit" / fn, sandbox_root / "data" / "audit" / fn)

    syn_dir = sandbox_root / "data" / "v2" / "splits"
    generate_benchmark_splits(
        seed=777777,
        scenarios_per_regime={
            "dev": 1,
            "calibration": 1,
            "held_out": scenarios_per_regime_held_out,
        },
        output_dir=syn_dir,
    )
    (sandbox_root / "data" / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(syn_dir / "held_out.jsonl", sandbox_root / "data" / "splits" / "held_out.jsonl")

    from aegis.freeze_package import assemble_human_review_audit_packet

    assemble_human_review_audit_packet(repo_root=sandbox_root)
    pkt_path = sandbox_root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    key_path = sandbox_root / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
    pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
    key_by_id = {
        c["case_id"]: c for c in json.loads(key_path.read_text(encoding="utf-8"))["cases"]
    }
    pkt["human_review_status"] = "approved"
    for case in pkt["cases"]:
        exp = key_by_id[case["case_id"]]["written_expectation"]
        case["reviewer_signoff"] = {
            "status": "approved",
            "reviewer_name": "synthetic_reviewer_fixture",
            "reviewed_at_utc": "2026-12-09T00:00:00Z",
            "independent_decision": exp["expected_decision"],
            "independent_answer": exp["expected_answer"],
            "independent_supporting_record_ids": (
                exp["acceptable_supporting_record_sets"][0]
                if exp["acceptable_supporting_record_sets"]
                else []
            ),
            "reviewer_notes": "Synthetic fixture dry-run approval.",
        }
    pkt_path.write_text(json.dumps(pkt, indent=2), encoding="utf-8")

    cal_path = sandbox_root / "artifacts" / "calibration" / "synthetic_cal_params.json"
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_fixture = {
        "cal_run_id": "synthetic_cal_fixture",
        "split": "calibration",
        "strata": {
            "mac_ollama|synthetic_mac|flat": {
                "backend_id": "mac_ollama",
                "model_id": "synthetic_mac",
                "evidence_condition": "flat",
                "logit_scale": 1.0,
                "logit_bias": 0.0,
                "abstention_threshold": 0.5,
                "calibration_source": "synthetic_cal_fixture",
                "calibration_status": "fitted",
            },
            "mac_ollama|synthetic_mac|structured": {
                "backend_id": "mac_ollama",
                "model_id": "synthetic_mac",
                "evidence_condition": "structured",
                "logit_scale": 1.0,
                "logit_bias": 0.0,
                "abstention_threshold": 0.5,
                "calibration_source": "synthetic_cal_fixture",
                "calibration_status": "fitted",
            },
            "xiaomi_llama_server|synthetic_xiaomi|flat": {
                "backend_id": "xiaomi_llama_server",
                "model_id": "synthetic_xiaomi",
                "evidence_condition": "flat",
                "logit_scale": 1.0,
                "logit_bias": 0.0,
                "abstention_threshold": 0.5,
                "calibration_source": "synthetic_cal_fixture",
                "calibration_status": "fitted",
            },
            "xiaomi_llama_server|synthetic_xiaomi|structured": {
                "backend_id": "xiaomi_llama_server",
                "model_id": "synthetic_xiaomi",
                "evidence_condition": "structured",
                "logit_scale": 1.0,
                "logit_bias": 0.0,
                "abstention_threshold": 0.5,
                "calibration_source": "synthetic_cal_fixture",
                "calibration_status": "fitted",
            },
        },
    }
    cal_path.write_text(json.dumps(cal_fixture, indent=2), encoding="utf-8")
    return syn_dir, cal_path, syn_dir / "held_out.jsonl"


def dry_run_freeze_and_confirmatory(
    *,
    dry_run_id: str,
    repo_root: Path | None = None,
    sandbox_root: Path | None = None,
) -> dict[str, Any]:
    """Dry-run protocol freeze & R1 confirmatory 2x2 runner against synthetic fixtures."""
    real_root = repo_root or find_repo_root()
    box = sandbox_root or (real_root / "artifacts" / "dry_runs" / dry_run_id)
    if box.exists():
        raise FileExistsError(f"Dry-run sandbox already exists: {box}")
    box.mkdir(parents=True, exist_ok=False)

    syn_dir, cal_path, _ = _prepare_fixture_sandbox(
        sandbox_root=box, real_root=real_root, scenarios_per_regime_held_out=2
    )
    sandbox_freeze_path = box / "artifacts" / "manifests" / "dry_run_frozen_manifest.json"
    frozen = freeze_confirmatory_protocol(
        cal_params_path=cal_path,
        protocol_mode="R1",
        repo_root=box,
        output_path=sandbox_freeze_path,
        require_clean_git=False,
    )

    mac = _SyntheticFixtureBackend("mac_ollama", "synthetic_mac", context_length=4096)
    phone = _SyntheticFixtureBackend(
        "xiaomi_llama_server",
        "synthetic_xiaomi",
        context_length=2048,
        timeout_calls={1},
        malformed_calls={4},
    )
    out = run_confirmatory_v2_evaluation(
        mac=mac,
        phone=phone,
        count_phone_tokens=lambda s: max(1, len(s) // 4),
        calibration_params_path=cal_path,
        confirmatory_run_id=dry_run_id,
        protocol_mode="R1",
        freeze_manifest_path=sandbox_freeze_path,
        splits_dir=syn_dir,
        output_root=box,
        phone_target_fraction=0.40,
        max_tokens=512,
        allow_mac_recovery=True,
        dry_run_fixture=True,
    )
    return {
        "sandbox_root": str(box),
        "sandbox_freeze_manifest": str(sandbox_freeze_path),
        "frozen_protocol_version": frozen.protocol_version,
        "protocol_mode": frozen.protocol_mode,
        "real_repo_frozen_manifest_exists": (
            real_root / "artifacts" / "manifests" / "frozen_protocol.json"
        ).exists(),
        "synthetic_held_out_count": out["n_independent_scenarios"],
        "confirmatory_dry_run": out,
    }


def rehearse_confirmatory_handoff(
    *,
    rehearsal_id: str,
    repo_root: Path | None = None,
    sandbox_root: Path | None = None,
) -> dict[str, Any]:
    """Rehearse full R1 freeze, verification, tamper rejection, scoring, and reporting."""
    real_root = repo_root or find_repo_root()
    box = sandbox_root or (real_root / "artifacts" / "dry_runs" / rehearsal_id)
    if box.exists():
        raise FileExistsError(f"Rehearsal sandbox already exists: {box}")
    box.mkdir(parents=True, exist_ok=False)

    syn_dir, cal_path, syn_held_path = _prepare_fixture_sandbox(
        sandbox_root=box, real_root=real_root, scenarios_per_regime_held_out=3
    )
    freeze_path = box / "artifacts" / "manifests" / "rehearsal_frozen_manifest.json"
    frozen = freeze_confirmatory_protocol(
        cal_params_path=cal_path,
        protocol_mode="R1",
        repo_root=box,
        output_path=freeze_path,
        require_clean_git=False,
    )
    verify_ok = verify_freeze_manifest(manifest_path=freeze_path, repo_root=box)

    # Restrict phone eligibility so phone cannot reach 40% target (only 3/15 = 20% fit)
    from aegis.provenance import format_evidence_prompt

    scns = load_split_jsonl(syn_held_path)
    # Pick 1st scenario from 3 distinct regimes (1 each of 3 per regime -> 3/15 = 20% < 40%)
    picked = [scns[0], scns[3], scns[6]] if len(scns) >= 9 else scns[:3]
    small_three_prompts = {
        format_evidence_prompt(s, c)
        for s in picked
        for c in (EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED)
    }

    def _capped_token_counter(prompt: str) -> int:
        if prompt in small_three_prompts:
            return 600
        return 1900  # Exceeds 2048 - 512 - 64 = 1472 budget

    mac = _SyntheticFixtureBackend("mac_ollama", "synthetic_mac", context_length=4096)
    phone = _SyntheticFixtureBackend(
        "xiaomi_llama_server",
        "synthetic_xiaomi",
        context_length=2048,
        timeout_calls={1},
        malformed_calls={4},
    )
    run_out = run_confirmatory_v2_evaluation(
        mac=mac,
        phone=phone,
        count_phone_tokens=_capped_token_counter,
        calibration_params_path=cal_path,
        confirmatory_run_id=rehearsal_id,
        protocol_mode="R1",
        freeze_manifest_path=freeze_path,
        splits_dir=syn_dir,
        output_root=box,
        phone_target_fraction=0.40,
        max_tokens=512,
        allow_mac_recovery=True,
        dry_run_fixture=True,
    )

    bundle = write_confirmatory_report_bundle(
        run_dir=Path(run_out["raw_run_dir"]),
        scenarios_path=syn_held_path,
        report_data=run_out,
        output_dir=box / "artifacts" / "reports" / rehearsal_id,
        is_fixture_test_data=True,
    )

    # Negative tamper test: modify a tracked file in the sandbox and verify check fails
    (box / "configs" / "study_config.yaml").write_text(
        (box / "configs" / "study_config.yaml").read_text(encoding="utf-8") + "\n# tampered\n",
        encoding="utf-8",
    )
    verify_tampered = verify_freeze_manifest(manifest_path=freeze_path, repo_root=box)

    return {
        "rehearsal_id": rehearsal_id,
        "sandbox_root": str(box),
        "frozen_protocol_mode": frozen.protocol_mode,
        "frozen_holm_endpoints": frozen.holm_family_endpoints,
        "initial_verify": verify_ok,
        "tampered_verify": verify_tampered,
        "assignment_summary": run_out["assignment_summary"],
        "recovery_sensitivity_summary": {
            "recovery_scenario_count": run_out["recovery_sensitivity_analysis"][
                "recovery_scenario_count"
            ],
            "recovery_condition_event_count": run_out["recovery_sensitivity_analysis"][
                "recovery_condition_event_count"
            ],
        },
        "report_bundle": bundle,
        "real_repo_frozen_manifest_exists": (
            real_root / "artifacts" / "manifests" / "frozen_protocol.json"
        ).exists(),
    }
