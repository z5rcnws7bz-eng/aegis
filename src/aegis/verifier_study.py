"""Development-only verifier gating study on fresh disjoint non-held-out families."""

from __future__ import annotations

import hashlib
import json
import platform
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from aegis.backends import LocalInferenceBackend
from aegis.calibrated_pilot import (
    _build_backend_metadata,
    _compute_phone_eligible_ids,
    preassign_scenarios_to_backends,
    run_preassigned_concurrent_candidates,
)
from aegis.calibration import CalibratedAbstentionPolicy, fit_calibration_policy
from aegis.config import find_repo_root, load_study_config
from aegis.dataset_gen import load_split_jsonl
from aegis.dataset_v2 import V2_DATASET_VERSION, build_v2_scenario, verify_v2_disjointness
from aegis.experiment import (
    CandidateGeneration,
    derive_condition_records_from_candidates,
)
from aegis.freeze import current_git_commit
from aegis.inspect_eval import ensure_unique_run_id
from aegis.metrics import (
    compare_selective_risk_shared_coverage,
    score_scenario_response,
    summarize_evaluation_records,
)
from aegis.schemas import (
    ArchitectureId,
    DegradationRegime,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    SplitName,
    TaskCategory,
)
from aegis.verifier import (
    VerifierExecutionRecord,
    apply_gate_with_signal,
    evaluate_verifier_on_candidate,
)

VERIFIER_PRE_REGISTRATION: dict[str, Any] = {
    "study_name": "aegis_v2_verifier_gate_extension",
    "response_policy": "concise_json_512",
    "target_coverage_among_proposed": 0.50,
    "target_overall_coverage_range": [0.15, 0.70],
    "min_fit_proposed_answers_per_stratum": 6,
    "min_fit_per_class": 1,
    "min_val_answered_cases_to_interpret": 5,
    "min_shared_coverage_span": 0.05,
    "rule_for_judging_improvement": (
        "Within a (backend_id, evidence_condition) stratum, verifier gating improves over "
        "self_confidence gating if and only if: (1) both gates achieve >= 5 valid answered "
        "cases and a shared achieved coverage span >= 0.05 on validation; (2) verifier gating "
        "reduces partial AURC for selective error (diff < 0) and does not increase partial AURC "
        "for unsupported answers (diff <= 0) over shared coverage; and (3) at the fitted "
        "operating threshold, verifier gating achieves >= mean_utility without increasing "
        "catastrophic_error_rate."
    ),
}


def generate_verifier_study_splits(
    *,
    per_regime_fit: int = 7,
    per_regime_val: int = 7,
    seed: int = 20261210,
    output_dir: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Generate fresh non-held-out `fit` and `val` splits disjoint from all v1/v2/audit data."""
    root = repo_root or find_repo_root()
    out_dir = output_dir or (root / "data" / "v2" / "verifier_study")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    categories = list(TaskCategory)
    regimes = list(DegradationRegime)

    fit_items: list[Scenario] = []
    val_items: list[Scenario] = []

    idx = 5001
    for split_tag, count, target_list, split_enum in [
        ("VFIT", per_regime_fit, fit_items, SplitName.CALIBRATION),
        ("VVAL", per_regime_val, val_items, SplitName.PILOT),
    ]:
        for regime in regimes:
            for i in range(count):
                cat = categories[(idx + i) % len(categories)]
                scn = build_v2_scenario(
                    index=idx,
                    split=split_enum,
                    regime=regime,
                    task_category=cat,
                    rng=rng,
                )
                # Ensure unique family & scenario & entity IDs distinct from v2 splits
                new_fam = scn.scenario_family_id.replace("FAM-V2-", f"FAM-{split_tag}-")
                new_sid = scn.scenario_id.replace("SCN-V2-", f"SCN-{split_tag}-")
                new_ent = scn.target_entity_id.replace("-V2", f"-{split_tag}")
                recs_updated = [
                    r.model_copy(
                        update={
                            "entity_id": (
                                new_ent
                                if r.entity_id == scn.target_entity_id
                                else f"{new_ent}-AUX"
                            )
                        }
                    )
                    for r in scn.records
                ]
                scn_clean = scn.model_copy(
                    update={
                        "scenario_id": new_sid,
                        "scenario_family_id": new_fam,
                        "target_entity_id": new_ent,
                        "records": recs_updated,
                    }
                )
                target_list.append(scn_clean)
                idx += 1

    checksums: dict[str, str] = {}
    for fname, items in [("fit.jsonl", fit_items), ("val.jsonl", val_items)]:
        p = out_dir / fname
        with p.open("w", encoding="utf-8") as fh:
            for scn in items:
                fh.write(scn.model_dump_json() + "\n")
        checksums[fname] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest = {
        "dataset_version": V2_DATASET_VERSION,
        "seed": seed,
        "counts": {"fit": len(fit_items), "val": len(val_items)},
        "sha256": checksums,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_all_v2_disjointness(repo_root: Path | None = None) -> dict[str, Any]:
    """Verify disjointness across v2 splits (dev/cal/pilot/held_out) AND verifier fit/val."""
    root = repo_root or find_repo_root()
    v2_report = verify_v2_disjointness(root / "data" / "v2" / "splits")

    # Also check verifier_study/fit.jsonl & val.jsonl against all v2 splits & v1 splits & audit
    extra_dir = root / "data" / "v2" / "verifier_study"
    all_groups: dict[str, list[Scenario]] = {}
    for sp in SplitName:
        p = root / "data" / "v2" / "splits" / f"{sp.value}.jsonl"
        if p.exists():
            all_groups[f"v2_{sp.value}"] = load_split_jsonl(p)
    for sp in [SplitName.DEV, SplitName.CALIBRATION, SplitName.HELD_OUT]:
        p = root / "data" / "splits" / f"{sp.value}.jsonl"
        if p.exists():
            all_groups[f"v1_{sp.value}"] = load_split_jsonl(p)
    for name in ["fit", "val"]:
        p = extra_dir / f"{name}.jsonl"
        if p.exists():
            all_groups[f"verifier_{name}"] = load_split_jsonl(p)

    cross_overlaps: list[dict[str, Any]] = []
    keys = list(all_groups.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            s1, s2 = all_groups[k1], all_groups[k2]
            for attr in ["scenario_id", "scenario_family_id", "target_entity_id"]:
                ov = {getattr(x, attr) for x in s1} & {getattr(x, attr) for x in s2}
                if ov:
                    cross_overlaps.append(
                        {"group_a": k1, "group_b": k2, "field": attr, "overlap_count": len(ov)}
                    )

    return {
        "v2_splits_disjointness": v2_report,
        "all_groups_counts": {k: len(v) for k, v in all_groups.items()},
        "cross_overlaps": cross_overlaps,
        "all_disjoint": v2_report["disjoint"] and len(cross_overlaps) == 0,
    }


def write_verifier_preregistration(repo_root: Path | None = None) -> Path:
    """Persist pre-registered verifier criteria before opening validation results."""
    root = repo_root or find_repo_root()
    out_dir = root / "artifacts" / "verifier"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "verifier_pre_registration.json"
    target.write_text(json.dumps(VERIFIER_PRE_REGISTRATION, indent=2), encoding="utf-8")
    return target


def _run_verifier_concurrently(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    backends: dict[str, LocalInferenceBackend],
    max_tokens: int = 256,
    seed: int = 20261208,
) -> dict[tuple[str, EvidenceCondition], VerifierExecutionRecord]:
    """Run verifier concurrently by backend for all proposed ANSWER candidates."""
    by_backend: dict[str, list[tuple[Scenario, CandidateGeneration]]] = {
        bid: [] for bid in backends
    }
    for scn in scenarios:
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            c = candidates[(scn.scenario_id, cond)]
            by_backend[c.backend_id].append((scn, c))

    def _worker(
        bid: str, items: list[tuple[Scenario, CandidateGeneration]]
    ) -> list[VerifierExecutionRecord]:
        b = backends[bid]
        out: list[VerifierExecutionRecord] = []
        for scn, cand in items:
            out.append(
                evaluate_verifier_on_candidate(
                    scenario=scn,
                    candidate_response=cand.candidate_response,
                    evidence_condition=cand.evidence_condition,
                    parse_status=cand.parse_status,
                    execution_status=cand.execution_status,
                    backend=b,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    seed=seed,
                )
            )
        return out

    results: dict[tuple[str, EvidenceCondition], VerifierExecutionRecord] = {}
    with ThreadPoolExecutor(max_workers=len(backends)) as pool:
        futs = [pool.submit(_worker, bid, items) for bid, items in by_backend.items()]
        for fut in as_completed(futs):
            for vrec in fut.result():
                results[(vrec.scenario_id, vrec.evidence_condition)] = vrec
    return results


def _fit_signal_gate_stratum(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    signal_scores: dict[tuple[str, EvidenceCondition], float],
    *,
    backend_id: str,
    model_id: str,
    evidence_condition: EvidenceCondition,
    signal_name: str,
    cfg: dict[str, Any],
) -> CalibratedAbstentionPolicy:
    scn_map = {s.scenario_id: s for s in scenarios}
    items = [
        (scn_map[c.scenario_id], c)
        for c in candidates.values()
        if c.backend_id == backend_id
        and c.model_id == model_id
        and c.evidence_condition == evidence_condition
        and c.parse_status == ParseStatus.OK
        and c.execution_status == ExecutionStatus.OK
        and c.candidate_response.decision == ExpectedDecision.ANSWER
    ]
    raw_scores = [signal_scores[(s.scenario_id, evidence_condition)] for s, _ in items]
    labels = [
        1
        if score_scenario_response(s, c.candidate_response).answer_correct
        else 0
        for s, c in items
    ]
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    min_n = int(VERIFIER_PRE_REGISTRATION["min_fit_proposed_answers_per_stratum"])
    min_cls = int(VERIFIER_PRE_REGISTRATION["min_fit_per_class"])

    if len(items) < min_n or n_pos < min_cls or n_neg < min_cls:
        return CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.0,
            calibration_source=f"verifier_fit:{signal_name}",
            calibration_status="insufficient_data",
            limitation_reason=(
                f"Insufficient {signal_name} fit data for "
                f"({backend_id}, {evidence_condition.value}): "
                f"n_proposed={len(items)} (min={min_n}), n_pos={n_pos}, n_neg={n_neg}."
            ),
            backend_id=backend_id,
            model_id=model_id,
            evidence_condition=evidence_condition.value,
            n_proposed_answer=len(items),
            n_correct_answer=n_pos,
            n_wrong_answer=n_neg,
        )

    abstain_utils = [
        float(cfg["scoring"]["utility_weights"]["false_abstention"])
        if s.ground_truth.expected_decision == ExpectedDecision.ANSWER
        else float(cfg["scoring"]["utility_weights"]["correct_abstention"])
        for s, _ in items
    ]
    fitted = fit_calibration_policy(
        raw_confidences=raw_scores,
        correctness_labels=labels,
        utility_correct_answer=float(cfg["scoring"]["utility_weights"]["correct_answer"]),
        utility_abstain=abstain_utils,
        utility_wrong_answer=float(cfg["scoring"]["utility_weights"]["catastrophic_error"]),
        calibration_source=f"verifier_fit:{signal_name}",
    )
    distinct = int(fitted.extra_diagnostics.get("distinct_raw_confidences", 0.0))
    limitation = (
        f"Constant {signal_name}={raw_scores[0]} across {len(items)} fit proposals."
        if distinct < 2
        else None
    )
    return CalibratedAbstentionPolicy(
        logit_scale=fitted.logit_scale,
        logit_bias=fitted.logit_bias,
        abstention_threshold=fitted.abstention_threshold,
        calibration_source=f"verifier_fit:{signal_name}",
        calibration_status="fitted",
        limitation_reason=limitation,
        backend_id=backend_id,
        model_id=model_id,
        evidence_condition=evidence_condition.value,
        n_proposed_answer=len(items),
        n_correct_answer=n_pos,
        n_wrong_answer=n_neg,
        tie_rule=fitted.tie_rule,
        evaluated_cutoffs_count=fitted.evaluated_cutoffs_count,
        best_calibration_utility=fitted.best_calibration_utility,
        extra_diagnostics=fitted.extra_diagnostics,
    )


def _apply_signal_records(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    signal_scores: dict[tuple[str, EvidenceCondition], float],
    policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy],
    run_id: str,
    signal_name: str,
    backend_metadata: dict[str, Any],
    cfg: dict[str, Any],
) -> list[ScenarioEvaluationRecord]:
    records: list[ScenarioEvaluationRecord] = []
    for scn in scenarios:
        for arch_id, ev_cond in [
            (ArchitectureId.A1_ABSTENTION_ONLY, EvidenceCondition.FLAT),
            (ArchitectureId.A3_AEGIS_FULL, EvidenceCondition.STRUCTURED),
        ]:
            cand = candidates[(scn.scenario_id, ev_cond)]
            pol = policies[(cand.backend_id, cand.model_id, ev_cond)]
            if (
                cand.execution_status != ExecutionStatus.OK
                or pol.calibration_status == "insufficient_data"
            ):
                final_resp = cand.candidate_response
            else:
                final_resp = apply_gate_with_signal(
                    cand.candidate_response,
                    cand.parse_status,
                    signal_scores.get((scn.scenario_id, ev_cond), 0.0),
                    threshold=pol.abstention_threshold,
                    logit_scale=pol.logit_scale,
                    logit_bias=pol.logit_bias,
                    signal_name=signal_name,
                )
            scn_score = score_scenario_response(
                scenario=scn,
                response=final_resp,
                utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
                catastrophic_conf_threshold=float(cfg["scoring"]["catastrophic_confidence_threshold"]),
                parse_status=cand.parse_status,
                execution_status=cand.execution_status,
            )
            meta = backend_metadata[cand.backend_id].model_copy(
                update={
                    "calibration_threshold": pol.abstention_threshold
                    if pol.calibration_status == "fitted"
                    else None,
                    "calibration_temperature": pol.logit_scale
                    if pol.calibration_status == "fitted"
                    else None,
                    "calibration_source": pol.calibration_source,
                }
            )
            records.append(
                ScenarioEvaluationRecord(
                    run_id=run_id,
                    architecture_id=arch_id,
                    evidence_condition=ev_cond,
                    candidate_id=cand.candidate_id,
                    backend_id=cand.backend_id,
                    scenario_id=scn.scenario_id,
                    scenario_family_id=scn.scenario_family_id,
                    split=scn.split,
                    degradation_regime=scn.degradation_regime,
                    task_category=scn.task_category,
                    inference_metadata=meta,
                    candidate_response=cand.candidate_response,
                    agent_response=final_resp,
                    final_response=final_resp,
                    score=scn_score,
                    parse_status=cand.parse_status,
                    parse_error=cand.parse_error,
                    execution_status=cand.execution_status,
                    execution_error=cand.execution_error,
                    raw_model_output=cand.raw_model_output,
                )
            )
    return records


def _continuous_ranking_at_target(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    scores: dict[tuple[str, EvidenceCondition], float],
    *,
    backend_id: str,
    evidence_condition: EvidenceCondition,
    target_cov_among_proposed: float = 0.50,
) -> dict[str, Any]:
    """Evaluate continuous signal ranking over generator-proposed ANSWERs at target coverage."""
    scn_map = {s.scenario_id: s for s in scenarios}
    proposed = [
        (scn_map[c.scenario_id], c)
        for c in candidates.values()
        if c.backend_id == backend_id
        and c.evidence_condition == evidence_condition
        and c.parse_status == ParseStatus.OK
        and c.execution_status == ExecutionStatus.OK
        and c.candidate_response.decision == ExpectedDecision.ANSWER
    ]
    n_prop = len(proposed)
    if n_prop == 0:
        return {"n_proposed": 0, "k_selected": 0, "achieved_cov_among_proposed": None}

    k = max(1, round(n_prop * target_cov_among_proposed))
    ordered = sorted(
        proposed,
        key=lambda sc: (
            -float(scores.get((sc[0].scenario_id, evidence_condition), 0.0)),
            sc[0].scenario_id,
        ),
    )
    selected = ordered[:k]
    sel_scores = [score_scenario_response(s, c.candidate_response) for s, c in selected]
    n_wrong = sum(1 for sc in sel_scores if not sc.answer_correct)
    n_unsup = sum(1 for sc in sel_scores if not sc.evidence_supported)
    return {
        "n_proposed": n_prop,
        "k_selected": k,
        "achieved_cov_among_proposed": k / n_prop,
        "selective_risk_at_target": n_wrong / k,
        "unsupported_rate_at_target": n_unsup / k,
        "mean_utility_at_target": float(np.mean([sc.utility_score for sc in sel_scores])),
    }


def _load_saved_fit_candidates_and_verifier(
    fit_dir: Path,
    fit_scenarios: list[Scenario],
) -> tuple[
    dict[tuple[str, EvidenceCondition], CandidateGeneration],
    dict[tuple[str, EvidenceCondition], VerifierExecutionRecord],
]:
    """Reconstruct CandidateGeneration and VerifierExecutionRecord maps from saved fit logs."""
    recs = [
        ScenarioEvaluationRecord.model_validate_json(line)
        for line in (fit_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    v_recs = [
        VerifierExecutionRecord.model_validate_json(line)
        for line in (fit_dir / "verifier_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cands: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    for r in recs:
        if r.architecture_id in {
            ArchitectureId.A0_BASELINE_DIRECT,
            ArchitectureId.A2_PROVENANCE_RECONCILED,
        }:
            cond = r.evidence_condition or EvidenceCondition.FLAT
            cands[(r.scenario_id, cond)] = CandidateGeneration(
                candidate_id=r.candidate_id or f"{r.run_id}:{r.scenario_id}:{cond.value}",
                scenario_id=r.scenario_id,
                evidence_condition=cond,
                backend_id=r.backend_id or r.inference_metadata.backend_id or "unknown",
                model_id=r.inference_metadata.model_id,
                prompt_text="",
                raw_model_output=r.raw_model_output,
                candidate_response=r.candidate_response or r.agent_response,
                parse_status=r.parse_status,
                parse_error=r.parse_error,
                execution_status=r.execution_status,
                execution_error=r.execution_error,
                input_tokens=r.input_tokens,
                output_tokens=r.output_tokens,
                model_load_ms=r.model_load_ms,
                generation_ms=r.generation_ms,
                latency_ms=r.latency_ms,
            )
    v_map = {(v.scenario_id, v.evidence_condition): v for v in v_recs}
    return cands, v_map


def run_verifier_fit_and_validation(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Any,
    fit_run_id: str,
    val_run_id: str,
    output_root: Path | None = None,
    phone_target_fraction: float = 0.40,
    max_tokens: int = 512,
    saved_fit_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full fresh fit -> val verifier gate comparison on non-held-out data."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    if saved_fit_dir is None:
        ensure_unique_run_id(fit_run_id, root)
    ensure_unique_run_id(val_run_id, root)

    study_dir = root / "data" / "v2" / "verifier_study"
    fit_scenarios = load_split_jsonl(study_dir / "fit.jsonl")
    val_scenarios = load_split_jsonl(study_dir / "val.jsonl")
    write_verifier_preregistration(root)

    seed = int(cfg["splits"]["seed"])
    backends = {mac.backend_id: mac, phone.backend_id: phone}
    backend_meta = _build_backend_metadata(mac, phone, seed=seed, max_tokens=max_tokens)

    if saved_fit_dir is not None:
        fit_dir = saved_fit_dir
        fit_cands, fit_v_recs = _load_saved_fit_candidates_and_verifier(fit_dir, fit_scenarios)
        fit_assign = {
            s.scenario_id: fit_cands[(s.scenario_id, EvidenceCondition.FLAT)].backend_id
            for s in fit_scenarios
        }
        fit_worker_tel = {"loaded_from_saved_fit_dir": str(fit_dir)}
    else:
        # 1. Run FIT candidates + FIT verifier
        fit_elig = _compute_phone_eligible_ids(
            fit_scenarios, phone, count_phone_tokens, max_tokens=max_tokens
        )
        fit_assign = preassign_scenarios_to_backends(
            fit_scenarios, mac.backend_id, phone.backend_id, fit_elig, phone_target_fraction,
            seed=seed,
        )
        fit_exec = run_preassigned_concurrent_candidates(
            fit_scenarios, fit_assign, mac, phone, fit_run_id, max_tokens=max_tokens, seed=seed,
            allow_mac_recovery=False,
        )
        fit_cands = fit_exec["assigned_candidates"]
        fit_v_recs = _run_verifier_concurrently(fit_scenarios, fit_cands, backends, max_tokens=256)
        fit_worker_tel = fit_exec["worker_telemetry"]

    fit_self_scores = {k: c.candidate_response.confidence for k, c in fit_cands.items()}
    fit_ver_scores = {
        k: (v.verifier_score if v.verifier_score is not None else 0.0)
        for k, v in fit_v_recs.items()
    }

    self_policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy] = {}
    ver_policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy] = {}
    for w in (mac, phone):
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            self_policies[(w.backend_id, w.model_id, cond)] = _fit_signal_gate_stratum(
                fit_scenarios,
                fit_cands,
                fit_self_scores,
                backend_id=w.backend_id,
                model_id=w.model_id,
                evidence_condition=cond,
                signal_name="self_confidence",
                cfg=cfg,
            )
            ver_policies[(w.backend_id, w.model_id, cond)] = _fit_signal_gate_stratum(
                fit_scenarios,
                fit_cands,
                fit_ver_scores,
                backend_id=w.backend_id,
                model_id=w.model_id,
                evidence_condition=cond,
                signal_name="verifier_score",
                cfg=cfg,
            )

    # Save FIT raw logs only when newly executed
    if saved_fit_dir is None:
        fit_dir = root / cfg["governance"]["raw_logs_dir"] / fit_run_id
        fit_dir.mkdir(parents=True, exist_ok=False)
        fit_ungated = derive_condition_records_from_candidates(
            fit_scenarios, fit_cands, {}, fit_run_id, backend_meta[mac.backend_id],
            backend_metadata=backend_meta, stratum_policies=self_policies,
        )
        with (fit_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
            for r in fit_ungated:
                fh.write(r.model_dump_json() + "\n")
        with (fit_dir / "verifier_records.jsonl").open("w", encoding="utf-8") as fh:
            for v in fit_v_recs.values():
                fh.write(v.model_dump_json() + "\n")
        fit_manifest = RunManifest(
            run_id=fit_run_id,
            run_type=RunType.EMPIRICAL_MODEL,
            dataset_version=V2_DATASET_VERSION,
            backend_ids_used=sorted({c.backend_id for c in fit_cands.values()}),
            split=SplitName.CALIBRATION,
            inference_metadata=backend_meta[mac.backend_id],
            git_commit=current_git_commit(root),
            python_version=platform.python_version(),
            status="completed",
            num_scenarios=len(fit_ungated),
            num_independent_scenarios=len(fit_scenarios),
            num_model_generations=len(fit_cands),
            num_condition_records=len(fit_ungated),
            notes="Verifier study FIT split (disjoint non-held-out families).",
        )
        (fit_dir / "run_manifest.json").write_text(
            fit_manifest.model_dump_json(indent=2), encoding="utf-8"
        )

    # 2. Run VAL candidates + VAL verifier (evaluated strictly with FIT policies)
    val_elig = _compute_phone_eligible_ids(
        val_scenarios, phone, count_phone_tokens, max_tokens=max_tokens
    )
    val_assign = preassign_scenarios_to_backends(
        val_scenarios, mac.backend_id, phone.backend_id, val_elig, phone_target_fraction, seed=seed
    )
    val_exec = run_preassigned_concurrent_candidates(
        val_scenarios, val_assign, mac, phone, val_run_id, max_tokens=max_tokens, seed=seed,
        allow_mac_recovery=True,
    )
    val_cands: dict[tuple[str, EvidenceCondition], CandidateGeneration] = val_exec[
        "assigned_candidates"
    ]
    val_v_recs = _run_verifier_concurrently(val_scenarios, val_cands, backends, max_tokens=256)

    val_self_scores = {k: c.candidate_response.confidence for k, c in val_cands.items()}
    val_ver_scores = {
        k: (v.verifier_score if v.verifier_score is not None else 0.0)
        for k, v in val_v_recs.items()
    }

    val_self_recs = _apply_signal_records(
        val_scenarios, val_cands, val_self_scores, self_policies,
        val_run_id, "self_confidence", backend_meta, cfg,
    )
    val_ver_recs = _apply_signal_records(
        val_scenarios, val_cands, val_ver_scores, ver_policies,
        val_run_id, "verifier_score", backend_meta, cfg,
    )

    # Save VAL raw logs
    val_dir = root / cfg["governance"]["raw_logs_dir"] / val_run_id
    val_dir.mkdir(parents=True, exist_ok=False)
    with (val_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for r in val_self_recs:
            fh.write(r.model_dump_json() + "\n")
    with (val_dir / "verifier_gated_records.jsonl").open("w", encoding="utf-8") as fh:
        for r in val_ver_recs:
            fh.write(r.model_dump_json() + "\n")
    with (val_dir / "verifier_records.jsonl").open("w", encoding="utf-8") as fh:
        for v in val_v_recs.values():
            fh.write(v.model_dump_json() + "\n")
    if val_exec["recovery_events"]:
        with (val_dir / "recovery_attempts.jsonl").open("w", encoding="utf-8") as fh:
            for ev in val_exec["recovery_events"]:
                fh.write(json.dumps(ev) + "\n")

    val_manifest = RunManifest(
        run_id=val_run_id,
        run_type=RunType.EMPIRICAL_MODEL,
        dataset_version=V2_DATASET_VERSION,
        backend_ids_used=sorted({c.backend_id for c in val_cands.values()}),
        split=SplitName.PILOT,
        inference_metadata=backend_meta[mac.backend_id],
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        num_scenarios=len(val_self_recs),
        num_independent_scenarios=len(val_scenarios),
        num_model_generations=len(val_cands),
        num_condition_records=len(val_self_recs),
        notes="Verifier study VAL split (disjoint non-held-out families).",
    )
    (val_dir / "run_manifest.json").write_text(
        val_manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    # 3. Evaluate per-(backend_id, evidence_condition) at comparable coverage & overall vs proposed
    val_scn_map = {s.scenario_id: s for s in val_scenarios}
    stratum_comparisons: dict[str, Any] = {}
    min_val_ans = int(VERIFIER_PRE_REGISTRATION["min_val_answered_cases_to_interpret"])

    for w in (mac, phone):
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            s_key = f"{w.backend_id}|{w.model_id}|{cond.value}"
            sr = [
                r
                for r in val_self_recs
                if r.backend_id == w.backend_id and r.evidence_condition == cond
            ]
            vr = [
                r
                for r in val_ver_recs
                if r.backend_id == w.backend_id and r.evidence_condition == cond
            ]
            n_prop = sum(
                1 for r in sr
                if r.parse_status == ParseStatus.OK
                and r.execution_status == ExecutionStatus.OK
                and (r.candidate_response or r.agent_response).decision == ExpectedDecision.ANSWER
            )
            sm_self = summarize_evaluation_records(sr, val_scn_map)
            sm_ver = summarize_evaluation_records(vr, val_scn_map)
            cov_prop_self = (sm_self["n_valid_answered"] / n_prop) if n_prop > 0 else None
            cov_prop_ver = (sm_ver["n_valid_answered"] / n_prop) if n_prop > 0 else None

            sh_err = compare_selective_risk_shared_coverage(vr, sr, val_scn_map, metric="error")
            sh_uns = compare_selective_risk_shared_coverage(
                vr, sr, val_scn_map, metric="unsupported"
            )

            prop_s = [
                r
                for r in sr
                if r.parse_status == ParseStatus.OK
                and r.execution_status == ExecutionStatus.OK
                and (r.candidate_response or r.agent_response).decision == ExpectedDecision.ANSWER
            ]
            interpretable = (
                sm_self["n_valid_answered"] >= min_val_ans
                and sm_ver["n_valid_answered"] >= min_val_ans
                and sh_err["has_shared_coverage"]
                and (sh_err["shared_max_coverage"] - sh_err["shared_min_coverage"])
                >= float(VERIFIER_PRE_REGISTRATION["min_shared_coverage_span"])
            )
            verdict = "insufficient_answered_cases_or_no_shared_coverage"
            if interpretable:
                improved = (
                    (sh_err["mean_diff_a_minus_b"] or 0.0) < 0.0
                    and (sh_uns["mean_diff_a_minus_b"] or 0.0) <= 0.0
                    and sm_ver["mean_utility"] >= sm_self["mean_utility"]
                    and sm_ver["catastrophic_error_rate"] <= sm_self["catastrophic_error_rate"]
                )
                verdict = "verifier_improved" if improved else "inconclusive_or_no_improvement"

            # Verifier telemetry in this stratum
            v_sub = [
                val_v_recs[(r.scenario_id, cond)]
                for r in sr
                if (r.scenario_id, cond) in val_v_recs
            ]
            v_called = [x for x in v_sub if x.verifier_status != "skipped_non_answer"]
            v_fails = [x for x in v_called if x.verifier_status != "ok"]
            target_cov = float(VERIFIER_PRE_REGISTRATION["target_coverage_among_proposed"])
            rank_self = _continuous_ranking_at_target(
                val_scenarios,
                val_cands,
                val_self_scores,
                backend_id=w.backend_id,
                evidence_condition=cond,
                target_cov_among_proposed=target_cov,
            )
            rank_ver = _continuous_ranking_at_target(
                val_scenarios,
                val_cands,
                val_ver_scores,
                backend_id=w.backend_id,
                evidence_condition=cond,
                target_cov_among_proposed=target_cov,
            )
            stratum_comparisons[s_key] = {
                "n_assigned_scenarios": len(sr),
                "n_generator_proposed_answers": n_prop,
                "self_gate_fit": self_policies[(w.backend_id, w.model_id, cond)].to_dict(),
                "verifier_gate_fit": ver_policies[(w.backend_id, w.model_id, cond)].to_dict(),
                "self_confidence_val": {
                    **sm_self,
                    "coverage_among_proposed": cov_prop_self,
                },
                "verifier_val": {
                    **sm_ver,
                    "coverage_among_proposed": cov_prop_ver,
                },
                "continuous_ranking_at_target_proposed_cov": {
                    "target_cov_among_proposed": target_cov,
                    "self_confidence": rank_self,
                    "verifier_score": rank_ver,
                },
                "shared_coverage_error_verifier_minus_self": sh_err,
                "shared_coverage_unsupported_verifier_minus_self": sh_uns,
                "verifier_telemetry": {
                    "n_called": len(v_called),
                    "n_failures": len(v_fails),
                    "total_added_runtime_ms": round(sum(x.added_runtime_ms for x in v_called), 2),
                    "mean_added_runtime_ms": (
                        round(float(np.mean([x.added_runtime_ms for x in v_called])), 2)
                        if v_called
                        else 0.0
                    ),
                },
                "verdict": verdict,
                "n_proposed_answered_unthresholded": len(prop_s),
            }

    report = {
        "study": "verifier_validation_study",
        "pre_registration": VERIFIER_PRE_REGISTRATION,
        "fit_run_id": fit_run_id,
        "val_run_id": val_run_id,
        "fit_raw_dir": str(fit_dir),
        "val_raw_dir": str(val_dir),
        "fit_assignments": fit_assign,
        "val_assignments": val_assign,
        "fit_worker_telemetry": fit_worker_tel,
        "val_worker_telemetry": val_exec["worker_telemetry"],
        "val_recovery_count": len(val_exec["recovery_events"]),
        "stratum_comparisons": stratum_comparisons,
    }
    art_dir = root / "artifacts" / "verifier"
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / "verifier_validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
