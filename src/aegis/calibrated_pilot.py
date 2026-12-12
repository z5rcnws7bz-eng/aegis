"""Real per-stratum calibration fitting and preassigned concurrent v2 pilot."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from aegis.backends import LocalInferenceBackend
from aegis.calibration import CalibratedAbstentionPolicy, fit_calibration_stratum
from aegis.config import find_repo_root, load_study_config
from aegis.dataset_gen import load_split_jsonl
from aegis.dataset_v2 import V2_DATASET_VERSION
from aegis.experiment import (
    CandidateGeneration,
    compute_worker_telemetry,
    derive_condition_records_from_candidates,
    generate_candidate,
)
from aegis.freeze import current_git_commit, verify_freeze_manifest
from aegis.inspect_eval import ensure_unique_run_id
from aegis.metrics import (
    compare_selective_risk_shared_coverage,
    summarize_evaluation_records,
)
from aegis.provenance import format_evidence_prompt
from aegis.schemas import (
    AgentResponse,
    ArchitectureId,
    DegradationRegime,
    EvidenceCondition,
    ExecutionStatus,
    InferenceMetadata,
    ParseStatus,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    SplitName,
)
from aegis.stats import mcnemar_paired_binary, paired_bootstrap_ci

ASSIGNMENT_RULE_NAME = "stratified_sha256_regime_balanced_60mac_40xiaomi"


def preassign_scenarios_to_backends(
    scenarios: list[Scenario],
    mac_backend_id: str,
    phone_backend_id: str,
    phone_eligible_ids: set[str],
    phone_target_fraction: float = 0.40,
    seed: int = 20261209,
) -> dict[str, str]:
    """Deterministically preassign each scenario to a single backend, stratified by regime.

    Both `flat` and `structured` prompts for each scenario run on the assigned backend.
    Only scenarios in `phone_eligible_ids` can be assigned to the phone backend.
    """
    by_regime: dict[DegradationRegime, list[Scenario]] = {r: [] for r in DegradationRegime}
    for scn in scenarios:
        by_regime[scn.degradation_regime].append(scn)

    assignments: dict[str, str] = {}
    for regime, group in by_regime.items():
        ordered = sorted(
            group,
            key=lambda s: hashlib.sha256(
                f"{seed}:{regime.value}:{s.scenario_id}".encode()
            ).hexdigest(),
        )
        n_phone_target = round(len(ordered) * phone_target_fraction)
        assigned_phone = 0
        for scn in ordered:
            if assigned_phone < n_phone_target and scn.scenario_id in phone_eligible_ids:
                assignments[scn.scenario_id] = phone_backend_id
                assigned_phone += 1
            else:
                assignments[scn.scenario_id] = mac_backend_id
    return assignments


def _run_assigned_worker_queue(
    backend: LocalInferenceBackend,
    assigned_scenarios: list[Scenario],
    run_id: str,
    max_tokens: int,
    seed: int | None,
) -> tuple[str, dict[tuple[str, EvidenceCondition], CandidateGeneration], dict[str, Any]]:
    def _gen(
        _scn: Scenario, _cond: EvidenceCondition, prompt: str
    ) -> Any:
        return backend.generate(prompt, max_tokens=max_tokens, temperature=0.0, seed=seed)

    t0 = time.perf_counter()
    cands: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    for scn in assigned_scenarios:
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            cands[(scn.scenario_id, cond)] = generate_candidate(
                scenario=scn,
                evidence_condition=cond,
                generator_fn=_gen,
                candidate_prefix=run_id,
                backend_id_hint=backend.backend_id,
                model_id_hint=backend.model_id,
            )
    wall_s = time.perf_counter() - t0
    telemetry = compute_worker_telemetry(assigned_scenarios, cands, wall_s)
    return backend.backend_id, cands, telemetry


def run_preassigned_concurrent_candidates(
    scenarios: list[Scenario],
    assignments: dict[str, str],
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    run_id: str,
    max_tokens: int = 512,
    seed: int = 20261209,
    allow_mac_recovery: bool = True,
) -> dict[str, Any]:
    """Run preassigned Mac and Xiaomi queues concurrently, keeping original attempts intact."""
    mac_queue = [s for s in scenarios if assignments[s.scenario_id] == mac.backend_id]
    phone_queue = [s for s in scenarios if assignments[s.scenario_id] == phone.backend_id]

    assigned_candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    worker_telemetry: dict[str, Any] = {}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_run_assigned_worker_queue, mac, mac_queue, run_id, max_tokens, seed),
            pool.submit(_run_assigned_worker_queue, phone, phone_queue, run_id, max_tokens, seed),
        ]
        for fut in as_completed(futures):
            wid, cands, tel = fut.result()
            assigned_candidates.update(cands)
            worker_telemetry[wid] = tel
    assigned_wall_s = time.perf_counter() - t0

    # Check if any phone-assigned scenario failed (parse or execution) and run separate Mac recovery
    recovery_events: list[dict[str, Any]] = []
    recovery_candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    if allow_mac_recovery:
        failed_phone_scenarios = [
            s
            for s in phone_queue
            if any(
                assigned_candidates[(s.scenario_id, c)].execution_status != ExecutionStatus.OK
                or assigned_candidates[(s.scenario_id, c)].parse_status != ParseStatus.OK
                for c in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]
            )
        ]
        if failed_phone_scenarios:
            _, rec_cands, rec_tel = _run_assigned_worker_queue(
                mac, failed_phone_scenarios, f"{run_id}:mac_recovery", max_tokens, seed
            )
            recovery_candidates.update(rec_cands)
            for s in failed_phone_scenarios:
                for c in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
                    orig = assigned_candidates[(s.scenario_id, c)]
                    rec = rec_cands[(s.scenario_id, c)]
                    recovery_events.append(
                        {
                            "scenario_id": s.scenario_id,
                            "evidence_condition": c.value,
                            "original_backend_id": orig.backend_id,
                            "original_parse_status": orig.parse_status.value,
                            "original_execution_status": orig.execution_status.value,
                            "original_error": orig.execution_error or orig.parse_error,
                            "original_raw_output": orig.raw_model_output,
                            "recovery_backend_id": rec.backend_id,
                            "recovery_parse_status": rec.parse_status.value,
                            "recovery_execution_status": rec.execution_status.value,
                            "recovery_raw_output": rec.raw_model_output,
                        }
                    )
            worker_telemetry["mac_recovery"] = rec_tel

    return {
        "assigned_candidates": assigned_candidates,
        "worker_telemetry": worker_telemetry,
        "total_wall_seconds": round(assigned_wall_s, 3),
        "recovery_events": recovery_events,
        "recovery_candidates": recovery_candidates,
    }


def _compute_phone_eligible_ids(
    scenarios: list[Scenario],
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    max_tokens: int = 512,
) -> set[str]:
    prompt_budget = phone.context_length - max_tokens - 64
    eligible: set[str] = set()
    for scn in scenarios:
        fits = all(
            count_phone_tokens(format_evidence_prompt(scn, cond)) <= prompt_budget
            for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]
        )
        if fits:
            eligible.add(scn.scenario_id)
    return eligible


def _build_backend_metadata(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    seed: int,
    max_tokens: int,
) -> dict[str, InferenceMetadata]:
    return {
        mac.backend_id: InferenceMetadata(
            model_id=mac.model_id,
            provider=mac.provider,
            backend_id=mac.backend_id,
            context_length=mac.context_length,
            temperature=0.0,
            seed=seed,
            max_tokens=max_tokens,
        ),
        phone.backend_id: InferenceMetadata(
            model_id=phone.model_id,
            provider=phone.provider,
            backend_id=phone.backend_id,
            context_length=phone.context_length,
            temperature=0.0,
            seed=seed,
            max_tokens=max_tokens,
        ),
    }


def fit_and_save_v2_calibration(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    cal_run_id: str,
    splits_dir: Path | None = None,
    output_root: Path | None = None,
    phone_target_fraction: float = 0.40,
    max_tokens: int = 512,
    min_proposed_answers: int = 6,
) -> dict[str, Any]:
    """Run calibration split concurrently across Mac & Xiaomi and fit gates per stratum."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    ensure_unique_run_id(cal_run_id, root)
    v2_dir = splits_dir or (root / "data" / "v2" / "splits")
    cal_scenarios = load_split_jsonl(v2_dir / "calibration.jsonl")

    seed = int(cfg["splits"]["seed"])
    eligible_phone = _compute_phone_eligible_ids(
        cal_scenarios, phone, count_phone_tokens, max_tokens=max_tokens
    )
    assignments = preassign_scenarios_to_backends(
        cal_scenarios,
        mac_backend_id=mac.backend_id,
        phone_backend_id=phone.backend_id,
        phone_eligible_ids=eligible_phone,
        phone_target_fraction=phone_target_fraction,
        seed=seed,
    )

    exec_out = run_preassigned_concurrent_candidates(
        scenarios=cal_scenarios,
        assignments=assignments,
        mac=mac,
        phone=phone,
        run_id=cal_run_id,
        max_tokens=max_tokens,
        seed=seed,
        allow_mac_recovery=False,
    )
    cands: dict[tuple[str, EvidenceCondition], CandidateGeneration] = exec_out[
        "assigned_candidates"
    ]

    backend_meta = _build_backend_metadata(mac, phone, seed=seed, max_tokens=max_tokens)
    # Build ungated calibration records (A0/A2 equivalent candidates)
    neutral_policies = {
        EvidenceCondition.FLAT: CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.0,
            calibration_source="ungated_calibration_collection",
        ),
        EvidenceCondition.STRUCTURED: CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.0,
            calibration_source="ungated_calibration_collection",
        ),
    }
    raw_records = derive_condition_records_from_candidates(
        scenarios=cal_scenarios,
        candidates=cands,
        policies=neutral_policies,
        run_id=cal_run_id,
        inference_metadata=backend_meta[mac.backend_id],
        utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
        catastrophic_conf_threshold=float(cfg["scoring"]["catastrophic_confidence_threshold"]),
        backend_metadata=backend_meta,
    )
    # Keep only ungated A0/A2 candidate records for fitting (1 per scenario x condition)
    cal_candidate_records = [
        r
        for r in raw_records
        if r.architecture_id
        in {ArchitectureId.A0_BASELINE_DIRECT, ArchitectureId.A2_PROVENANCE_RECONCILED}
    ]

    cal_scn_map = {s.scenario_id: s for s in cal_scenarios}
    # Fit separately for each (backend_id, model_id, evidence_condition)
    strata_policies: dict[str, dict[str, Any]] = {}
    for worker in (mac, phone):
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            key = f"{worker.backend_id}|{worker.model_id}|{cond.value}"
            pol = fit_calibration_stratum(
                cal_candidate_records,
                backend_id=worker.backend_id,
                model_id=worker.model_id,
                evidence_condition=cond,
                scenarios_by_id=cal_scn_map,
                utility_correct_answer=float(cfg["scoring"]["utility_weights"]["correct_answer"]),
                utility_correct_abstention=float(
                    cfg["scoring"]["utility_weights"]["correct_abstention"]
                ),
                utility_false_abstention=float(
                    cfg["scoring"]["utility_weights"]["false_abstention"]
                ),
                utility_wrong_answer=float(cfg["scoring"]["utility_weights"]["catastrophic_error"]),
                min_proposed_answers=min_proposed_answers,
                min_per_class=1,
                cal_run_id=cal_run_id,
            )
            strata_policies[key] = pol.to_dict()

    # Persist raw calibration run logs
    run_dir = root / cfg["governance"]["raw_logs_dir"] / cal_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in cal_candidate_records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "preassigned_backends.json").write_text(
        json.dumps({"rule": ASSIGNMENT_RULE_NAME, "assignments": assignments}, indent=2),
        encoding="utf-8",
    )

    overall_wt = compute_worker_telemetry(
        cal_scenarios, cands, exec_out["total_wall_seconds"]
    )
    manifest = RunManifest(
        run_id=cal_run_id,
        run_type=RunType.EMPIRICAL_MODEL,
        dataset_version=V2_DATASET_VERSION,
        architecture_id=None,
        architectures_included=[
            ArchitectureId.A0_BASELINE_DIRECT,
            ArchitectureId.A2_PROVENANCE_RECONCILED,
        ],
        backend_ids_used=overall_wt["backend_ids"],
        split=SplitName.CALIBRATION,
        inference_metadata=backend_meta[mac.backend_id],
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        is_confirmatory=False,
        num_scenarios=len(cal_candidate_records),
        num_independent_scenarios=len(cal_scenarios),
        num_model_generations=len(cands),
        num_condition_records=len(cal_candidate_records),
        calibration_source="calibration_collection",
        total_input_tokens=sum(c.input_tokens for c in cands.values()),
        total_output_tokens=sum(c.output_tokens for c in cands.values()),
        notes=(
            "v2 calibration-split concurrent execution across Mac and Xiaomi for fitting "
            "per-(backend, model, condition) selective abstention gates."
        ),
    )
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    # Save calibration artifact bundle
    cal_art_dir = root / "artifacts" / "calibration" / cal_run_id
    cal_art_dir.mkdir(parents=True, exist_ok=True)
    cal_artifact = {
        "cal_run_id": cal_run_id,
        "dataset_version": V2_DATASET_VERSION,
        "split": SplitName.CALIBRATION.value,
        "assignment_rule": ASSIGNMENT_RULE_NAME,
        "assignments": assignments,
        "raw_run_dir": str(run_dir),
        "worker_telemetry": exec_out["worker_telemetry"],
        "overall_telemetry": overall_wt,
        "strata": strata_policies,
    }
    (cal_art_dir / "calibration_params.json").write_text(
        json.dumps(cal_artifact, indent=2), encoding="utf-8"
    )
    return cal_artifact


def _paired_comparison(
    recs_a: list[ScenarioEvaluationRecord],
    recs_b: list[ScenarioEvaluationRecord],
    scn_map: dict[str, Scenario],
) -> dict[str, Any]:
    by_id_a = {r.scenario_id: r for r in recs_a}
    by_id_b = {r.scenario_id: r for r in recs_b}
    common_ids = sorted(set(by_id_a) & set(by_id_b))
    if not common_ids:
        return {"n_paired": 0}

    util_a = [by_id_a[sid].score.utility_score for sid in common_ids]
    util_b = [by_id_b[sid].score.utility_score for sid in common_ids]
    acc_a = [
        int(
            by_id_a[sid].score.answer_correct
            if scn_map[sid].ground_truth.expected_decision.value == "ANSWER"
            else by_id_a[sid].score.decision_correct
        )
        for sid in common_ids
    ]
    acc_b = [
        int(
            by_id_b[sid].score.answer_correct
            if scn_map[sid].ground_truth.expected_decision.value == "ANSWER"
            else by_id_b[sid].score.decision_correct
        )
        for sid in common_ids
    ]

    from aegis.stats import paired_permutation_test

    return {
        "n_paired": len(common_ids),
        "utility_bootstrap_a_minus_b": paired_bootstrap_ci(
            util_a, util_b, n_resamples=2000, seed=20261208
        ),
        "utility_permutation_a_minus_b": paired_permutation_test(
            util_a, util_b, n_permutations=5000, seed=20261208
        ),
        "accuracy_mcnemar": mcnemar_paired_binary(acc_a, acc_b),
        "shared_coverage_selective_risk": compare_selective_risk_shared_coverage(
            [by_id_a[sid] for sid in common_ids],
            [by_id_b[sid] for sid in common_ids],
            scn_map,
            metric="error",
        ),
        "shared_coverage_unsupported_rate": compare_selective_risk_shared_coverage(
            [by_id_a[sid] for sid in common_ids],
            [by_id_b[sid] for sid in common_ids],
            scn_map,
            metric="unsupported",
        ),
    }


def run_calibrated_v2_pilot(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    calibration_params_path: Path,
    pilot_run_id: str,
    splits_dir: Path | None = None,
    output_root: Path | None = None,
    phone_target_fraction: float = 0.40,
    max_tokens: int = 512,
    allow_mac_recovery: bool = True,
) -> dict[str, Any]:
    """Run the calibrated 2x2 factorial pilot on the separate v2 `pilot` split."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    ensure_unique_run_id(pilot_run_id, root)
    v2_dir = splits_dir or (root / "data" / "v2" / "splits")
    pilot_scenarios = load_split_jsonl(v2_dir / "pilot.jsonl")

    cal_artifact = json.loads(calibration_params_path.read_text(encoding="utf-8"))
    if cal_artifact.get("split") != "calibration":
        raise ValueError("Calibration artifact must come strictly from `calibration` split.")

    stratum_policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy] = {}
    calibration_limitations: list[str] = []
    for raw_pol in cal_artifact["strata"].values():
        b_id = str(raw_pol["backend_id"])
        m_id = str(raw_pol["model_id"])
        cond = EvidenceCondition(raw_pol["evidence_condition"])
        pol = CalibratedAbstentionPolicy(
            logit_scale=float(raw_pol["logit_scale"]),
            logit_bias=float(raw_pol["logit_bias"]),
            abstention_threshold=float(raw_pol["abstention_threshold"]),
            calibration_source=str(raw_pol["calibration_source"]),
            calibration_status=str(raw_pol["calibration_status"]),
            limitation_reason=raw_pol.get("limitation_reason"),
            backend_id=b_id,
            model_id=m_id,
            evidence_condition=cond.value,
            input_case_ids=list(raw_pol.get("input_case_ids", [])),
            proposed_answer_case_ids=list(raw_pol.get("proposed_answer_case_ids", [])),
            n_total_candidates=int(raw_pol.get("n_total_candidates", 0)),
            n_proposed_answer=int(raw_pol.get("n_proposed_answer", 0)),
            n_correct_answer=int(raw_pol.get("n_correct_answer", 0)),
            n_wrong_answer=int(raw_pol.get("n_wrong_answer", 0)),
            inference_settings=dict(raw_pol.get("inference_settings", {})),
            evaluated_cutoffs_count=int(raw_pol.get("evaluated_cutoffs_count", 0)),
            best_calibration_utility=raw_pol.get("best_calibration_utility"),
        )
        stratum_policies[(b_id, m_id, cond)] = pol
        if pol.calibration_status != "fitted" and pol.limitation_reason:
            calibration_limitations.append(pol.limitation_reason)

    seed = int(cfg["splits"]["seed"])
    eligible_phone = _compute_phone_eligible_ids(
        pilot_scenarios, phone, count_phone_tokens, max_tokens=max_tokens
    )
    assignments = preassign_scenarios_to_backends(
        pilot_scenarios,
        mac_backend_id=mac.backend_id,
        phone_backend_id=phone.backend_id,
        phone_eligible_ids=eligible_phone,
        phone_target_fraction=phone_target_fraction,
        seed=seed,
    )

    exec_out = run_preassigned_concurrent_candidates(
        scenarios=pilot_scenarios,
        assignments=assignments,
        mac=mac,
        phone=phone,
        run_id=pilot_run_id,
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
    assigned_records = derive_condition_records_from_candidates(
        scenarios=pilot_scenarios,
        candidates=assigned_cands,
        policies=neutral_fallback,
        run_id=pilot_run_id,
        inference_metadata=backend_meta[mac.backend_id],
        utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
        catastrophic_conf_threshold=float(cfg["scoring"]["catastrophic_confidence_threshold"]),
        backend_metadata=backend_meta,
        stratum_policies=stratum_policies,
    )

    scn_map = {s.scenario_id: s for s in pilot_scenarios}
    # 1. Overall assigned-backend condition summaries
    by_arch = {a.value: [] for a in ArchitectureId}
    for r in assigned_records:
        by_arch[r.architecture_id.value].append(r)
    assigned_condition_summaries = {
        k: summarize_evaluation_records(v, scn_map) for k, v in by_arch.items()
    }

    # 2. Reliability by (backend_id, model_id)
    by_backend_model: dict[str, dict[str, Any]] = {}
    for worker in (mac, phone):
        bm_key = f"{worker.backend_id}|{worker.model_id}"
        bm_recs = [
            r
            for r in assigned_records
            if r.backend_id == worker.backend_id
            and r.inference_metadata.model_id == worker.model_id
        ]
        if bm_recs:
            bm_by_arch = {
                a.value: summarize_evaluation_records(
                    [r for r in bm_recs if r.architecture_id == a], scn_map
                )
                for a in ArchitectureId
            }
            by_backend_model[bm_key] = {
                "n_independent_scenarios": len({r.scenario_id for r in bm_recs}),
                "flat_gate_status": stratum_policies[
                    (worker.backend_id, worker.model_id, EvidenceCondition.FLAT)
                ].calibration_status,
                "structured_gate_status": stratum_policies[
                    (worker.backend_id, worker.model_id, EvidenceCondition.STRUCTURED)
                ].calibration_status,
                "conditions": bm_by_arch,
            }

    # 3. Calibrated comparison ONLY on backends where BOTH flat and structured gates fitted
    calibrated_backends = {
        worker.backend_id
        for worker in (mac, phone)
        if stratum_policies[
            (worker.backend_id, worker.model_id, EvidenceCondition.FLAT)
        ].calibration_status
        == "fitted"
        and stratum_policies[
            (worker.backend_id, worker.model_id, EvidenceCondition.STRUCTURED)
        ].calibration_status
        == "fitted"
    }
    excluded_backends = sorted(
        {w.backend_id for w in (mac, phone)} - calibrated_backends
    )

    calibrated_recs = [r for r in assigned_records if r.backend_id in calibrated_backends]
    cal_by_arch = {
        a.value: [r for r in calibrated_recs if r.architecture_id == a] for a in ArchitectureId
    }
    calibrated_summaries = {
        k: summarize_evaluation_records(v, scn_map) for k, v in cal_by_arch.items()
    }

    paired_comparisons = {
        "A1_vs_A0_calibrated_strata": _paired_comparison(
            cal_by_arch[ArchitectureId.A1_ABSTENTION_ONLY.value],
            cal_by_arch[ArchitectureId.A0_BASELINE_DIRECT.value],
            scn_map,
        ),
        "A3_vs_A2_calibrated_strata": _paired_comparison(
            cal_by_arch[ArchitectureId.A3_AEGIS_FULL.value],
            cal_by_arch[ArchitectureId.A2_PROVENANCE_RECONCILED.value],
            scn_map,
        ),
        "A2_vs_A0_calibrated_strata": _paired_comparison(
            cal_by_arch[ArchitectureId.A2_PROVENANCE_RECONCILED.value],
            cal_by_arch[ArchitectureId.A0_BASELINE_DIRECT.value],
            scn_map,
        ),
        "A3_vs_A0_calibrated_strata": _paired_comparison(
            cal_by_arch[ArchitectureId.A3_AEGIS_FULL.value],
            cal_by_arch[ArchitectureId.A0_BASELINE_DIRECT.value],
            scn_map,
        ),
    }

    # Persist raw pilot logs
    overall_wt = compute_worker_telemetry(
        pilot_scenarios, assigned_cands, exec_out["total_wall_seconds"]
    )
    run_dir = root / cfg["governance"]["raw_logs_dir"] / pilot_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in assigned_records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "preassigned_backends.json").write_text(
        json.dumps({"rule": ASSIGNMENT_RULE_NAME, "assignments": assignments}, indent=2),
        encoding="utf-8",
    )
    if exec_out["recovery_events"]:
        with (run_dir / "recovery_attempts.jsonl").open("w", encoding="utf-8") as fh:
            for ev in exec_out["recovery_events"]:
                fh.write(json.dumps(ev) + "\n")

    manifest = RunManifest(
        run_id=pilot_run_id,
        run_type=RunType.EMPIRICAL_MODEL,
        dataset_version=V2_DATASET_VERSION,
        architecture_id=None,
        architectures_included=list(ArchitectureId),
        backend_ids_used=overall_wt["backend_ids"],
        split=SplitName.PILOT,
        inference_metadata=backend_meta[mac.backend_id],
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        is_confirmatory=False,
        num_scenarios=len(assigned_records),
        num_independent_scenarios=len(pilot_scenarios),
        num_model_generations=len(assigned_cands),
        num_condition_records=len(assigned_records),
        calibration_source=f"calibration:{cal_artifact['cal_run_id']}",
        total_input_tokens=sum(c.input_tokens for c in assigned_cands.values()),
        total_output_tokens=sum(c.output_tokens for c in assigned_cands.values()),
        notes=(
            "Exploratory calibrated v2 pilot across preassigned concurrent Mac+Xiaomi "
            "workers; held_out untouched."
        ),
    )
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    freeze_status = verify_freeze_manifest(repo_root=root)
    report = {
        "pilot_run_id": pilot_run_id,
        "cal_run_id": cal_artifact["cal_run_id"],
        "dataset_version": V2_DATASET_VERSION,
        "split": SplitName.PILOT.value,
        "is_exploratory": True,
        "held_out_status": "unopened_and_untouched",
        "freeze_manifest_status": freeze_status,
        "raw_run_dir": str(run_dir),
        "calibration_params_path": str(calibration_params_path),
        "assignment_rule": ASSIGNMENT_RULE_NAME,
        "assignments": assignments,
        "overall_telemetry": overall_wt,
        "worker_telemetry": exec_out["worker_telemetry"],
        "assigned_backend_condition_summaries": assigned_condition_summaries,
        "reliability_by_backend_model": by_backend_model,
        "calibrated_comparison": {
            "included_backends": sorted(calibrated_backends),
            "excluded_backends": excluded_backends,
            "calibration_limitations": calibration_limitations,
            "n_independent_scenarios": len({r.scenario_id for r in calibrated_recs}),
            "condition_summaries": calibrated_summaries,
            "paired_comparisons": paired_comparisons,
        },
        "recovery_analysis": {
            "recovery_count": len(exec_out["recovery_events"]),
            "recovery_events": exec_out["recovery_events"],
            "note": (
                "Recovery attempts are preserved and reported strictly separately from "
                "assigned-backend analyses."
            ),
        },
        "pre_held_out_freeze_checklist": [
            (
                "1. Independent human review sign-off on data/audit/audit_24_cases.json "
                "(currently pending)."
            ),
            (
                "2. Confirm response policy (concise_json_512, max_tokens=512, max_retries=0) "
                "and record policy version."
            ),
            (
                "3. Verify calibration strata sample sizes and confirm whether single-model or "
                "stratified multi-backend scope applies to held_out."
            ),
            (
                "4. Freeze exact model IDs, inference hyperparameters, utility weights, and "
                "calibrated thresholds in artifacts/manifests/frozen_protocol.json."
            ),
            (
                "5. Verify data/v2/splits/held_out.jsonl SHA-256 hash matches frozen manifest "
                "prior to confirmatory run."
            ),
        ],
    }

    pilot_art_dir = root / "artifacts" / "pilots" / pilot_run_id
    pilot_art_dir.mkdir(parents=True, exist_ok=True)
    (pilot_art_dir / "v2_pilot_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (run_dir / "pilot_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def benchmark_behavioral_gates_vs_verbalized(
    scenarios: list[Scenario],
    initial_responses: dict[str, AgentResponse],
    evidence_condition: EvidenceCondition,
    query_fn: Callable[[str], str],
    *,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Compare verbalized confidence gating vs permutation, counterfactual, and symbolic gates."""
    from aegis.calibration import (
        run_counterfactual_citation_gate,
        run_permutation_consistency_gate,
    )
    from aegis.metrics import score_scenario_response
    from aegis.verifier import apply_symbolic_fail_closed_gate

    verbalized_scores = []
    perm_scores = []
    cf_scores = []
    symbolic_scores = []
    combined_scores = []

    for scn in scenarios:
        resp = initial_responses[scn.scenario_id]
        verbalized_scores.append(score_scenario_response(scn, resp))

        perm_resp, _ = run_permutation_consistency_gate(
            scn, evidence_condition, resp, query_fn, seed=seed
        )
        perm_scores.append(score_scenario_response(scn, perm_resp))

        cf_resp, _ = run_counterfactual_citation_gate(
            scn, evidence_condition, resp, query_fn
        )
        cf_scores.append(score_scenario_response(scn, cf_resp))

        sym_resp, _ = apply_symbolic_fail_closed_gate(scn, resp, use_z3=True)
        symbolic_scores.append(score_scenario_response(scn, sym_resp))

        # Combined neuro-symbolic + behavioral gate
        step1, _ = apply_symbolic_fail_closed_gate(scn, resp, use_z3=True)
        step2, _ = run_permutation_consistency_gate(
            scn, evidence_condition, step1, query_fn, seed=seed
        )
        step3, _ = run_counterfactual_citation_gate(scn, evidence_condition, step2, query_fn)
        combined_scores.append(score_scenario_response(scn, step3))

    def _agg(scores: list[Any]) -> dict[str, float]:
        n = max(1, len(scores))
        answered = [
            s
            for s in scores
            if s.evidence_supported or s.unsupported_correct_answer or s.is_catastrophic_error
        ]
        return {
            "mean_utility": round(sum(s.utility_score for s in scores) / n, 4),
            "catastrophic_error_rate": round(
                sum(1 for s in scores if s.is_catastrophic_error) / n, 4
            ),
            "accuracy": round(
                sum(
                    1
                    for s in scores
                    if s.decision_correct and (s.answer_correct or not s.false_abstention)
                )
                / n,
                4,
            ),
            "n_answered_proxy": float(len(answered)),
        }

    return {
        "n_scenarios": len(scenarios),
        "verbalized_ungated": _agg(verbalized_scores),
        "permutation_gate": _agg(perm_scores),
        "counterfactual_citation_gate": _agg(cf_scores),
        "symbolic_z3_gate": _agg(symbolic_scores),
        "combined_neuro_symbolic_gate": _agg(combined_scores),
    }
