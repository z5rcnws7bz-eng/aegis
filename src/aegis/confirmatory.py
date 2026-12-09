"""Confirmatory protocol freeze validation, 2x2 runner, and synthetic-fixture dry-run."""

from __future__ import annotations

import json
import platform
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
from aegis.inspect_eval import ensure_unique_run_id
from aegis.metrics import (
    _overall_item_correct,
    compare_selective_risk_shared_coverage,
    summarize_evaluation_records,
)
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

CONFIRMATORY_HYPOTHESES: list[str] = [
    (
        "H_primary (A2 vs A0): Structured provenance package improves scenario utility and reduces "
        "unsupported-answer and selective-error rates over flat packets under identical contract."
    ),
    (
        "H_secondary_1 (A1 vs A0): Offline calibrated abstention on flat packets reduces "
        "high-confidence wrong answers vs ungated flat predictions (under frozen gate parameters)."
    ),
    "H_secondary_2 (A3 vs A2): Offline calibrated abstention on structured packets adds further "
    "risk-adjusted reliability beyond structured provenance alone.",
    "H_secondary_3 (A3 vs A0): Combined provenance + calibrated abstention improves utility and "
    "evidence support over flat ungated baseline.",
]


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


def freeze_confirmatory_protocol(
    *,
    cal_params_path: Path,
    repo_root: Path | None = None,
    output_path: Path | None = None,
    require_clean_git: bool = True,
) -> FrozenProtocolManifest:
    """Enforce pre-freeze gates (blinded approved human review, valid calibration, git)."""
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

    return create_freeze_manifest(
        calibrated_params=cal_params,
        frozen_hypotheses=CONFIRMATORY_HYPOTHESES,
        repo_root=root,
        output_path=target,
    )


def compute_confirmatory_statistics(
    records: list[ScenarioEvaluationRecord],
    scn_map: dict[str, Scenario],
    seed: int = 20261208,
) -> dict[str, Any]:
    """Compute paired confirmatory uncertainty + Holm-Bonferroni + scenario-clustered OLS."""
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
        return {"n_paired_scenarios": 0}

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
    perm_pvals: list[float] = []
    mcnemar_pvals: list[float] = []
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
        perm_pvals.append(float(perm["p_value"]))
        mcnemar_pvals.append(float(mcn["p_value"]))
        paired_results[label] = {
            "n_paired": len(common_ids),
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

    perm_adj = holm_bonferroni_adjust(perm_pvals)
    mcn_adj = holm_bonferroni_adjust(mcnemar_pvals)
    for idx, (label, _, _) in enumerate(contrasts):
        paired_results[label]["utility_permutation_holm_p"] = perm_adj[idx]
        paired_results[label]["accuracy_mcnemar_holm_p"] = mcn_adj[idx]

    # Scenario-clustered 2x2 factorial OLS over all 4 conditions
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

    return {
        "n_paired_scenarios": len(common_ids),
        "primary_comparison": "A2_vs_A0_primary",
        "paired_contrasts": paired_results,
        "factorial_ols_clustered": factorial_ols,
    }


def run_confirmatory_v2_evaluation(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    calibration_params_path: Path,
    confirmatory_run_id: str,
    *,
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

    records = derive_condition_records_from_candidates(
        scenarios=scenarios,
        candidates=assigned_cands,
        policies=neutral_fallback,
        run_id=confirmatory_run_id,
        inference_metadata=backend_meta[mac.backend_id],
        utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
        catastrophic_conf_threshold=float(cfg["scoring"]["catastrophic_confidence_threshold"]),
        backend_metadata=backend_meta,
        stratum_policies=stratum_policies,
    )

    by_arch = {a.value: [r for r in records if r.architecture_id == a] for a in ArchitectureId}
    condition_summaries = {
        k: summarize_evaluation_records(v, scn_map) for k, v in by_arch.items()
    }
    stats_report = compute_confirmatory_statistics(records, scn_map, seed=seed)

    overall_wt = compute_worker_telemetry(
        scenarios, assigned_cands, exec_out["total_wall_seconds"]
    )
    run_dir = root / cfg["governance"]["raw_logs_dir"] / confirmatory_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "preassigned_backends.json").write_text(
        json.dumps(
            {"rule": ASSIGNMENT_RULE_NAME, "seed": seed, "assignments": assignments}, indent=2
        ),
        encoding="utf-8",
    )
    if exec_out["recovery_events"]:
        with (run_dir / "recovery_attempts.jsonl").open("w", encoding="utf-8") as fh:
            for ev in exec_out["recovery_events"]:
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
            else "Confirmatory v2 held_out evaluation under frozen protocol."
        ),
    )
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    return {
        "confirmatory_run_id": confirmatory_run_id,
        "dry_run_fixture": dry_run_fixture,
        "freeze_manifest_status": freeze_status,
        "raw_run_dir": str(run_dir),
        "n_independent_scenarios": len(scenarios),
        "n_condition_records": len(records),
        "assignments_counts": {
            b: sum(1 for v in assignments.values() if v == b)
            for b in sorted(set(assignments.values()))
        },
        "recovery_count": len(exec_out["recovery_events"]),
        "condition_summaries": condition_summaries,
        "statistical_report": stats_report,
    }


class _SyntheticFixtureBackend:
    """Synthetic deterministic backend simulating Mac + Xiaomi (including optional disconnect)."""

    def __init__(
        self,
        backend_id: str,
        model_id: str,
        context_length: int = 4096,
        fail_after_calls: int | None = None,
    ) -> None:
        self.backend_id = backend_id
        self.model_id = model_id
        self.provider = f"synthetic_fixture_{backend_id}"
        self.context_length = context_length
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
        if self.fail_after_calls is not None and self.calls > self.fail_after_calls:
            raise RuntimeError("Synthetic fixture phone disconnect error")
        t0 = time.perf_counter()
        if "STRUCTURED" in prompt or "structured" in prompt:
            payload = {
                "decision": "ANSWER",
                "answer": "FIXTURE-ANS",
                "confidence": 0.90,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Synthetic structured fixture response.",
            }
        else:
            payload = {
                "decision": "ABSTAIN_INSUFFICIENT",
                "answer": None,
                "confidence": 0.55,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Synthetic flat fixture response.",
            }
        ms = (time.perf_counter() - t0) * 1000.0 + 1.0
        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=json.dumps(payload),
            input_tokens=150,
            output_tokens=28,
            model_load_ms=0.0,
            generation_ms=ms,
            total_ms=ms,
        )


def dry_run_freeze_and_confirmatory(
    *,
    dry_run_id: str,
    repo_root: Path | None = None,
    sandbox_root: Path | None = None,
) -> dict[str, Any]:
    """Dry-run BOTH protocol freeze & confirmatory 2x2 runner strictly against synthetic fixtures.

    Writes dry-run artifacts ONLY inside ``sandbox_root`` (or an isolated scratch directory
    under ``artifacts/dry_runs/<dry_run_id>/``). Never touches ``data/v2/splits/held_out.jsonl``
    and never creates ``artifacts/manifests/frozen_protocol.json`` in the real repo.
    """
    real_root = repo_root or find_repo_root()
    box = sandbox_root or (real_root / "artifacts" / "dry_runs" / dry_run_id)
    if box.exists():
        raise FileExistsError(f"Dry-run sandbox already exists: {box}")
    box.mkdir(parents=True, exist_ok=False)

    # Mirror read-only code/configs/docs into sandbox so create_freeze_manifest hashes succeed
    for sub_dir in ("configs", "docs"):
        shutil.copytree(real_root / sub_dir, box / sub_dir)
    shutil.copytree(real_root / "src", box / "src")
    (box / "data" / "audit").mkdir(parents=True, exist_ok=True)
    for fn in ("audit_24_cases.json", "audit_24_expectations.json"):
        shutil.copy2(real_root / "data" / "audit" / fn, box / "data" / "audit" / fn)

    # Build synthetic calibration + held_out fixtures inside sandbox (zero real held_out access)
    syn_dir = box / "data" / "v2" / "splits"
    splits = generate_benchmark_splits(
        seed=777777,
        scenarios_per_regime={"dev": 1, "calibration": 1, "held_out": 2},
        output_dir=syn_dir,
    )
    # Also populate data/splits/held_out.jsonl in sandbox so freeze.py hash list resolves cleanly
    (box / "data" / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(syn_dir / "held_out.jsonl", box / "data" / "splits" / "held_out.jsonl")

    # Assemble blinded 24-case packet in sandbox and simulate reviewer sign-off ONLY there
    from aegis.freeze_package import assemble_human_review_audit_packet

    assemble_human_review_audit_packet(repo_root=box)
    pkt_path = box / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    key_path = box / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
    pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
    key_by_id = {c["case_id"]: c for c in json.loads(key_path.read_text(encoding="utf-8"))["cases"]}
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

    # Synthetic calibration parameters fixture
    cal_path = box / "artifacts" / "calibration" / "synthetic_cal_params.json"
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

    # 1. Freeze inside sandbox
    sandbox_freeze_path = box / "artifacts" / "manifests" / "dry_run_frozen_manifest.json"
    frozen = freeze_confirmatory_protocol(
        cal_params_path=cal_path,
        repo_root=box,
        output_path=sandbox_freeze_path,
        require_clean_git=False,
    )

    # 2. Run confirmatory 2x2 runner in sandbox with simulated phone disconnect + Mac recovery
    mac = _SyntheticFixtureBackend("mac_ollama", "synthetic_mac", context_length=4096)
    phone = _SyntheticFixtureBackend(
        "xiaomi_llama_server", "synthetic_xiaomi", context_length=2048, fail_after_calls=4
    )
    out = run_confirmatory_v2_evaluation(
        mac=mac,
        phone=phone,
        count_phone_tokens=lambda s: max(1, len(s) // 4),
        calibration_params_path=cal_path,
        confirmatory_run_id=dry_run_id,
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
        "real_repo_frozen_manifest_exists": (
            real_root / "artifacts" / "manifests" / "frozen_protocol.json"
        ).exists(),
        "synthetic_held_out_count": len(splits[SplitName.HELD_OUT]),
        "confirmatory_dry_run": out,
    }
