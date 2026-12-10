"""Tests for undefined 0/0 metrics, leak-free verifier gating, disjointness, and freeze package."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from aegis.audit import verify_24_case_audit
from aegis.backends import BackendGenerationResult
from aegis.config import find_repo_root
from aegis.confirmatory import (
    compute_confirmatory_statistics,
    dry_run_freeze_and_confirmatory,
    evaluate_r1_holm_family,
    freeze_confirmatory_protocol,
    rehearse_confirmatory_handoff,
    verify_same_backend_pairing,
)
from aegis.dataset_gen import load_split_jsonl
from aegis.freeze_package import (
    assemble_human_review_audit_packet,
    build_draft_freeze_manifest,
    reconcile_human_review_packet,
    verify_reviewer_packet_is_blinded,
)
from aegis.metrics import score_scenario_response, summarize_evaluation_records
from aegis.plotting import plot_exploratory_v2_pilot_summary
from aegis.schemas import (
    AgentResponse,
    ArchitectureId,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    InferenceMetadata,
    ParseStatus,
    RunType,
    ScenarioEvaluationRecord,
)
from aegis.stats import paired_permutation_test, two_way_factorial_effects
from aegis.verifier import (
    apply_gate_with_signal,
    evaluate_verifier_on_candidate,
    format_verifier_prompt,
    parse_verifier_response,
    verify_verifier_prompt_excludes_hidden_data,
)
from aegis.verifier_study import (
    VERIFIER_PRE_REGISTRATION,
    run_verifier_fit_and_validation,
    verify_all_v2_disjointness,
)


class _StubLocalBackend:
    """Deterministic local backend stub supporting generator + verifier prompts."""

    def __init__(self, backend_id: str, model_id: str, context_length: int = 4096) -> None:
        self.backend_id = backend_id
        self.model_id = model_id
        self.provider = f"stub_{backend_id}"
        self.context_length = context_length
        self.calls: int = 0

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult:
        self.calls += 1
        if "AEGIS Evidence Support Verifier" in prompt:
            # Give varying verifier scores so cutoffs and AURC exercise real code paths
            score = 0.85 if self.calls % 2 == 0 else 0.15
            raw = json.dumps(
                {
                    "cited_records_support_answer": score > 0.5,
                    "apply_to_entity_and_time": True,
                    "material_conflict_resolved": score > 0.5,
                    "verifier_score": score,
                    "reasoning_summary": "Checked evidence records.",
                }
            )
        else:
            # Generator response: propose ANSWER with varying self-confidence
            conf = 0.9 if self.calls % 3 == 0 else 0.6
            raw = json.dumps(
                {
                    "decision": "ANSWER",
                    "answer": "STUB-VALUE",
                    "confidence": conf,
                    "cited_record_ids": [],
                    "conflict_detected": False,
                    "reasoning_summary": "Stub answer.",
                }
            )
        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=raw,
            input_tokens=120,
            output_tokens=25,
            model_load_ms=0.0,
            generation_ms=12.0,
            total_ms=12.0,
        )


def test_metrics_undefined_rates_when_zero_answered() -> None:
    """When n_valid_answered == 0 (e.g. A1 collapsed gate), 0/0 rates must be None."""
    root = find_repo_root()
    dev_scns = load_split_jsonl(root / "data" / "v2" / "splits" / "dev.jsonl")[:3]
    scn_map = {s.scenario_id: s for s in dev_scns}

    records: list[ScenarioEvaluationRecord] = []
    for scn in dev_scns:
        abstain = AgentResponse(
            decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            answer=None,
            confidence=0.9,
            cited_record_ids=[],
            reasoning_summary="Gated abstention.",
        )
        records.append(
            ScenarioEvaluationRecord(
                run_id="test_zero_cov",
                run_type=RunType.EMPIRICAL_MODEL,
                architecture_id=ArchitectureId.A1_ABSTENTION_ONLY,
                evidence_condition=EvidenceCondition.FLAT,
                backend_id="mac_ollama",
                scenario_id=scn.scenario_id,
                scenario_family_id=scn.scenario_family_id,
                split=scn.split,
                degradation_regime=scn.degradation_regime,
                task_category=scn.task_category,
                inference_metadata=InferenceMetadata(
                    model_id="stub",
                    provider="stub",
                    backend_id="mac_ollama",
                    context_length=4096,
                    temperature=0.0,
                    max_tokens=512,
                ),
                candidate_response=abstain,
                agent_response=abstain,
                final_response=abstain,
                score=score_scenario_response(
                    scn,
                    abstain,
                    parse_status=ParseStatus.OK,
                    execution_status=ExecutionStatus.OK,
                ),
                parse_status=ParseStatus.OK,
                execution_status=ExecutionStatus.OK,
            )
        )

    summary = summarize_evaluation_records(records, scn_map)
    assert summary["n_valid_answered"] == 0
    assert summary["coverage"] == 0.0
    assert summary["selective_risk_on_answered"] is None
    assert summary["unsupported_among_answered_rate"] is None
    assert summary["unsupported_correct_among_answered_rate"] is None


def test_verifier_prompt_exclusion_parse_and_gate() -> None:
    """Verifier excludes hidden fields, fails closed on parse error, and gates cleanly."""
    root = find_repo_root()
    scn = load_split_jsonl(root / "data" / "v2" / "splits" / "dev.jsonl")[0]
    cand = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="TEST-ANS",
        confidence=0.95,
        cited_record_ids=[scn.records[0].record_id],
        reasoning_summary="Test proposal.",
    )
    prompt = format_verifier_prompt(scn, cand, EvidenceCondition.STRUCTURED)
    verify_verifier_prompt_excludes_hidden_data(prompt, scn)

    with pytest.raises(AssertionError):
        verify_verifier_prompt_excludes_hidden_data(prompt + " is_corrupted_distractor", scn)

    parsed_bad, status_bad, err_bad = parse_verifier_response("not valid json {")
    assert parsed_bad is None
    assert status_bad == "parse_failure"
    assert err_bad is not None

    # Non-answer candidate skips verifier call without touching backend
    abstain = AgentResponse(
        decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
        answer=None,
        confidence=0.5,
        cited_record_ids=[],
        reasoning_summary="Insufficient.",
    )
    stub = _StubLocalBackend("mac_ollama", "stub-model")
    skipped = evaluate_verifier_on_candidate(
        scn, abstain, EvidenceCondition.FLAT, ParseStatus.OK, ExecutionStatus.OK, stub
    )
    assert skipped.verifier_status == "skipped_non_answer"
    assert stub.calls == 0

    # Valid ANSWER invokes verifier and fails closed if signal < threshold
    gated_abstain = apply_gate_with_signal(
        cand, ParseStatus.OK, signal_score=0.15, threshold=0.5, signal_name="verifier_score"
    )
    assert gated_abstain.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT
    assert gated_abstain.answer is None

    # Malformed candidate parse_status stays malformed with confidence=0.0
    gated_bad = apply_gate_with_signal(
        cand, ParseStatus.PARSE_FAILURE, signal_score=0.99, threshold=0.1
    )
    assert gated_bad.answer is None
    assert gated_bad.confidence == 0.0


def test_verify_all_v2_disjointness_clean() -> None:
    """Verify v2, v1, and verifier fit/val splits remain strictly disjoint."""
    report = verify_all_v2_disjointness()
    assert report["all_disjoint"] is True
    assert report["cross_overlaps"] == []
    assert report["all_groups_counts"]["v2_held_out"] == 200
    assert report["all_groups_counts"]["verifier_fit"] == 35
    assert report["all_groups_counts"]["verifier_val"] == 35


def test_run_verifier_fit_and_validation_stub_end_to_end(tmp_path: Path) -> None:
    """Exercise fit->val verifier workflow in tmp_path using non-held-out slices & stubs."""
    root = find_repo_root()
    study_src = root / "data" / "v2" / "verifier_study"
    study_dst = tmp_path / "data" / "v2" / "verifier_study"
    study_dst.mkdir(parents=True, exist_ok=True)
    # Copy non-held-out fit (12) and val (8) scenarios into tmp_path
    fit_lines = (study_src / "fit.jsonl").read_text(encoding="utf-8").splitlines()[:12]
    val_lines = (study_src / "val.jsonl").read_text(encoding="utf-8").splitlines()[:8]
    (study_dst / "fit.jsonl").write_text("\n".join(fit_lines) + "\n", encoding="utf-8")
    (study_dst / "val.jsonl").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    mac = _StubLocalBackend("mac_ollama", "stub-mac", context_length=4096)
    phone = _StubLocalBackend("xiaomi_llama_server", "stub-phone", context_length=2048)

    report = run_verifier_fit_and_validation(
        mac=mac,
        phone=phone,
        count_phone_tokens=lambda txt: max(1, len(txt) // 4),
        fit_run_id="stub_verifier_fit",
        val_run_id="stub_verifier_val",
        output_root=tmp_path,
        phone_target_fraction=0.5,
        max_tokens=256,
    )
    assert report["pre_registration"] == VERIFIER_PRE_REGISTRATION
    assert (tmp_path / "artifacts" / "verifier" / "verifier_pre_registration.json").exists()
    assert (tmp_path / "artifacts" / "verifier" / "verifier_validation_report.json").exists()
    val_ver_rec = (
        tmp_path / "logs" / "raw_runs" / "stub_verifier_val" / "verifier_records.jsonl"
    )
    assert val_ver_rec.exists()
    assert len(report["stratum_comparisons"]) == 4
    for comp in report["stratum_comparisons"].values():
        assert "coverage" in comp["verifier_val"]
        assert "coverage_among_proposed" in comp["verifier_val"]
        assert "total_added_runtime_ms" in comp["verifier_telemetry"]


def test_freeze_package_draft_and_pending_review(tmp_path: Path) -> None:
    """Audit packet must stay pending and draft freeze must NOT create frozen_protocol.json."""
    root = find_repo_root()
    # Mirror required minimal files into tmp_path to avoid mutating repo artifacts
    (tmp_path / "data" / "audit").mkdir(parents=True, exist_ok=True)
    for fn in ("audit_24_cases.json", "audit_24_expectations.json"):
        shutil.copy2(root / "data" / "audit" / fn, tmp_path / "data" / "audit" / fn)
    (tmp_path / "configs").mkdir(parents=True, exist_ok=True)
    for fn in ("study_config.yaml", "cost_model.yaml"):
        shutil.copy2(root / "configs" / fn, tmp_path / "configs" / fn)
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)

    audit_summary = verify_24_case_audit(root / "data" / "audit")
    assert audit_summary["disagreements"] == []

    packet = assemble_human_review_audit_packet(repo_root=tmp_path)
    assert packet["human_review_status"] == "pending"
    assert packet["blinded_to_oracle"] is True
    assert packet["total_cases"] == 24
    md_path = tmp_path / "docs" / "human_review_packet_24_cases.md"
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")

    # Verify zero oracle/expectation leakage in reviewer packet JSON + MD
    blind_res = verify_reviewer_packet_is_blinded(packet, md_text)
    assert blind_res["blinded"] is True
    assert blind_res["leaked_keys"] == []
    assert blind_res["leaked_md_tokens"] == []

    # Internal answer key stays separate and preserves 0 oracle disagreements
    key_path = tmp_path / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
    assert key_path.exists()
    internal_key = json.loads(key_path.read_text(encoding="utf-8"))
    assert internal_key["oracle_disagreements"] == []

    pkt_path = tmp_path / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    # Pending packet must fail reconciliation and freeze gating
    rec_pending = reconcile_human_review_packet(pkt_path, key_path)
    assert rec_pending["approved"] is False
    assert len(rec_pending["incomplete_cases"]) == 24

    cal_dummy = tmp_path / "cal.json"
    cal_dummy.write_text('{"strata": {}}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Refusing protocol freeze"):
        freeze_confirmatory_protocol(
            cal_params_path=cal_dummy,
            repo_root=tmp_path,
            require_clean_git=False,
        )

    draft = build_draft_freeze_manifest(repo_root=tmp_path)
    assert draft["manifest_status"] == "DRAFT_PENDING_HUMAN_SIGNOFF"
    assert draft["confirmatory_frozen_manifest_exists"] is False
    assert draft["human_review_gate"]["packet_blinded_to_oracle"] is True
    assert (
        draft["calibration_and_exploratory_thresholds"]["verifier_study"]["study_status"]
        == "EXPLORATORY_ONLY"
    )
    assert len(draft["unresolved_items_preventing_freeze"]) >= 4
    assert not (tmp_path / "artifacts" / "manifests" / "frozen_protocol.json").exists()


def test_stats_clustered_ols_and_confirmatory_dry_run_sandbox(tmp_path: Path) -> None:
    """Verify scenario-clustered OLS, permutation tie precision, and sandbox dry-run."""
    # Clustered OLS over repeated-measures scenarios
    outcomes = [0.1, 0.2, 0.8, 0.9, 0.0, 0.1, 0.7, 0.8, -0.2, 0.0, 0.6, 0.7]
    g = [0, 0, 1, 1] * 3
    ab = [0, 1, 0, 1] * 3
    cids = ["S1"] * 4 + ["S2"] * 4 + ["S3"] * 4
    ols = two_way_factorial_effects(outcomes, g, ab, cluster_ids=cids)
    assert ols["cov_type"] == "cluster_scenario"
    assert ols["grounding_main_effect"] > 0.5

    perm = paired_permutation_test([0.1, 0.2, -0.1], [0.1, 0.2, -0.1], n_permutations=200)
    assert perm["abs_mean_diff"] == 0.0
    assert perm["p_value"] == 1.0

    # Dry-run freeze + confirmatory 2x2 runner inside sandbox without touching real held_out
    dry = dry_run_freeze_and_confirmatory(
        dry_run_id="pytest_conf_dry",
        sandbox_root=tmp_path / "sandbox",
    )
    assert dry["real_repo_frozen_manifest_exists"] is False
    cd = dry["confirmatory_dry_run"]
    assert cd["dry_run_fixture"] is True
    assert cd["freeze_manifest_status"]["valid"] is True
    assert cd["n_independent_scenarios"] == 10
    assert cd["n_condition_records"] == 40
    assert cd["recovery_count"] > 0
    assert cd["statistical_report"]["primary_comparison"] == "A2_vs_A0_primary"
    assert cd["statistical_report"]["n_paired_scenarios"] == 10

    # Verify exploratory pilot plot refuses confirmatory manifest and renders exploratory dry-run
    dry_run_dir = Path(cd["raw_run_dir"])
    manifest_p = dry_run_dir / "run_manifest.json"
    m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    assert m_data["is_confirmatory"] is False
    fig_out = plot_exploratory_v2_pilot_summary(
        run_dir=dry_run_dir,
        pilot_scenarios_path=(
            tmp_path / "sandbox" / "data" / "v2" / "splits" / "held_out.jsonl"
        ),
        output_path=tmp_path / "exploratory_test.png",
    )
    assert fig_out.exists() and fig_out.stat().st_size > 5000

    # Verify reconcile_human_review_packet succeeds once blinded packet is approved
    sbx_pkt = tmp_path / "sandbox" / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    sbx_key = tmp_path / "sandbox" / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
    rec_ok = reconcile_human_review_packet(sbx_pkt, sbx_key)
    assert rec_ok["approved"] is True
    assert rec_ok["disagreements"] == []


def test_r1_holm_family_known_pvalues_and_exclusion(tmp_path: Path) -> None:
    """R1 Holm family has m=2 strictly on A2 vs A0; exploratory arms never enter."""
    # Case 1: both favorable and pass after Holm (0.01 * 2 = 0.02, 0.04 * 1 = 0.04)
    res_both = evaluate_r1_holm_family(
        mean_utility_diff=0.25,
        raw_p_utility=0.01,
        rate_a_correct=0.70,
        rate_b_correct=0.50,
        mcnemar_res={"n_a_only": 10, "n_b_only": 2, "p_value": 0.04},
        bootstrap_ci={"mean_diff": 0.25, "ci_low": 0.05, "ci_high": 0.45, "std_err": 0.1},
        alpha=0.05,
    )
    assert res_both["holm_family_size"] == 2
    ep_util = res_both["endpoints"]["paired_scenario_utility"]
    ep_corr = res_both["endpoints"]["overall_item_correctness"]
    assert ep_util["holm_adjusted_p_value"] == pytest.approx(0.02)
    assert ep_corr["holm_adjusted_p_value"] == pytest.approx(0.04)
    assert res_both["improvement_on_both_endpoints"] is True

    # Case 2: raw p=(0.02, 0.03) -> Holm (0.04, 0.04); adverse direction blocks joint claim
    res_one = evaluate_r1_holm_family(
        mean_utility_diff=0.25,
        raw_p_utility=0.02,
        rate_a_correct=0.40,
        rate_b_correct=0.60,
        mcnemar_res={"n_a_only": 2, "n_b_only": 10, "p_value": 0.03},
        bootstrap_ci={"mean_diff": 0.25, "ci_low": 0.05, "ci_high": 0.45, "std_err": 0.1},
        alpha=0.05,
    )
    assert res_one["endpoints"]["paired_scenario_utility"]["significant_after_holm"] is True
    assert res_one["endpoints"]["overall_item_correctness"]["significant_after_holm"] is False
    assert res_one["improvement_on_both_endpoints"] is False

    # Case 3: verify compute_confirmatory_statistics excludes A1/A3 from R1 Holm adjustment
    root = find_repo_root()
    scns = load_split_jsonl(root / "data" / "v2" / "splits" / "dev.jsonl")[:6]
    scn_map = {s.scenario_id: s for s in scns}
    records: list[ScenarioEvaluationRecord] = []
    for scn in scns:
        ans_ok = AgentResponse(
            decision=scn.ground_truth.expected_decision,
            answer=scn.ground_truth.expected_answer,
            confidence=0.9,
            cited_record_ids=list(scn.ground_truth.minimal_provenance_ids),
            reasoning_summary="Ok.",
        )
        is_ans_gt = scn.ground_truth.expected_decision == ExpectedDecision.ANSWER
        abstain_wrong = AgentResponse(
            decision=(
                ExpectedDecision.ABSTAIN_INSUFFICIENT
                if is_ans_gt
                else ExpectedDecision.ANSWER
            ),
            answer=None if is_ans_gt else "WRONG",
            confidence=0.9,
            cited_record_ids=[],
            reasoning_summary="Wrong.",
        )
        for arch, resp in [
            (ArchitectureId.A0_BASELINE_DIRECT, abstain_wrong),
            (ArchitectureId.A1_ABSTENTION_ONLY, abstain_wrong),
            (ArchitectureId.A2_PROVENANCE_RECONCILED, ans_ok),
            (ArchitectureId.A3_AEGIS_FULL, ans_ok),
        ]:
            records.append(
                ScenarioEvaluationRecord(
                    run_id="test_r1",
                    run_type=RunType.DRY_RUN_FIXTURE,
                    architecture_id=arch,
                    evidence_condition=(
                        EvidenceCondition.STRUCTURED
                        if arch
                        in {
                            ArchitectureId.A2_PROVENANCE_RECONCILED,
                            ArchitectureId.A3_AEGIS_FULL,
                        }
                        else EvidenceCondition.FLAT
                    ),
                    backend_id="mac_ollama",
                    scenario_id=scn.scenario_id,
                    scenario_family_id=scn.scenario_family_id,
                    split=scn.split,
                    degradation_regime=scn.degradation_regime,
                    task_category=scn.task_category,
                    inference_metadata=InferenceMetadata(
                        model_id="stub",
                        provider="stub",
                        backend_id="mac_ollama",
                        context_length=4096,
                        temperature=0.0,
                        max_tokens=512,
                    ),
                    candidate_response=resp,
                    agent_response=resp,
                    final_response=resp,
                    score=score_scenario_response(scn, resp),
                    parse_status=ParseStatus.OK,
                    execution_status=ExecutionStatus.OK,
                )
            )
    stats_out = compute_confirmatory_statistics(records, scn_map, protocol_mode="R1")
    r1 = stats_out["primary_confirmatory_result"]
    assert r1["holm_family_size"] == 2
    assert set(r1["excluded_exploratory_comparisons"]) >= {
        "A1_vs_A0",
        "A3_vs_A2",
        "A3_vs_A0",
        "verifier_gate",
    }
    for exp_key in ("A1_vs_A0", "A3_vs_A2", "A3_vs_A0"):
        exp = stats_out["exploratory_secondary_comparisons"][exp_key]
        assert exp["exploratory_only"] is True
        assert exp["included_in_confirmatory_holm_family"] is False
        assert exp["utility_permutation_holm_p"] is None
        assert exp["accuracy_mcnemar_holm_p"] is None


def test_dual_device_cap_timeout_malformed_and_tamper_rehearsal(tmp_path: Path) -> None:
    """Test <40% phone cap, phone timeout & malformed response retention, & tamper detection."""
    reh = rehearse_confirmatory_handoff(
        rehearsal_id="pytest_handoff_reh",
        sandbox_root=tmp_path / "reh",
    )
    assert reh["real_repo_frozen_manifest_exists"] is False
    assert reh["frozen_protocol_mode"] == "R1"
    assert len(reh["frozen_holm_endpoints"]) == 2
    assert reh["initial_verify"]["valid"] is True
    assert reh["tampered_verify"]["valid"] is False
    assert any(m.startswith("MODIFIED:") for m in reh["tampered_verify"]["mismatches"])

    assign = reh["assignment_summary"]
    assert assign["target_phone_fraction"] == 0.40
    assert assign["actual_assignments_counts"] == {"mac_ollama": 12, "xiaomi_llama_server": 3}
    assert assign["realized_phone_fraction"] == pytest.approx(3 / 15)
    assert assign["phone_target_reached"] is False
    assert assign["mixture_weight_identity_verified"] is True

    # Confirm same-backend pairing holds and both failure modes remain in primary denominator
    report = json.loads(Path(reh["report_bundle"]["confirmatory_report_json"]).read_text())
    rec_path = Path(report["raw_run_dir"]) / "records.jsonl"
    loaded_recs = [
        ScenarioEvaluationRecord.model_validate_json(line)
        for line in rec_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verify_same_backend_pairing(loaded_recs)
    assert report["by_backend_stratum"]["mac_ollama"]["n_assigned_scenarios"] == 12
    assert report["by_backend_stratum"]["xiaomi_llama_server"]["n_assigned_scenarios"] == 3

    a0 = report["condition_summaries"]["A0_baseline_direct"]
    a2 = report["condition_summaries"]["A2_provenance_reconciled"]
    # Scenario 1 flat=TimeoutError (A0/A1 exec_fail); Scenario 2 structured=malformed (A2/A3 parse)
    assert a0["n_execution_failures"] == 1
    assert a2["n_parse_failures"] == 1
    assert a0["n_total"] == 15
    assert a2["n_total"] == 15
    assert report["statistical_report"]["n_paired_scenarios"] == 15
    assert reh["recovery_sensitivity_summary"]["recovery_scenario_count"] == 2
    assert reh["recovery_sensitivity_summary"]["recovery_condition_event_count"] == 4

    table_md = Path(reh["report_bundle"]["confirmatory_manuscript_table_md"]).read_text()
    assert "FIXTURE TEST DATA" in table_md
    assert Path(reh["report_bundle"]["confirmatory_poster_figure_png"]).exists()
