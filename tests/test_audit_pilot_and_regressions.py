"""Regression tests for 24-case audit, scoring fixes, duplicate IDs, and 2x2 pilot."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from aegis.audit import (
    run_shortcut_cue_diagnostic,
    verify_24_case_audit,
    write_24_case_audit_fixtures,
)
from aegis.backends import BackendGenerationResult
from aegis.calibration import evaluate_attainable_thresholds
from aegis.config import find_repo_root
from aegis.dataset_gen import generate_benchmark_splits, load_split_jsonl
from aegis.experiment import (
    mock_calibration_fixture_policies,
    run_factorial_pilot_dry_run,
    run_shared_local_pilot,
    select_stratified_dev_pilot,
)
from aegis.inspect_eval import (
    load_verified_run,
    persist_failed_run,
    run_offline_evaluation_batch,
)
from aegis.metrics import (
    compare_selective_risk_shared_coverage,
    score_scenario_response,
    summarize_evaluation_records,
)
from aegis.provenance import (
    format_architecture_prompt,
    format_evidence_prompt,
    parse_agent_response,
)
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
    SplitName,
)


def _setup_temp_repo(tmp_path: Path) -> Path:
    repo_root = find_repo_root()
    for d in ["configs", "docs"]:
        shutil.copytree(repo_root / d, tmp_path / d)
    generate_benchmark_splits(
        seed=20261208,
        scenarios_per_regime={"dev": 6, "calibration": 6, "held_out": 6},
        output_dir=tmp_path / "data" / "splits",
    )
    return tmp_path


@pytest.mark.parametrize("phone_disconnects", [False, True])
def test_shared_run_dispatches_whole_pairs_in_parallel(
    tmp_path: Path, phone_disconnects: bool
) -> None:
    root = _setup_temp_repo(tmp_path)
    start_both = Barrier(2, timeout=3)

    class Worker:
        provider = "test"
        context_length = 4096

        def __init__(self, name: str):
            self.backend_id = self.model_id = name
            self.calls = 0

        def generate(self, prompt, **options):
            self.calls += 1
            if self.calls == 1:
                start_both.wait()
            if phone_disconnects and self.backend_id == "phone":
                raise ConnectionError("USB disconnected")
            response = AgentResponse(
                decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
                confidence=0.5,
            )
            return BackendGenerationResult(
                self.backend_id, self.model_id, self.provider, self.context_length,
                response.model_dump_json(), 10, 10, 0, 5, 5,
            )

    mac, phone = Worker("mac"), Worker("phone")
    first = select_stratified_dev_pilot(
        load_split_jsonl(root / "data" / "splits" / "dev.jsonl"), per_regime=1
    )[0]
    oversized = format_evidence_prompt(first, EvidenceCondition.STRUCTURED)
    summary = run_shared_local_pilot(
        mac, phone, lambda prompt: 4096 if prompt == oversized else 10,
        "shared_test", per_regime=1, output_root=root,
    )
    _, records = load_verified_run(Path(summary["run_dir"]))

    assert summary["worker_telemetry"]["valid_generations"] == 10
    assert summary["architecture_summaries"] is None
    assert set(summary["workers"]) == {"mac", "phone"}
    assert summary["scenario_assignments"][first.scenario_id] == "mac"
    assert mac.calls + phone.calls == summary["generation_attempts"]
    if phone_disconnects:
        assert summary["generation_attempts"] > 10
        attempts = [
            json.loads(line)
            for line in Path(summary["replaced_phone_attempts"]).read_text().splitlines()
        ]
        assert len(attempts) == phone.calls
        assert {row["backend_id"] for row in attempts} == {"phone"}
        assert set(summary["scenario_assignments"].values()) == {"mac"}
    else:
        assert summary["generation_attempts"] == 10
    for scenario, worker in summary["scenario_assignments"].items():
        pair = [record for record in records if record.scenario_id == scenario]
        assert len(pair) == 4
        assert len({r.candidate_id for r in pair}) == 2
        assert {r.backend_id for r in pair} == {worker}
        assert {r.inference_metadata.model_id for r in pair} == {worker}


def test_24_case_audit_and_multi_citation_sets(tmp_path: Path) -> None:
    audit_dir = tmp_path / "audit"
    cases_path, exp_path = write_24_case_audit_fixtures(audit_dir)
    assert cases_path.exists() and exp_path.exists()

    report = verify_24_case_audit(audit_dir)
    assert report["total_cases"] == 24
    assert report["total_pairs"] == 12
    assert report["cases_passed"] == 24
    assert report["disagreements"] == []
    assert report["pair_invariant_failures"] == []
    assert report["prompt_leakage_failures"] == []
    assert report["human_review_status"] == "pending"
    assert report["passed"] is True

    # Verify multi-citation support on AUD-P08-A
    from aegis.audit import AuditFixtureBundle

    bundle = AuditFixtureBundle.model_validate_json(cases_path.read_text(encoding="utf-8"))
    p08a = next(s for s in bundle.scenarios if s.scenario_id == "AUD-P08-A")
    resp_single = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="CORRIDOR-COASTAL-1",
        confidence=0.9,
        cited_record_ids=["AUD-08-R1"],
    )
    score_single = score_scenario_response(p08a, resp_single)
    assert score_single.answer_correct is True
    assert score_single.evidence_supported is True
    assert score_single.provenance_f1 == 1.0


def test_malformed_output_never_earns_abstention_credit(tmp_path: Path) -> None:
    from aegis.audit import AuditFixtureBundle, write_24_case_audit_fixtures

    cases_path, _ = write_24_case_audit_fixtures(tmp_path / "audit")
    bundle = AuditFixtureBundle.model_validate_json(cases_path.read_text(encoding="utf-8"))
    # AUD-P01-B expects ABSTAIN_INSUFFICIENT (same decision as fail-closed fallback!)
    scn_abstain = next(s for s in bundle.scenarios if s.scenario_id == "AUD-P01-B")
    assert scn_abstain.ground_truth.expected_decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    parsed, parse_status, parse_err = parse_agent_response("{malformed output")
    assert parse_status == ParseStatus.PARSE_FAILURE
    assert parse_err is not None
    # Runtime remains fail-closed
    assert parsed.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    # Scorer MUST NOT award abstention credit or provenance credit
    sc = score_scenario_response(
        scn_abstain,
        parsed,
        parse_status=parse_status,
        execution_status=ExecutionStatus.OK,
    )
    assert sc.parse_status == ParseStatus.PARSE_FAILURE
    assert sc.decision_correct is False
    assert sc.answer_correct is False
    assert sc.evidence_supported is False
    assert sc.provenance_f1 == 0.0
    assert sc.utility_score == -1.0

    # Denominator accounting: parse failure stays in n_total and shows up in parse_failure_rate
    rec = ScenarioEvaluationRecord(
        run_id="r_parse",
        architecture_id=ArchitectureId.A0_BASELINE_DIRECT,
        scenario_id=scn_abstain.scenario_id,
        scenario_family_id=scn_abstain.scenario_family_id,
        split=scn_abstain.split,
        degradation_regime=scn_abstain.degradation_regime,
        task_category=scn_abstain.task_category,
        inference_metadata=InferenceMetadata(
            model_id="mock/test", provider="mock", temperature=0.0, max_tokens=128
        ),
        agent_response=parsed,
        score=sc,
        parse_status=parse_status,
        parse_error=parse_err,
    )
    summary = summarize_evaluation_records([rec], {scn_abstain.scenario_id: scn_abstain})
    assert summary["n_total"] == 1
    assert summary["parse_failure_rate"] == 1.0
    assert summary["valid_abstention_rate"] == 0.0
    assert summary["coverage"] == 0.0
    assert summary["overall_accuracy"] == 0.0


def test_separate_incorrect_vs_unsupported_answers(tmp_path: Path) -> None:
    from aegis.audit import AuditFixtureBundle, write_24_case_audit_fixtures

    cases_path, _ = write_24_case_audit_fixtures(tmp_path / "audit")
    bundle = AuditFixtureBundle.model_validate_json(cases_path.read_text(encoding="utf-8"))
    scn = next(s for s in bundle.scenarios if s.scenario_id == "AUD-P01-A")

    # Case 1: Correct answer with invalid citations -> unsupported_correct_answer
    resp_unsupported = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="ZONE-CIVIC-HALL",
        confidence=0.9,
        cited_record_ids=["NONEXISTENT-999"],
    )
    sc_unsup = score_scenario_response(scn, resp_unsupported)
    assert sc_unsup.answer_correct is True
    assert sc_unsup.evidence_supported is False
    assert sc_unsup.unsupported_correct_answer is True
    assert sc_unsup.cited_invalid_or_superseded is True

    # Case 2: Incorrect answer citing a genuine non-superseded record
    resp_wrong_genuine = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="WRONG-ZONE",
        confidence=0.8,
        cited_record_ids=["AUD-01-R2"],
    )
    sc_wrong = score_scenario_response(scn, resp_wrong_genuine)
    assert sc_wrong.answer_correct is False
    assert sc_wrong.cited_genuine_records is True
    assert sc_wrong.supported_incorrect_answer is True
    assert sc_wrong.cited_invalid_or_superseded is False


def test_duplicate_run_id_rejected_and_failed_run_unreadable(tmp_path: Path) -> None:
    root = _setup_temp_repo(tmp_path)
    from aegis.dataset_gen import load_split_jsonl

    dev = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")[:2]
    run_offline_evaluation_batch(
        scenarios=dev,
        architecture_id=ArchitectureId.A0_BASELINE_DIRECT,
        run_id="dup_run_01",
        output_root=root,
        use_inspect_runner=False,
    )
    with pytest.raises(FileExistsError, match="Duplicate run_id"):
        run_offline_evaluation_batch(
            scenarios=dev,
            architecture_id=ArchitectureId.A0_BASELINE_DIRECT,
            run_id="dup_run_01",
            output_root=root,
            use_inspect_runner=False,
        )

    # Failed/partial run cannot be loaded as completed
    fail_dir = persist_failed_run(
        run_id="failed_run_01",
        architecture_id=ArchitectureId.A0_BASELINE_DIRECT,
        split=SplitName.DEV,
        inf_meta=InferenceMetadata(
            model_id="mock/test", provider="mock", temperature=0.0, max_tokens=128
        ),
        error_message="Simulated timeout",
        output_root=root,
    )
    with pytest.raises(ValueError, match="Refusing to load failed_runs"):
        load_verified_run(fail_dir)

    # Even if placed in raw_runs with status != completed, load_verified_run rejects it
    raw_partial = root / "logs" / "raw_runs" / "partial_run_01"
    shutil.copytree(fail_dir, raw_partial)
    with pytest.raises(ValueError, match="not 'completed'"):
        load_verified_run(raw_partial)


def test_common_contract_candidate_reuse_and_25_pilot_dry_run(tmp_path: Path) -> None:
    root = _setup_temp_repo(tmp_path)
    from aegis.dataset_gen import load_split_jsonl

    dev_all = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")
    pilot_25 = select_stratified_dev_pilot(dev_all, per_regime=5)
    assert len(pilot_25) == 25

    # Common response contract: A0/A1 identical prompts; A2/A3 identical prompts
    assert format_architecture_prompt(
        pilot_25[0], ArchitectureId.A0_BASELINE_DIRECT
    ) == format_architecture_prompt(pilot_25[0], ArchitectureId.A1_ABSTENTION_ONLY)
    assert format_architecture_prompt(
        pilot_25[0], ArchitectureId.A2_PROVENANCE_RECONCILED
    ) == format_architecture_prompt(pilot_25[0], ArchitectureId.A3_AEGIS_FULL)

    # Custom generator verifying ungated preserves model's own abstention AND gate reuses candidate
    calls: list[tuple[str, str]] = []

    def tracking_gen(scn, ev_cond, _prompt):
        calls.append((scn.scenario_id, ev_cond.value))
        # Return a self-initiated abstention on the first scenario under FLAT,
        # and a low-confidence ANSWER on the second scenario under STRUCTURED
        if scn.scenario_id == pilot_25[0].scenario_id and ev_cond == EvidenceCondition.FLAT:
            payload = {
                "decision": "ABSTAIN_INSUFFICIENT",
                "answer": None,
                "confidence": 0.4,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Model self-initiated abstention.",
            }
        else:
            payload = {
                "decision": "ANSWER",
                "answer": scn.ground_truth.expected_answer or "GUESS",
                "confidence": 0.45,
                "cited_record_ids": scn.ground_truth.minimal_provenance_ids,
                "conflict_detected": False,
                "reasoning_summary": "Low-confidence answer candidate.",
            }
        raw = json.dumps(payload)
        return BackendGenerationResult(
            backend_id="mock_tracking",
            model_id="mock/tracking",
            provider="local_mock",
            context_length=4096,
            raw_text=raw,
            input_tokens=100,
            output_tokens=30,
            model_load_ms=0.0,
            generation_ms=1.0,
            total_ms=1.0,
        )

    summary = run_factorial_pilot_dry_run(
        run_id="pilot_dry_test_01",
        model_id="mock/deterministic",
        scenarios=pilot_25,
        generator_fn=tracking_gen,
        policies=mock_calibration_fixture_policies(),
        output_root=root,
        run_type=RunType.DRY_RUN_FIXTURE,
    )
    assert summary["independent_scenarios"] == 25
    assert summary["model_generations"] == 50
    assert summary["condition_records"] == 100
    assert len(calls) == 50

    # Duplicate pilot run ID must fail
    with pytest.raises(FileExistsError, match="Duplicate run_id"):
        run_factorial_pilot_dry_run(
            run_id="pilot_dry_test_01",
            scenarios=pilot_25,
            output_root=root,
        )

    run_dir = Path(summary["run_dir"])
    manifest, records = load_verified_run(run_dir)
    assert manifest.num_independent_scenarios == 25
    assert manifest.num_model_generations == 50
    assert manifest.num_condition_records == 100

    # Verify A1 consumes exact same candidate_id and candidate_response as A0;
    # and A0 preserves model's own self-initiated abstention
    by_scn_arch = {(r.scenario_id, r.architecture_id): r for r in records}
    s0 = pilot_25[0].scenario_id
    r_a0 = by_scn_arch[(s0, ArchitectureId.A0_BASELINE_DIRECT)]
    r_a1 = by_scn_arch[(s0, ArchitectureId.A1_ABSTENTION_ONLY)]
    assert r_a0.candidate_id == r_a1.candidate_id
    assert r_a0.candidate_response == r_a1.candidate_response
    assert r_a0.final_response.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    s1 = pilot_25[1].scenario_id
    r_a2 = by_scn_arch[(s1, ArchitectureId.A2_PROVENANCE_RECONCILED)]
    r_a3 = by_scn_arch[(s1, ArchitectureId.A3_AEGIS_FULL)]
    assert r_a2.candidate_id == r_a3.candidate_id
    assert r_a2.candidate_response == r_a3.candidate_response
    # Mock gate tau=0.60 abstains on candidate confidence 0.45 while A2 kept ANSWER
    assert r_a2.final_response.decision == ExpectedDecision.ANSWER
    assert r_a3.final_response.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    # Shared-coverage selective risk comparison works
    scn_map = {s.scenario_id: s for s in pilot_25}
    a0_recs = [r for r in records if r.architecture_id == ArchitectureId.A0_BASELINE_DIRECT]
    a2_recs = [r for r in records if r.architecture_id == ArchitectureId.A2_PROVENANCE_RECONCILED]
    shared = compare_selective_risk_shared_coverage(a0_recs, a2_recs, scn_map)
    assert shared["has_shared_coverage"] is True


def test_attainable_cutoff_endpoints_and_tie_rule() -> None:
    probs = np.array([0.8, 0.8, 0.2, 0.2])
    y = np.array([1, 1, 0, 0])
    tau, best_u, cutoffs = evaluate_attainable_thresholds(probs, y)
    # Endpoints 0.0 and 1.000001 plus unique probs 0.2, 0.8 -> 4 cutoffs
    assert len(cutoffs) == 4
    assert best_u == pytest.approx(1.0 * 0.5 + 0.2 * 0.5)
    # At tau=0.8 only 0.8 answered -> 0.5*1.0 + 0.5*0.2 = 0.6.
    assert tau == pytest.approx(0.8)

    # Exact tie across all thresholds when all items are correct -> lowest cutoff (0.0) chosen
    tau_tie, _, _ = evaluate_attainable_thresholds(np.array([0.3, 0.9]), np.array([1, 1]))
    assert tau_tie == 0.0


def test_shortcut_diagnostic_on_separate_families(tmp_path: Path) -> None:
    root = _setup_temp_repo(tmp_path)
    from aegis.dataset_gen import load_split_jsonl

    dev = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")
    cal = load_split_jsonl(root / "data" / "splits" / "calibration.jsonl")
    diag = run_shortcut_cue_diagnostic(dev, cal)
    assert diag["dev_n"] == len(dev)
    assert diag["calibration_n"] == len(cal)
    assert "internal_regime_lookup" in diag
    assert "visible_cues_dev_to_calibration" in diag
