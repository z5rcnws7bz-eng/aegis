"""Tests for v2 4-split disjointness, citation distinction, calibration strata, and pilot."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from aegis.audit import generate_v2_audit_report
from aegis.backends import BackendGenerationResult
from aegis.calibrated_pilot import (
    fit_and_save_v2_calibration,
    preassign_scenarios_to_backends,
    run_calibrated_v2_pilot,
)
from aegis.config import find_repo_root
from aegis.dataset_gen import generate_benchmark_splits, load_split_jsonl
from aegis.dataset_v2 import generate_v2_splits, verify_v2_disjointness
from aegis.metrics import compare_selective_risk_shared_coverage, score_scenario_response
from aegis.schemas import (
    AgentResponse,
    ExpectedDecision,
)


class _StubBackend:
    def __init__(
        self,
        backend_id: str,
        model_id: str,
        context_length: int,
        *,
        fail_for_ids: set[str] | None = None,
        constant_low_conf_wrong: bool = False,
    ) -> None:
        self.backend_id = backend_id
        self.model_id = model_id
        self.provider = "stub"
        self.context_length = context_length
        self.fail_for_ids = fail_for_ids or set()
        self.constant_low_conf_wrong = constant_low_conf_wrong

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = 20261208,
    ) -> BackendGenerationResult:
        for fid in self.fail_for_ids:
            if fid in prompt:
                raise RuntimeError(f"Simulated transport error for {fid}")

        # Alternate confidence/correctness deterministically from prompt hash so both
        # classes (correct=1, wrong=0) appear cleanly in calibration strata.
        is_struct = "Evidence Condition: structured" in prompt
        high = (sum(ord(c) for c in prompt[:80]) % 2) == 0
        if self.constant_low_conf_wrong:
            payload = {
                "decision": "ANSWER",
                "answer": "WRONG_CONST",
                "confidence": 0.4,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Stub wrong.",
            }
        elif high or is_struct:
            # Extract first record ID from prompt for valid-looking JSON
            payload = {
                "decision": "ANSWER",
                "answer": "STUB_ANS",
                "confidence": 0.85 if high else 0.35,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Stub answer.",
            }
        else:
            payload = {
                "decision": "ABSTAIN_INSUFFICIENT",
                "answer": None,
                "confidence": 0.25,
                "cited_record_ids": [],
                "conflict_detected": False,
                "reasoning_summary": "Stub abstain.",
            }
        raw = json.dumps(payload)
        return BackendGenerationResult(
            backend_id=self.backend_id,
            model_id=self.model_id,
            provider=self.provider,
            context_length=self.context_length,
            raw_text=raw,
            input_tokens=300,
            output_tokens=40,
            model_load_ms=0.0,
            generation_ms=5.0,
            total_ms=5.0,
        )


def _setup_v2_workspace(tmp_path: Path) -> Path:
    repo_root = find_repo_root()
    for d in ["configs", "docs"]:
        shutil.copytree(repo_root / d, tmp_path / d)
    generate_benchmark_splits(
        seed=11,
        scenarios_per_regime={"dev": 4, "calibration": 4, "held_out": 4},
        output_dir=tmp_path / "data" / "splits",
    )
    generate_v2_splits(
        seed=22,
        scenarios_per_regime={"dev": 4, "calibration": 8, "pilot": 4, "held_out": 4},
        output_dir=tmp_path / "data" / "v2" / "splits",
    )
    return tmp_path


def test_v2_disjointness_and_audit_report(tmp_path: Path) -> None:
    root = _setup_v2_workspace(tmp_path)
    disjoint = verify_v2_disjointness(root / "data" / "v2" / "splits")
    assert disjoint["dataset_version"] == "2.0.0"
    assert disjoint["disjoint"] is True
    assert disjoint["counts"] == {"dev": 20, "calibration": 40, "pilot": 20, "held_out": 20}

    rep = generate_v2_audit_report(root=root)
    assert rep["matched_pair_audit_summary"]["passed"] is True
    assert len(rep["cases"]) == 24
    chk = rep["citation_distinction_check"]
    assert chk["existing_non_supporting_citation"]["cited_genuine_records"] is True
    assert chk["existing_non_supporting_citation"]["evidence_supported"] is False
    assert chk["existing_non_supporting_citation"]["unsupported_correct_answer"] is True
    assert chk["supporting_citation"]["evidence_supported"] is True
    assert (root / "artifacts" / "audits" / "v2_audit_report.json").exists()


def test_citation_exists_vs_supports_answer(tmp_path: Path) -> None:
    from aegis.audit import AuditFixtureBundle, write_24_case_audit_fixtures

    cases_path, _ = write_24_case_audit_fixtures(tmp_path / "audit")
    bundle = AuditFixtureBundle.model_validate_json(cases_path.read_text(encoding="utf-8"))
    p01a = next(s for s in bundle.scenarios if s.scenario_id == "AUD-P01-A")

    # Right answer, cites EXISTING record AUD-01-R1 (rank-2 ledger), NOT governing AUD-01-R2
    sc_existing_nonsupport = score_scenario_response(
        p01a,
        AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer="ZONE-CIVIC-HALL",
            confidence=0.95,
            cited_record_ids=["AUD-01-R1"],
        ),
    )
    assert sc_existing_nonsupport.answer_correct is True
    assert sc_existing_nonsupport.cited_genuine_records is True
    assert sc_existing_nonsupport.cited_invalid_or_superseded is False
    assert sc_existing_nonsupport.evidence_supported is False
    assert sc_existing_nonsupport.unsupported_correct_answer is True

    # Right answer, cites NONEXISTENT record
    sc_nonexistent = score_scenario_response(
        p01a,
        AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer="ZONE-CIVIC-HALL",
            confidence=0.95,
            cited_record_ids=["AUD-99-FAKE"],
        ),
    )
    assert sc_nonexistent.cited_genuine_records is False
    assert sc_nonexistent.evidence_supported is False
    assert sc_nonexistent.unsupported_correct_answer is True


def test_calibrated_pilot_per_stratum_exclusion_and_recovery_separation(tmp_path: Path) -> None:
    root = _setup_v2_workspace(tmp_path)
    # Build stub backends where Mac produces valid fitted gates (real answers on some
    # scenarios so both correct=1 and correct=0 occur), while Phone produces single-class
    # wrong answers -> Phone stratum marked `insufficient_data` and excluded.
    cal_scns = {
        s.scenario_id: s
        for s in load_split_jsonl(root / "data" / "v2" / "splits" / "calibration.jsonl")
    }
    pilot_scns = load_split_jsonl(root / "data" / "v2" / "splits" / "pilot.jsonl")

    class _MixedMac(_StubBackend):
        def generate(
            self,
            prompt: str,
            *,
            max_tokens: int = 512,
            temperature: float = 0.0,
            seed: int | None = 20261208,
        ):
            matched = next(
                (s for sid, s in cal_scns.items() if sid in prompt or s.target_entity_id in prompt),
                None,
            )
            if (
                matched
                and matched.ground_truth.expected_answer
                and (int(matched.scenario_id.split("-")[-1]) % 2 == 0)
            ):
                payload = {
                    "decision": "ANSWER",
                    "answer": matched.ground_truth.expected_answer,
                    "confidence": 0.9,
                    "cited_record_ids": matched.ground_truth.minimal_provenance_ids,
                    "conflict_detected": False,
                    "reasoning_summary": "Matched.",
                }
            else:
                payload = {
                    "decision": "ANSWER",
                    "answer": "WRONG_VAL",
                    "confidence": 0.35,
                    "cited_record_ids": [],
                    "conflict_detected": False,
                    "reasoning_summary": "Low conf guess.",
                }
            raw = json.dumps(payload)
            return BackendGenerationResult(
                backend_id=self.backend_id,
                model_id=self.model_id,
                provider="stub",
                context_length=4096,
                raw_text=raw,
                input_tokens=300,
                output_tokens=30,
                model_load_ms=1.0,
                generation_ms=5.0,
                total_ms=6.0,
            )

    mac = _MixedMac("mac_ollama", "qwen3:4b-instruct-2507-q4_K_M", 4096)
    # Fail on first pilot scenario on phone to verify separate recovery reporting
    phone = _StubBackend(
        "xiaomi_llama_server",
        "qwen3-1.7b-ollama",
        2048,
        fail_for_ids={pilot_scns[0].target_entity_id},
        constant_low_conf_wrong=True,
    )

    cal_art = fit_and_save_v2_calibration(
        mac=mac,
        phone=phone,
        count_phone_tokens=lambda p: 400,
        cal_run_id="test_v2_cal_01",
        output_root=root,
        phone_target_fraction=0.40,
        min_proposed_answers=4,
    )
    mac_flat = cal_art["strata"]["mac_ollama|qwen3:4b-instruct-2507-q4_K_M|flat"]
    phone_flat = cal_art["strata"]["xiaomi_llama_server|qwen3-1.7b-ollama|flat"]
    assert mac_flat["calibration_status"] == "fitted"
    assert phone_flat["calibration_status"] == "insufficient_data"

    cal_params_path = (
        root / "artifacts" / "calibration" / "test_v2_cal_01" / "calibration_params.json"
    )
    pilot_rep = run_calibrated_v2_pilot(
        mac=mac,
        phone=phone,
        count_phone_tokens=lambda p: 400,
        calibration_params_path=cal_params_path,
        pilot_run_id="test_v2_pilot_01",
        output_root=root,
        phone_target_fraction=0.40,
        allow_mac_recovery=True,
    )
    # Xiaomi excluded from calibrated comparison because insufficient_data
    assert pilot_rep["calibrated_comparison"]["included_backends"] == ["mac_ollama"]
    assert pilot_rep["calibrated_comparison"]["excluded_backends"] == ["xiaomi_llama_server"]
    assert len(pilot_rep["calibrated_comparison"]["calibration_limitations"]) >= 2

    # Shared coverage unsupported comparison works on calibrated records
    a0_sum = pilot_rep["assigned_backend_condition_summaries"]["A0_baseline_direct"]
    assert "denominators" in a0_sum
    assert a0_sum["denominators"]["unsupported_among_answered"] == a0_sum["n_valid_answered"]
    assert a0_sum["denominators"]["coverage"] == a0_sum["n_total"]
    shared_empty = compare_selective_risk_shared_coverage([], [], {}, metric="unsupported")
    assert shared_empty["has_shared_coverage"] is False
    assigned = preassign_scenarios_to_backends(
        pilot_scns, "mac", "phone", {s.scenario_id for s in pilot_scns}
    )
    assert len(assigned) == len(pilot_scns)
