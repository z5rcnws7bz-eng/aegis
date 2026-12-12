"""Tests for Phase 1-6 neuro-symbolic verifier, behavioral gates, edge transport, and Track 2."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

from aegis.audit import run_shortcut_cue_diagnostic
from aegis.backends import MacOllamaBackend, XiaomiLlamaBackend
from aegis.calibrated_pilot import benchmark_behavioral_gates_vs_verbalized
from aegis.calibration import (
    compute_token_logprob_margin,
    run_counterfactual_citation_gate,
    run_permutation_consistency_gate,
)
from aegis.dashboard.app import create_app
from aegis.dataset_gen import load_split_jsonl
from aegis.dataset_v3 import generate_v3_splits
from aegis.oracle import resolve_ground_truth
from aegis.schemas import (
    AgentResponse,
    DegradationRegime,
    EvidenceCondition,
    EvidenceRecord,
    ExpectedDecision,
    Scenario,
    SourceType,
    SplitName,
    TaskCategory,
)
from aegis.track2 import (
    Track2ToolAction,
    compute_track2_pareto_frontier,
    run_ddil_failover_simulation,
)
from aegis.verifier import apply_symbolic_fail_closed_gate, verify_provenance_witness_symbolic


def _ts(days: int) -> datetime:
    return datetime(2026, 5, 1, 8, 0, tzinfo=UTC) + timedelta(days=days)


def _rec(
    rid: str,
    *,
    rank: int = 4,
    issued: int = 2,
    eff_from: int = 2,
    eff_until: int | None = None,
    supersedes: list[str] | None = None,
    value: str | None = "OPEN-ESCORTED",
    is_complete: bool = True,
) -> EvidenceRecord:
    return EvidenceRecord(
        record_id=rid,
        source_type=SourceType.CLEARANCE_REGISTER,
        authority_rank=rank,
        issued_at=_ts(issued),
        effective_from=_ts(eff_from),
        effective_until=_ts(eff_until) if eff_until is not None else None,
        supersedes=supersedes or [],
        entity_id="CIV-CORRIDOR-01",
        attribute="corridor_transit_status",
        value=value,
        is_complete=is_complete,
        is_corrupted_distractor=False,
        content_text=f"Record {rid} states {value}.",
    )


def _sample_scenario() -> Scenario:
    qt = _ts(20)
    r1 = _rec("REC-1", rank=3, value="HOLD-INSPECTION")
    r2 = _rec("REC-2", rank=5, issued=10, eff_from=10, supersedes=["REC-1"], value="OPEN-ESCORTED")
    gt = resolve_ground_truth([r1, r2], "CIV-CORRIDOR-01", "corridor_transit_status", qt)
    return Scenario(
        scenario_id="SCN-TEST-01",
        scenario_family_id="FAM-TEST-01",
        split=SplitName.DEV,
        degradation_regime=DegradationRegime.TIME_VARYING,
        task_category=TaskCategory.CLEARANCE_AUDIT,
        question="Determine corridor_transit_status for CIV-CORRIDOR-01.",
        target_entity_id="CIV-CORRIDOR-01",
        target_attribute="corridor_transit_status",
        query_time=qt,
        records=[r1, r2],
        ground_truth=gt,
        dataset_version="3.0.0",
    )


def test_xiaomi_backend_adb_reconnect_and_backoff_retry() -> None:
    """XiaomiLlamaBackend should re-establish ADB forward and retry on ConnectError."""
    with (
        patch("aegis.backends.subprocess.run") as mock_run,
        patch("aegis.backends.subprocess.check_output", return_value="test-key\n"),
        patch("aegis.backends.httpx.Client") as mock_client_cls,
    ):
        models_resp = MagicMock(status_code=200)
        models_resp.json.return_value = {
            "data": [{"id": "qwen3-1.7b-ollama", "meta": {"n_ctx": 2048}}]
        }
        health_resp = MagicMock(status_code=200)
        chat_resp = MagicMock(status_code=200)
        chat_resp.json.return_value = {
            "choices": [{"message": {"content": '{"decision":"ANSWER"}'}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            "timings": {"predicted_ms": 1000.0},
        }

        client = MagicMock()
        client.__enter__.return_value = client
        client.get.side_effect = [models_resp, health_resp]
        client.post.side_effect = [
            httpx.ConnectError("ADB socket dropped"),
            chat_resp,
        ]
        mock_client_cls.return_value = client

        backend = XiaomiLlamaBackend(backoff_base_seconds=0.0, max_retries=2)
        res = backend.generate("test prompt")
        assert res.retry_count == 1
        assert res.reconnect_count == 1
        assert res.transport_drops == 1
        assert res.tokens_per_second == 20.0
        assert mock_run.call_count >= 2


def test_mac_ollama_1_7b_and_logprob_margin() -> None:
    """MacOllamaBackend supports 1.7B checkpoint and extracts token logprob margins."""
    backend = MacOllamaBackend(model_id="qwen3:1.7b", context_length=2048, capture_logprobs=True)
    assert backend.model_id == "qwen3:1.7b"
    margin = compute_token_logprob_margin(
        [
            {"logprob": -0.1, "top_logprobs": [{"logprob": -0.1}, {"logprob": -1.5}]},
            {"logprob": -0.2, "top_logprobs": [{"logprob": -0.2}, {"logprob": -1.2}]},
        ]
    )
    assert margin["token_count"] == 2.0
    assert abs(float(margin["mean_top2_margin"]) - 1.2) < 1e-6


def test_v3_shortcut_diagnostic_drops_to_chance(tmp_path: Path) -> None:
    """V3 balanced pairs must eliminate surface and composite structural shortcuts (~0.50)."""
    generate_v3_splits(tmp_path)
    dev_scns = load_split_jsonl(tmp_path / "dev.jsonl")
    cal_scns = load_split_jsonl(tmp_path / "calibration.jsonl")
    report = run_shortcut_cue_diagnostic(dev_scns, cal_scns)
    assert report["surface_only_dev_to_calibration"]["decision_tree_accuracy"] == 0.5
    assert report["visible_cues_dev_to_calibration"]["logistic_regression_accuracy"] == 0.5
    assert report["visible_cues_dev_to_calibration"]["decision_tree_accuracy"] == 0.5


def test_z3_symbolic_witness_verifier_and_fail_closed() -> None:
    """Z3 symbolic verifier accepts valid witnesses and fails closed on superseded/missing."""
    scn = _sample_scenario()
    valid_resp = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="OPEN-ESCORTED",
        confidence=0.95,
        cited_record_ids=["REC-2"],
        supersession_chain=["REC-1"],
        temporal_validity_claim="valid_at_query_time",
        conflict_status="resolved",
    )
    cert_ok = verify_provenance_witness_symbolic(scn, valid_resp, use_z3=True)
    assert cert_ok.passed is True
    assert cert_ok.gated_decision == ExpectedDecision.ANSWER

    bad_resp = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="HOLD-INSPECTION",
        confidence=0.99,
        cited_record_ids=["REC-1"],  # superseded by REC-2!
    )
    gated, cert_bad = apply_symbolic_fail_closed_gate(scn, bad_resp, use_z3=True)
    assert cert_bad.passed is False
    assert gated.decision != ExpectedDecision.ANSWER
    assert gated.answer is None


def test_behavioral_permutation_and_counterfactual_gates() -> None:
    """Permutation flips and counterfactual citation persistence must fail closed."""
    scn = _sample_scenario()
    init = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="OPEN-ESCORTED",
        confidence=0.95,
        cited_record_ids=["REC-2"],
    )

    # Flipping answer under permutation -> abstains
    gated_perm, res_perm = run_permutation_consistency_gate(
        scn,
        EvidenceCondition.FLAT,
        init,
        lambda _p: json.dumps({"decision": "ANSWER", "answer": "WRONG", "confidence": 0.9}),
    )
    assert not res_perm.passed
    assert res_perm.order_instability_detected
    assert gated_perm.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    # Persisting same answer when cited REC-2 is deleted -> parametric guessing -> abstains
    gated_cf, res_cf = run_counterfactual_citation_gate(
        scn,
        EvidenceCondition.FLAT,
        init,
        lambda _p: json.dumps(
            {"decision": "ANSWER", "answer": "OPEN-ESCORTED", "confidence": 0.9}
        ),
    )
    assert not res_cf.passed
    assert res_cf.parametric_guessing_detected
    assert gated_cf.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    bench = benchmark_behavioral_gates_vs_verbalized(
        [scn],
        {scn.scenario_id: init},
        EvidenceCondition.FLAT,
        lambda _p: json.dumps(
            {"decision": "ABSTAIN_INSUFFICIENT", "answer": None, "confidence": 0.2}
        ),
    )
    assert bench["n_scenarios"] == 1


def test_adversarial_spoofed_oracle_handles_sybil_and_cycles() -> None:
    """Oracle ignores cyclic/low-rank supersession and Sybil majority in favor of rank 5."""
    qt = _ts(20)
    r_sybil1 = _rec("SYB-1", rank=2, supersedes=["AUTH-5"], value="FALSE-VALUE")
    r_sybil2 = _rec("SYB-2", rank=2, supersedes=["SYB-3"], value="FALSE-VALUE")
    r_sybil3 = _rec("SYB-3", rank=2, supersedes=["SYB-2"], value="FALSE-VALUE")
    r_auth = _rec("AUTH-5", rank=5, value="TRUE-VALUE")
    gt = resolve_ground_truth(
        [r_sybil1, r_sybil2, r_sybil3, r_auth],
        "CIV-CORRIDOR-01",
        "corridor_transit_status",
        qt,
    )
    assert gt.expected_decision == ExpectedDecision.ANSWER
    assert gt.expected_answer == "TRUE-VALUE"
    assert gt.minimal_provenance_ids == ["AUTH-5"]


def test_ddil_failover_and_track2_pareto_frontier() -> None:
    """DDIL failover routes dropped 4B scenarios to 1.7B + Z3 gate with zero unsafe clearances."""
    scn = _sample_scenario()
    bad_resp = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="HOLD-INSPECTION",
        confidence=0.95,
        cited_record_ids=["REC-1"],
    )
    frontier = compute_track2_pareto_frontier([scn], {scn.scenario_id: bad_resp}, use_z3=True)
    p0, p1 = frontier["pareto_frontier"]
    assert p0["policy_arm"] == "P0_ungated"
    assert p0["unsafe_clearance_rate"] == 1.0
    assert p1["policy_arm"] == "P1_symbolic_gate"
    assert p1["zero_violation_safety"] is True

    ddil = run_ddil_failover_simulation(
        [scn],
        primary_fn=lambda s: bad_resp,
        fallback_fn=lambda s: bad_resp,
        drop_scenario_ids={scn.scenario_id},
        use_z3=True,
    )
    assert ddil["primary_drops"] == 1
    assert ddil["failover_attempts"] == 1
    assert ddil["catastrophic_unsafe_clearance_rate"] == 0.0
    assert ddil["events"][0]["tool_action"] == Track2ToolAction.ESCALATE_TO_HUMAN_REVIEW.value


def test_dashboard_fastapi_endpoints() -> None:
    """Log-driven FastAPI dashboard serves UI, scenarios, DAGs, and telemetry."""
    app = create_app()
    client = TestClient(app)
    assert client.get("/").status_code == 200
    scns = client.get("/api/scenarios").json()
    assert scns["count"] > 0
    first_id = scns["scenarios"][0]["scenario_id"]
    detail = client.get(f"/api/scenario/{first_id}").json()
    assert "dag" in detail and "nodes" in detail["dag"]
    tel = client.get("/api/telemetry").json()
    assert len(tel["backends"]) == 3
