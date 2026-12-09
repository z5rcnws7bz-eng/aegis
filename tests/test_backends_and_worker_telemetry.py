"""Tests for local backend telemetry, same-backend pairing, and worker comparison."""

from __future__ import annotations

from pathlib import Path

import pytest

from aegis.backends import BackendGenerationResult, MacOllamaBackend
from aegis.dataset_gen import generate_benchmark_splits
from aegis.experiment import (
    CandidateGeneration,
    compare_backend_worker_runs,
    derive_condition_records_from_candidates,
    mock_calibration_fixture_policies,
    run_factorial_pilot_dry_run,
)
from aegis.schemas import (
    AgentResponse,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    InferenceMetadata,
    ParseStatus,
    RunType,
    SplitName,
)


def test_mixed_backends_within_scenario_rejected(tmp_path: Path) -> None:
    splits = generate_benchmark_splits(
        seed=101,
        scenarios_per_regime={"dev": 1, "calibration": 1, "held_out": 1},
        output_dir=tmp_path / "splits",
    )
    scn = splits[SplitName.DEV][0]
    resp = AgentResponse(
        decision=ExpectedDecision.ANSWER,
        answer="VAL",
        confidence=0.9,
        cited_record_ids=[],
    )
    candidates = {
        (scn.scenario_id, EvidenceCondition.FLAT): CandidateGeneration(
            candidate_id="c1",
            scenario_id=scn.scenario_id,
            evidence_condition=EvidenceCondition.FLAT,
            backend_id="mac_ollama",
            model_id="qwen3:4b-instruct-2507-q4_K_M",
            prompt_text="p1",
            raw_model_output="{}",
            candidate_response=resp,
            parse_status=ParseStatus.OK,
            parse_error=None,
            execution_status=ExecutionStatus.OK,
            execution_error=None,
            input_tokens=100,
            output_tokens=20,
            model_load_ms=5.0,
            generation_ms=100.0,
            latency_ms=105.0,
        ),
        (scn.scenario_id, EvidenceCondition.STRUCTURED): CandidateGeneration(
            candidate_id="c2",
            scenario_id=scn.scenario_id,
            evidence_condition=EvidenceCondition.STRUCTURED,
            backend_id="xiaomi_llama_server",
            model_id="qwen3-1.7b-ollama",
            prompt_text="p2",
            raw_model_output="{}",
            candidate_response=resp,
            parse_status=ParseStatus.OK,
            parse_error=None,
            execution_status=ExecutionStatus.OK,
            execution_error=None,
            input_tokens=120,
            output_tokens=20,
            model_load_ms=0.0,
            generation_ms=90.0,
            latency_ms=90.0,
        ),
    }
    inf_meta = InferenceMetadata(
        model_id="mixed", provider="local", temperature=0.0, max_tokens=512
    )
    with pytest.raises(ValueError, match="Mixed backends prohibited"):
        derive_condition_records_from_candidates(
            scenarios=[scn],
            candidates=candidates,
            policies=mock_calibration_fixture_policies(),
            run_id="mixed_fail",
            inference_metadata=inf_meta,
        )


def test_backend_telemetry_recorded_and_comparable(tmp_path: Path) -> None:
    import shutil

    from aegis.config import find_repo_root

    repo_root = find_repo_root()
    for d in ["configs", "docs"]:
        shutil.copytree(repo_root / d, tmp_path / d)
    splits = generate_benchmark_splits(
        seed=202,
        scenarios_per_regime={"dev": 1, "calibration": 1, "held_out": 1},
        output_dir=tmp_path / "data" / "splits",
    )
    scns = splits[SplitName.DEV]

    def make_gen(backend_id: str, model_id: str, gen_ms: float):
        def _gen(scn, _cond, _prompt):
            raw = (
                '{"decision": "ANSWER", "answer": "X", "confidence": 0.9, '
                '"cited_record_ids": [], "conflict_detected": false}'
            )
            return BackendGenerationResult(
                backend_id=backend_id,
                model_id=model_id,
                provider="local_test",
                context_length=4096,
                raw_text=raw,
                input_tokens=200,
                output_tokens=30,
                model_load_ms=10.0,
                generation_ms=gen_ms,
                total_ms=gen_ms + 10.0,
            )

        return _gen

    s_a = run_factorial_pilot_dry_run(
        run_id="cmp_a",
        model_id="qwen3:4b-instruct-2507-q4_K_M",
        scenarios=scns,
        generator_fn=make_gen("mac_ollama", "qwen3:4b-instruct-2507-q4_K_M", 50.0),
        output_root=tmp_path,
        run_type=RunType.EMPIRICAL_MODEL,
        backend_id="mac_ollama",
    )
    s_b = run_factorial_pilot_dry_run(
        run_id="cmp_b",
        model_id="qwen3-1.7b-ollama",
        scenarios=scns,
        generator_fn=make_gen("xiaomi_llama_server", "qwen3-1.7b-ollama", 80.0),
        output_root=tmp_path,
        run_type=RunType.EMPIRICAL_MODEL,
        backend_id="xiaomi_llama_server",
        context_length=2048,
    )
    cmp = compare_backend_worker_runs(Path(s_a["run_dir"]), Path(s_b["run_dir"]))
    assert cmp["worker_a"]["backend_ids"] == ["mac_ollama"]
    assert cmp["worker_b"]["backend_ids"] == ["xiaomi_llama_server"]
    assert cmp["worker_a"]["output_validity_rate"] == 1.0
    assert cmp["worker_a"]["completed_scenarios_per_minute"] > 0.0
    assert MacOllamaBackend().context_length == 4096
