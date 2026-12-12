"""2x2 factorial candidate-reuse runner, local backend evaluation, and worker comparison."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from aegis.backends import BackendGenerationResult, LocalInferenceBackend
from aegis.baselines import run_deterministic_architecture_baseline
from aegis.calibration import CalibratedAbstentionPolicy
from aegis.config import find_repo_root, load_study_config
from aegis.freeze import current_git_commit, verify_freeze_manifest
from aegis.inspect_eval import ensure_unique_run_id, load_verified_run, persist_failed_run
from aegis.metrics import (
    compare_selective_risk_shared_coverage,
    score_scenario_response,
    summarize_evaluation_records,
)
from aegis.provenance import format_evidence_prompt, parse_agent_response
from aegis.schemas import (
    AgentResponse,
    ArchitectureId,
    DegradationRegime,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    InferenceMetadata,
    ParseStatus,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    SplitName,
)


@dataclass
class CandidateGeneration:
    """Single model/generator output for (scenario, evidence_condition)."""

    candidate_id: str
    scenario_id: str
    evidence_condition: EvidenceCondition
    backend_id: str
    model_id: str
    prompt_text: str
    raw_model_output: str
    candidate_response: AgentResponse
    parse_status: ParseStatus
    parse_error: str | None
    execution_status: ExecutionStatus
    execution_error: str | None
    input_tokens: int
    output_tokens: int
    model_load_ms: float
    generation_ms: float
    latency_ms: float
    retry_count: int = 0
    tokens_per_second: float = 0.0
    reconnect_count: int = 0
    transport_drops: int = 0
    logprobs: list[dict[str, Any]] | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)


CandidateGeneratorFn = Callable[[Scenario, EvidenceCondition, str], BackendGenerationResult]


def select_stratified_dev_pilot(
    dev_scenarios: list[Scenario],
    per_regime: int = 5,
) -> list[Scenario]:
    """Select an exact stratified subset (`per_regime` cases per present regime)."""
    present = {scn.degradation_regime for scn in dev_scenarios}
    regimes = [r for r in DegradationRegime if r in present]
    by_regime: dict[DegradationRegime, list[Scenario]] = {r: [] for r in regimes}
    for scn in dev_scenarios:
        if len(by_regime[scn.degradation_regime]) < per_regime:
            by_regime[scn.degradation_regime].append(scn)

    selected: list[Scenario] = []
    for r in regimes:
        if len(by_regime[r]) < per_regime:
            raise ValueError(
                f"Insufficient scenarios for regime {r.value}: "
                f"found {len(by_regime[r])}, required {per_regime}"
            )
        selected.extend(by_regime[r])
    return selected


def verify_prompt_excludes_oracle_data(prompt: str, scenario: Scenario) -> None:
    """Assert that prompt never leaks oracle-only metadata or ground-truth rationale."""
    forbidden_markers = [
        "is_corrupted_distractor",
        "ground_truth",
        "minimal_provenance_ids",
        "acceptable_provenance_sets",
        scenario.ground_truth.rationale,
    ]
    for marker in forbidden_markers:
        if marker and marker in prompt:
            raise AssertionError(
                f"Oracle leakage detected in prompt for {scenario.scenario_id}: found '{marker}'"
            )


def default_mock_candidate_generator(
    scenario: Scenario,
    evidence_condition: EvidenceCondition,
    prompt: str,
) -> BackendGenerationResult:
    """Zero-cost deterministic mock candidate generator for dry-run pilot verification."""
    if evidence_condition == EvidenceCondition.FLAT:
        resp = run_deterministic_architecture_baseline(
            scenario, ArchitectureId.A0_BASELINE_DIRECT
        )
    else:
        resp = run_deterministic_architecture_baseline(
            scenario, ArchitectureId.A2_PROVENANCE_RECONCILED
        )
        if resp.conflict_detected or resp.answer == "UNVERIFIED":
            resp = AgentResponse(
                decision=resp.decision,
                answer=resp.answer,
                confidence=0.35,
                cited_record_ids=resp.cited_record_ids,
                conflict_detected=resp.conflict_detected,
                reasoning_summary=resp.reasoning_summary,
            )
    raw = resp.model_dump_json()
    return BackendGenerationResult(
        backend_id="mock_local",
        model_id="mock/deterministic",
        provider="local_mock",
        context_length=4096,
        raw_text=raw,
        input_tokens=max(1, len(prompt) // 4),
        output_tokens=max(1, len(raw) // 4),
        model_load_ms=0.0,
        generation_ms=0.1,
        total_ms=0.1,
    )


def mock_calibration_fixture_policies() -> dict[EvidenceCondition, CalibratedAbstentionPolicy]:
    """Explicitly labeled mock-fixture calibration policies for pipeline checks."""
    return {
        EvidenceCondition.FLAT: CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.80,
            calibration_source="mock_fixture_not_calibrated",
        ),
        EvidenceCondition.STRUCTURED: CalibratedAbstentionPolicy(
            logit_scale=1.0,
            logit_bias=0.0,
            abstention_threshold=0.60,
            calibration_source="mock_fixture_not_calibrated",
        ),
    }


def generate_candidate(
    scenario: Scenario,
    evidence_condition: EvidenceCondition,
    generator_fn: CandidateGeneratorFn,
    candidate_prefix: str,
    backend_id_hint: str = "unknown_backend",
    model_id_hint: str = "unknown_model",
) -> CandidateGeneration:
    """Generate and parse one candidate for (scenario, evidence_condition)."""
    prompt = format_evidence_prompt(scenario, evidence_condition)
    verify_prompt_excludes_oracle_data(prompt, scenario)
    cand_id = f"{candidate_prefix}:{scenario.scenario_id}:{evidence_condition.value}"

    t0 = time.perf_counter()
    try:
        res = generator_fn(scenario, evidence_condition, prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        resp, p_status, p_err = parse_agent_response(res.raw_text)
        attempt_rec = {
            "attempt_index": 1,
            "backend_id": res.backend_id,
            "model_id": res.model_id,
            "parse_status": p_status.value,
            "parse_error": p_err,
            "execution_status": ExecutionStatus.OK.value,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "generation_ms": res.generation_ms,
            "tokens_per_second": res.tokens_per_second,
            "retry_count": res.retry_count,
            "reconnect_count": res.reconnect_count,
            "transport_drops": res.transport_drops,
            "raw_model_output": res.raw_text,
        }
        return CandidateGeneration(
            candidate_id=cand_id,
            scenario_id=scenario.scenario_id,
            evidence_condition=evidence_condition,
            backend_id=res.backend_id,
            model_id=res.model_id,
            prompt_text=prompt,
            raw_model_output=res.raw_text,
            candidate_response=resp,
            parse_status=p_status,
            parse_error=p_err,
            execution_status=ExecutionStatus.OK,
            execution_error=None,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            model_load_ms=res.model_load_ms,
            generation_ms=res.generation_ms,
            latency_ms=res.total_ms or elapsed_ms,
            retry_count=res.retry_count,
            tokens_per_second=res.tokens_per_second,
            reconnect_count=res.reconnect_count,
            transport_drops=res.transport_drops,
            logprobs=res.logprobs,
            attempts=[attempt_rec],
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        fallback = AgentResponse(
            decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
            answer=None,
            confidence=0.0,
            cited_record_ids=[],
            conflict_detected=False,
            reasoning_summary="Fail-closed runtime fallback due to execution error.",
        )
        attempt_rec = {
            "attempt_index": 1,
            "backend_id": backend_id_hint,
            "model_id": model_id_hint,
            "parse_status": ParseStatus.OK.value,
            "parse_error": None,
            "execution_status": ExecutionStatus.EXECUTION_FAILURE.value,
            "execution_error": f"{type(exc).__name__}: {exc}",
            "input_tokens": 0,
            "output_tokens": 0,
            "generation_ms": 0.0,
            "raw_model_output": "",
        }
        return CandidateGeneration(
            candidate_id=cand_id,
            scenario_id=scenario.scenario_id,
            evidence_condition=evidence_condition,
            backend_id=backend_id_hint,
            model_id=model_id_hint,
            prompt_text=prompt,
            raw_model_output="",
            candidate_response=fallback,
            parse_status=ParseStatus.OK,
            parse_error=None,
            execution_status=ExecutionStatus.EXECUTION_FAILURE,
            execution_error=f"{type(exc).__name__}: {exc}",
            input_tokens=0,
            output_tokens=0,
            model_load_ms=0.0,
            generation_ms=0.0,
            latency_ms=elapsed_ms,
            retry_count=0,
            attempts=[attempt_rec],
        )


def derive_condition_records_from_candidates(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    policies: dict[EvidenceCondition, CalibratedAbstentionPolicy],
    run_id: str,
    inference_metadata: InferenceMetadata,
    utility_weights: dict[str, float] | None = None,
    catastrophic_conf_threshold: float = 0.7,
    backend_metadata: dict[str, InferenceMetadata] | None = None,
    stratum_policies: dict[tuple[str, str, EvidenceCondition], CalibratedAbstentionPolicy]
    | None = None,
) -> list[ScenarioEvaluationRecord]:
    """Derive 4 factorial condition records from 2 candidates per scenario.

    Enforces that each scenario's `flat` and `structured` candidates were produced
    by the EXACT SAME backend (`backend_id`).
    """
    condition_map = [
        (ArchitectureId.A0_BASELINE_DIRECT, EvidenceCondition.FLAT, False),
        (ArchitectureId.A1_ABSTENTION_ONLY, EvidenceCondition.FLAT, True),
        (ArchitectureId.A2_PROVENANCE_RECONCILED, EvidenceCondition.STRUCTURED, False),
        (ArchitectureId.A3_AEGIS_FULL, EvidenceCondition.STRUCTURED, True),
    ]

    records: list[ScenarioEvaluationRecord] = []
    for scn in scenarios:
        cand_flat = candidates[(scn.scenario_id, EvidenceCondition.FLAT)]
        cand_struct = candidates[(scn.scenario_id, EvidenceCondition.STRUCTURED)]
        if cand_flat.backend_id != cand_struct.backend_id:
            raise ValueError(
                f"Mixed backends prohibited for scenario {scn.scenario_id}: "
                f"flat={cand_flat.backend_id}, structured={cand_struct.backend_id}"
            )

        for arch_id, ev_cond, apply_gate in condition_map:
            cand = candidates[(scn.scenario_id, ev_cond)]
            if stratum_policies is not None:
                policy = stratum_policies[(cand.backend_id, cand.model_id, ev_cond)]
            else:
                policy = policies[ev_cond]

            gate_active = apply_gate and policy.calibration_status != "insufficient_data"
            if cand.execution_status != ExecutionStatus.OK:
                final_resp = cand.candidate_response
            elif gate_active:
                final_resp = policy.apply(cand.candidate_response, parse_status=cand.parse_status)
            else:
                final_resp = cand.candidate_response

            scn_score = score_scenario_response(
                scenario=scn,
                response=final_resp,
                utility_weights=utility_weights,
                catastrophic_conf_threshold=catastrophic_conf_threshold,
                parse_status=cand.parse_status,
                execution_status=cand.execution_status,
            )

            source_metadata = (backend_metadata or {}).get(cand.backend_id, inference_metadata)
            if not apply_gate:
                cal_src = "ungated"
            elif policy.calibration_status == "insufficient_data":
                cal_src = "insufficient_data_ungated"
            else:
                cal_src = policy.calibration_source

            meta = source_metadata.model_copy(
                update={
                    "backend_id": cand.backend_id,
                    "model_id": cand.model_id,
                    "calibration_threshold": policy.abstention_threshold if gate_active else None,
                    "calibration_temperature": policy.logit_scale if gate_active else None,
                    "calibration_source": cal_src,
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
                    input_tokens=cand.input_tokens if not apply_gate else 0,
                    output_tokens=cand.output_tokens if not apply_gate else 0,
                    model_load_ms=cand.model_load_ms if not apply_gate else 0.0,
                    generation_ms=cand.generation_ms if not apply_gate else 0.0,
                    latency_ms=cand.latency_ms,
                    parse_status=cand.parse_status,
                    parse_error=cand.parse_error,
                    execution_status=cand.execution_status,
                    execution_error=cand.execution_error,
                    retry_count=cand.retry_count,
                    attempts=cand.attempts if not apply_gate else [],
                    raw_model_output=cand.raw_model_output,
                )
            )
    return records


def compute_worker_telemetry(
    scenarios: list[Scenario],
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration],
    total_wall_seconds: float,
) -> dict[str, Any]:
    """Summarize worker load time, generation time, throughput, and output validity."""
    cand_list = list(candidates.values())
    n_gens = len(cand_list)
    n_valid = sum(
        1
        for c in cand_list
        if c.parse_status == ParseStatus.OK and c.execution_status == ExecutionStatus.OK
    )
    n_parse_fail = sum(1 for c in cand_list if c.parse_status != ParseStatus.OK)
    n_exec_fail = sum(1 for c in cand_list if c.execution_status != ExecutionStatus.OK)

    completed_scenarios = sum(
        1
        for s in scenarios
        if all(
            candidates[(s.scenario_id, cond)].parse_status == ParseStatus.OK
            and candidates[(s.scenario_id, cond)].execution_status == ExecutionStatus.OK
            for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]
        )
    )
    wall_min = total_wall_seconds / 60.0 if total_wall_seconds > 0 else 0.0
    completed_per_min = (completed_scenarios / wall_min) if wall_min > 0 else 0.0
    attempted_per_min = (len(scenarios) / wall_min) if wall_min > 0 else 0.0

    load_times = [c.model_load_ms for c in cand_list]
    gen_times = [c.generation_ms for c in cand_list if c.execution_status == ExecutionStatus.OK]
    in_toks = [c.input_tokens for c in cand_list if c.execution_status == ExecutionStatus.OK]
    out_toks = [c.output_tokens for c in cand_list if c.execution_status == ExecutionStatus.OK]

    return {
        "backend_ids": sorted({c.backend_id for c in cand_list}),
        "model_ids": sorted({c.model_id for c in cand_list}),
        "total_scenarios": len(scenarios),
        "completed_scenarios": completed_scenarios,
        "total_generations": n_gens,
        "valid_generations": n_valid,
        "output_validity_rate": (n_valid / n_gens) if n_gens else 0.0,
        "parse_failure_count": n_parse_fail,
        "parse_failure_rate": (n_parse_fail / n_gens) if n_gens else 0.0,
        "execution_failure_count": n_exec_fail,
        "execution_failure_rate": (n_exec_fail / n_gens) if n_gens else 0.0,
        "total_wall_seconds": round(total_wall_seconds, 3),
        "completed_scenarios_per_minute": round(completed_per_min, 3),
        "attempted_scenarios_per_minute": round(attempted_per_min, 3),
        "first_call_load_ms": round(load_times[0], 2) if load_times else 0.0,
        "max_load_ms": round(max(load_times), 2) if load_times else 0.0,
        "mean_load_ms": round(float(np.mean(load_times)), 2) if load_times else 0.0,
        "mean_generation_ms": round(float(np.mean(gen_times)), 2) if gen_times else 0.0,
        "p95_generation_ms": round(float(np.percentile(gen_times, 95)), 2) if gen_times else 0.0,
        "max_input_tokens": max(in_toks) if in_toks else 0,
        "mean_input_tokens": round(float(np.mean(in_toks)), 1) if in_toks else 0.0,
        "mean_output_tokens": round(float(np.mean(out_toks)), 1) if out_toks else 0.0,
    }


def run_factorial_pilot_dry_run(
    run_id: str,
    model_id: str = "mock/deterministic",
    scenarios: list[Scenario] | None = None,
    generator_fn: CandidateGeneratorFn | None = None,
    policies: dict[EvidenceCondition, CalibratedAbstentionPolicy] | None = None,
    output_root: Path | None = None,
    run_type: RunType = RunType.DRY_RUN_FIXTURE,
    backend_id: str = "mock_local",
    provider: str = "local_mock",
    context_length: int = 4096,
    max_tokens: int = 512,
    notes: str | None = None,
    shared_workers: tuple[LocalInferenceBackend, LocalInferenceBackend] | None = None,
    phone_eligible: set[str] | None = None,
) -> dict[str, Any]:
    """Run the factorial pilot over `scenarios` (default 25 dev cases: 5/regime)."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    ensure_unique_run_id(run_id, root)

    if scenarios is None:
        from aegis.dataset_gen import load_split_jsonl

        dev_all = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")
        pilot_scenarios = select_stratified_dev_pilot(
            dev_all, per_regime=int(cfg["pilot"]["scenarios_per_regime"])
        )
    else:
        pilot_scenarios = scenarios

    splits_present = {s.split for s in pilot_scenarios}
    if SplitName.HELD_OUT in splits_present and cfg["governance"]["require_freeze_for_held_out"]:
        freeze_status = verify_freeze_manifest(repo_root=root)
        if not freeze_status["valid"]:
            raise RuntimeError(f"Refusing held_out run prior to freeze: {freeze_status}")

    gen_fn = generator_fn or default_mock_candidate_generator
    active_policies = policies or mock_calibration_fixture_policies()
    cal_sources = {p.calibration_source for p in active_policies.values()}
    cal_source_label = ", ".join(sorted(cal_sources))

    inf_meta = InferenceMetadata(
        model_id=model_id,
        provider=provider,
        backend_id=backend_id,
        context_length=context_length,
        temperature=0.0,
        seed=int(cfg["splits"]["seed"]),
        max_tokens=max_tokens,
        calibration_source=cal_source_label,
    )

    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    worker_details: dict[str, dict[str, Any]] = {}
    backend_metadata: dict[str, InferenceMetadata] = {}
    phone_attempts_replaced: list[CandidateGeneration] = []
    t_run_start = time.perf_counter()
    try:
        if shared_workers is None:
            for scn in pilot_scenarios:
                for ev_cond in EvidenceCondition:
                    candidates[scn.scenario_id, ev_cond] = generate_candidate(
                        scn, ev_cond, gen_fn, run_id, backend_id, model_id
                    )
        else:
            mac, phone = shared_workers
            eligible = phone_eligible or set()
            phone_first = next(s for s in pilot_scenarios if s.scenario_id in eligible)
            remaining = [s for s in pilot_scenarios if s != phone_first]
            mac_first = remaining.pop(0)
            assignment_lock = Lock()

            def claim(worker_id: str) -> Scenario | None:
                with assignment_lock:
                    if worker_id == mac.backend_id:
                        return remaining.pop(0) if remaining else None
                    # Leave the last few scenarios to the Mac to limit a slow phone tail.
                    if len(remaining) > 2:
                        for index in range(len(remaining) - 1, -1, -1):
                            if remaining[index].scenario_id in eligible:
                                return remaining.pop(index)
                    return None

            for worker in shared_workers:
                backend_metadata[worker.backend_id] = inf_meta.model_copy(update={
                    "backend_id": worker.backend_id,
                    "model_id": worker.model_id,
                    "provider": worker.provider,
                    "context_length": worker.context_length,
                })
            with ThreadPoolExecutor(max_workers=2) as pool:
                pending = [
                    pool.submit(
                        _generate_worker_shard, first, claim, worker,
                        run_id, max_tokens, inf_meta.seed,
                    )
                    for first, worker in zip((mac_first, phone_first), shared_workers, strict=True)
                ]
                for future in as_completed(pending):
                    worker_id, shard, telemetry = future.result()
                    candidates.update(shard)
                    worker_details[worker_id] = telemetry

            recovery = []
            for scenario in pilot_scenarios:
                pair = [
                    candidates[scenario.scenario_id, condition] for condition in EvidenceCondition
                ]
                if pair[0].backend_id == phone.backend_id and any(
                    candidate.execution_status != ExecutionStatus.OK
                    or candidate.parse_status != ParseStatus.OK
                    for candidate in pair
                ):
                    recovery.append(scenario)
                    phone_attempts_replaced.extend(pair)
            if recovery:
                recoveries = iter(recovery)
                _, replacements, telemetry = _generate_worker_shard(
                    next(recoveries), lambda _: next(recoveries, None), mac,
                    f"{run_id}:mac_recovery", max_tokens, inf_meta.seed,
                )
                candidates.update(replacements)
                worker_details[mac.backend_id]["recovery"] = telemetry

        total_wall_seconds = time.perf_counter() - t_run_start

        condition_records = derive_condition_records_from_candidates(
            scenarios=pilot_scenarios,
            candidates=candidates,
            policies=active_policies,
            run_id=run_id,
            inference_metadata=inf_meta,
            utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
            catastrophic_conf_threshold=float(cfg["scoring"]["catastrophic_confidence_threshold"]),
            backend_metadata=backend_metadata,
        )
    except Exception as exc:
        partial = [
            ScenarioEvaluationRecord(
                run_id=run_id,
                architecture_id=ArchitectureId.A0_BASELINE_DIRECT,
                evidence_condition=c.evidence_condition,
                candidate_id=c.candidate_id,
                backend_id=c.backend_id,
                scenario_id=c.scenario_id,
                scenario_family_id="unknown",
                split=SplitName.DEV,
                degradation_regime=DegradationRegime.CLEAN_COMPLETE,
                task_category=pilot_scenarios[0].task_category,
                inference_metadata=inf_meta,
                candidate_response=c.candidate_response,
                agent_response=c.candidate_response,
                final_response=c.candidate_response,
                score=score_scenario_response(pilot_scenarios[0], c.candidate_response),
                raw_model_output=c.raw_model_output,
            )
            for c in candidates.values()
        ]
        persist_failed_run(
            run_id=run_id,
            architecture_id=None,
            split=SplitName.DEV,
            inf_meta=inf_meta,
            error_message=f"{type(exc).__name__}: {exc}",
            partial_records=partial,
            output_root=root,
        )
        raise

    scn_map = {s.scenario_id: s for s in pilot_scenarios}
    by_arch: dict[str, list[ScenarioEvaluationRecord]] = {a.value: [] for a in ArchitectureId}
    for rec in condition_records:
        by_arch[rec.architecture_id.value].append(rec)

    summaries = {
        arch_name: summarize_evaluation_records(recs, scn_map)
        for arch_name, recs in by_arch.items()
    }
    shared_cov_a3_vs_a2 = (
        compare_selective_risk_shared_coverage(
            by_arch[ArchitectureId.A3_AEGIS_FULL.value],
            by_arch[ArchitectureId.A2_PROVENANCE_RECONCILED.value],
            scn_map,
        ) if shared_workers is None else None
    )
    worker_telemetry = compute_worker_telemetry(pilot_scenarios, candidates, total_wall_seconds)

    total_in = sum(c.input_tokens for c in candidates.values())
    total_out = sum(c.output_tokens for c in candidates.values())

    manifest = RunManifest(
        run_id=run_id,
        run_type=run_type,
        architecture_id=None,
        architectures_included=list(ArchitectureId),
        backend_ids_used=worker_telemetry["backend_ids"],
        split=SplitName.DEV,
        inference_metadata=inf_meta,
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        is_confirmatory=False,
        num_scenarios=len(condition_records),
        num_independent_scenarios=len(pilot_scenarios),
        num_model_generations=len(candidates),
        num_condition_records=len(condition_records),
        calibration_source=cal_source_label,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        estimated_cost_usd=0.0,
        notes=notes
        or (
            "Development pilot run verifying candidate reuse, backend tracking, "
            "scoring denominators, and gate application."
        ),
    )

    run_dir = root / cfg["governance"]["raw_logs_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in condition_records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    summary_payload = {
        "run_id": run_id,
        "run_type": run_type.value,
        "run_dir": str(run_dir),
        "independent_scenarios": len(pilot_scenarios),
        "model_generations": len(candidates),
        "condition_records": len(condition_records),
        "calibration_source": cal_source_label,
        "worker_telemetry": worker_telemetry,
        "architecture_summaries": summaries if shared_workers is None else None,
        "shared_coverage_a3_vs_a2": shared_cov_a3_vs_a2,
    }
    if shared_workers is not None:
        summary_payload["workers"] = worker_details
        summary_payload["generation_attempts"] = len(candidates) + len(phone_attempts_replaced)
        summary_payload["scenario_assignments"] = {
            scn.scenario_id: candidates[scn.scenario_id, EvidenceCondition.FLAT].backend_id
            for scn in pilot_scenarios
        }
        if phone_attempts_replaced:
            original_path = run_dir / "replaced_phone_attempts.jsonl"
            with original_path.open("w", encoding="utf-8") as fh:
                for candidate in phone_attempts_replaced:
                    attempt = asdict(candidate)
                    attempt["candidate_response"] = candidate.candidate_response.model_dump(
                        mode="json"
                    )
                    fh.write(json.dumps(attempt) + "\n")
            summary_payload["replaced_phone_attempts"] = str(original_path)
    (run_dir / "pilot_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


def _generate_worker_shard(
    first: Scenario,
    claim: Callable[[str], Scenario | None],
    backend: LocalInferenceBackend,
    run_id: str,
    max_tokens: int,
    seed: int | None,
) -> tuple[str, dict[tuple[str, EvidenceCondition], CandidateGeneration], dict[str, Any]]:
    def generate(
        _scenario: Scenario, _condition: EvidenceCondition, prompt: str
    ) -> BackendGenerationResult:
        return backend.generate(prompt, max_tokens=max_tokens, temperature=0.0, seed=seed)

    start = time.perf_counter()
    scenarios: list[Scenario] = []
    candidates: dict[tuple[str, EvidenceCondition], CandidateGeneration] = {}
    scenario: Scenario | None = first
    while scenario is not None:
        scenarios.append(scenario)
        for condition in EvidenceCondition:
            candidates[scenario.scenario_id, condition] = generate_candidate(
                scenario, condition, generate, run_id, backend.backend_id, backend.model_id
            )
        scenario = claim(backend.backend_id)
    telemetry = compute_worker_telemetry(scenarios, candidates, time.perf_counter() - start)
    return backend.backend_id, candidates, telemetry


def run_shared_local_pilot(
    mac: LocalInferenceBackend,
    phone: LocalInferenceBackend,
    count_phone_tokens: Callable[[str], int],
    run_id: str,
    per_regime: int = 5,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run disjoint development scenarios on Mac and phone concurrently."""
    from aegis.dataset_gen import load_split_jsonl

    root = output_root or find_repo_root()
    ensure_unique_run_id(run_id, root)
    selected = select_stratified_dev_pilot(
        load_split_jsonl(root / "data" / "splits" / "dev.jsonl"), per_regime=per_regime
    )
    max_tokens = 512
    # Reserve space for the chat template in addition to the response budget.
    prompt_budget = phone.context_length - max_tokens - 64
    eligible = {
        scenario.scenario_id for scenario in selected if all(
            count_phone_tokens(format_evidence_prompt(scenario, condition)) <= prompt_budget
            for condition in EvidenceCondition
        )
    }
    if not eligible:
        raise ValueError("No scenario pair fits the phone context with the output reserve.")

    return run_factorial_pilot_dry_run(
        run_id=run_id,
        model_id="multiple_local_models",
        scenarios=selected,
        output_root=root,
        run_type=RunType.EMPIRICAL_MODEL,
        backend_id="shared_local",
        provider="local_workers",
        context_length=mac.context_length,
        max_tokens=max_tokens,
        shared_workers=(mac, phone),
        phone_eligible=eligible,
        notes="Shared development throughput run with per-worker provenance and fixture gates.",
    )


def run_local_backend_benchmark(
    backend: LocalInferenceBackend,
    run_id: str,
    scenarios: list[Scenario] | None = None,
    per_regime: int = 5,
    max_tokens: int = 512,
    temperature: float = 0.0,
    seed: int = 20261208,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Execute a single-backend local model run on development prompts."""
    root = output_root or find_repo_root()
    if scenarios is None:
        from aegis.dataset_gen import load_split_jsonl

        dev_all = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")
        selected = select_stratified_dev_pilot(dev_all, per_regime=per_regime)
    else:
        selected = scenarios

    def _gen(
        _scn: Scenario, _cond: EvidenceCondition, prompt: str
    ) -> BackendGenerationResult:
        return backend.generate(
            prompt, max_tokens=max_tokens, temperature=temperature, seed=seed
        )

    return run_factorial_pilot_dry_run(
        run_id=run_id,
        model_id=backend.model_id,
        scenarios=selected,
        generator_fn=_gen,
        policies=mock_calibration_fixture_policies(),
        output_root=root,
        run_type=RunType.EMPIRICAL_MODEL,
        backend_id=backend.backend_id,
        provider=backend.provider,
        context_length=backend.context_length,
        max_tokens=max_tokens,
        notes=(
            f"Local empirical candidate generation on backend={backend.backend_id} "
            f"(model={backend.model_id}, ctx={backend.context_length}); gated conditions "
            "use mock_fixture_not_calibrated until calibration split fitting is run."
        ),
    )


def compare_backend_worker_runs(run_dir_a: Path, run_dir_b: Path) -> dict[str, Any]:
    """Compare throughput (completed scenarios/min) and output validity of two worker runs."""
    out: dict[str, Any] = {}
    for label, rdir in [("worker_a", run_dir_a), ("worker_b", run_dir_b)]:
        manifest, _ = load_verified_run(rdir)
        summary_path = rdir / "pilot_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing pilot_summary.json in {rdir}")
        ps = json.loads(summary_path.read_text(encoding="utf-8"))
        wt = ps["worker_telemetry"]
        out[label] = {
            "run_id": manifest.run_id,
            "backend_ids": wt["backend_ids"],
            "model_ids": wt["model_ids"],
            "context_length": manifest.inference_metadata.context_length,
            "total_scenarios": wt["total_scenarios"],
            "completed_scenarios": wt["completed_scenarios"],
            "completed_scenarios_per_minute": wt["completed_scenarios_per_minute"],
            "output_validity_rate": wt["output_validity_rate"],
            "parse_failure_count": wt["parse_failure_count"],
            "execution_failure_count": wt["execution_failure_count"],
            "first_call_load_ms": wt["first_call_load_ms"],
            "mean_generation_ms": wt["mean_generation_ms"],
            "p95_generation_ms": wt["p95_generation_ms"],
        }
    return out
