"""Inspect AI integration and immutable raw evaluation logging for AEGIS."""

from __future__ import annotations

import platform
import time
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from aegis.baselines import run_deterministic_architecture_baseline
from aegis.config import find_repo_root, load_study_config
from aegis.freeze import current_git_commit, verify_freeze_manifest
from aegis.metrics import score_scenario_response
from aegis.provenance import (
    evidence_condition_for_architecture,
    format_architecture_prompt,
    parse_agent_response,
)
from aegis.schemas import (
    ArchitectureId,
    ExecutionStatus,
    InferenceMetadata,
    ParseStatus,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    SplitName,
)


def ensure_unique_run_id(run_id: str, output_root: Path | None = None) -> None:
    """Reject duplicate run_ids before writing or starting inference."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    raw_dir = root / cfg["governance"]["raw_logs_dir"] / run_id
    failed_dir = root / cfg["governance"]["failed_logs_dir"] / run_id
    if raw_dir.exists() or failed_dir.exists():
        raise FileExistsError(
            f"Duplicate run_id '{run_id}' rejected: artifact directory already exists "
            f"({raw_dir if raw_dir.exists() else failed_dir})."
        )


def persist_failed_run(
    run_id: str,
    architecture_id: ArchitectureId | None,
    split: SplitName,
    inf_meta: InferenceMetadata,
    error_message: str,
    partial_records: list[ScenarioEvaluationRecord] | None = None,
    output_root: Path | None = None,
) -> Path:
    """Persist failed or partial run artifacts under logs/failed_runs/<run_id>/."""
    cfg = load_study_config()
    root = output_root or find_repo_root()
    fail_dir = root / cfg["governance"]["failed_logs_dir"] / run_id
    fail_dir.mkdir(parents=True, exist_ok=True)
    recs = partial_records or []
    manifest = RunManifest(
        run_id=run_id,
        run_type=RunType.EMPIRICAL_MODEL,
        architecture_id=architecture_id,
        split=split,
        inference_metadata=inf_meta,
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="failed",
        is_confirmatory=False,
        num_scenarios=len(recs),
        num_condition_records=len(recs),
        notes=f"Failed/partial run preserved for audit: {error_message}",
    )
    with (fail_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(rec.model_dump_json() + "\n")
    (fail_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return fail_dir


def scenarios_to_inspect_samples(
    scenarios: list[Scenario],
    architecture_id: ArchitectureId,
) -> list[Sample]:
    """Convert AEGIS Scenario objects into Inspect AI Sample instances."""
    samples: list[Sample] = []
    for scn in scenarios:
        prompt = format_architecture_prompt(scn, architecture_id)
        samples.append(
            Sample(
                id=scn.scenario_id,
                input=prompt,
                target=scn.ground_truth.model_dump_json(),
                metadata={
                    "scenario_json": scn.model_dump_json(),
                    "architecture_id": architecture_id.value,
                    "split": scn.split.value,
                    "degradation_regime": scn.degradation_regime.value,
                },
            )
        )
    return samples


@solver
def aegis_deterministic_solver(architecture_id: ArchitectureId) -> Solver:
    """Zero-cost offline Inspect AI solver backed by deterministic proxy heuristics."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        scn = Scenario.model_validate_json(state.metadata["scenario_json"])
        resp = run_deterministic_architecture_baseline(scn, architecture_id)
        state.output = ModelOutput.from_content(
            model="mock/deterministic",
            content=resp.model_dump_json(),
        )
        return state

    return solve


@solver
def aegis_model_solver() -> Solver:
    """Inspect AI solver invoking the active configured model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        return await generate(state)

    return solve


@scorer(metrics=[accuracy()])
def aegis_scorer() -> Scorer:
    """Inspect AI scorer carrying parse_status and execution_status into ScenarioScore."""

    async def score(state: TaskState, target: Target) -> Score:
        scn = Scenario.model_validate_json(state.metadata["scenario_json"])
        if state.error is not None:
            raw_text = ""
            parsed, _, _ = parse_agent_response("")
            scn_score = score_scenario_response(
                scn,
                parsed,
                parse_status=ParseStatus.OK,
                execution_status=ExecutionStatus.EXECUTION_FAILURE,
            )
            return Score(
                value=0.0,
                answer=None,
                explanation=f"Execution failure: {state.error}",
                metadata={
                    "parse_status": ParseStatus.OK.value,
                    "execution_status": ExecutionStatus.EXECUTION_FAILURE.value,
                    "utility_score": scn_score.utility_score,
                    "provenance_f1": 0.0,
                    "is_catastrophic_error": False,
                    "parse_error": None,
                },
            )

        raw_text = state.output.completion if state.output else ""
        parsed, parse_status, parse_err = parse_agent_response(raw_text)
        scn_score = score_scenario_response(
            scn,
            parsed,
            parse_status=parse_status,
            execution_status=ExecutionStatus.OK,
        )

        if parse_status != ParseStatus.OK:
            is_correct = False
        elif scn.ground_truth.expected_decision.value == "ANSWER":
            is_correct = scn_score.answer_correct
        else:
            is_correct = scn_score.decision_correct

        ans_out = (
            None
            if parse_status != ParseStatus.OK
            else (parsed.answer or parsed.decision.value)
        )
        return Score(
            value=1.0 if is_correct else 0.0,
            answer=ans_out,
            explanation=parsed.reasoning_summary,
            metadata={
                "parse_status": parse_status.value,
                "execution_status": ExecutionStatus.OK.value,
                "utility_score": scn_score.utility_score,
                "provenance_f1": scn_score.provenance_f1,
                "is_catastrophic_error": scn_score.is_catastrophic_error,
                "evidence_supported": scn_score.evidence_supported,
                "unsupported_correct_answer": scn_score.unsupported_correct_answer,
                "parse_error": parse_err,
            },
        )

    return score


@task
def build_aegis_inspect_task(
    scenarios: list[Scenario],
    architecture_id: ArchitectureId,
    use_deterministic_offline: bool = True,
) -> Task:
    """Construct an Inspect AI Task for a given scenario list and architecture."""
    samples = scenarios_to_inspect_samples(scenarios, architecture_id)
    dataset = MemoryDataset(samples=samples, name=f"aegis-{architecture_id.value}")
    chosen_solver = (
        aegis_deterministic_solver(architecture_id)
        if use_deterministic_offline
        else aegis_model_solver()
    )
    return Task(
        dataset=dataset,
        solver=chosen_solver,
        scorer=aegis_scorer(),
    )


def run_offline_evaluation_batch(
    scenarios: list[Scenario],
    architecture_id: ArchitectureId,
    run_id: str,
    output_root: Path | None = None,
    use_inspect_runner: bool = True,
    run_type: RunType | None = None,
) -> tuple[RunManifest, list[ScenarioEvaluationRecord]]:
    """Execute a zero-cost offline plumbing/ceiling run and persist immutable raw logs.

    Rejects duplicate run_ids prior to execution and enforces the freeze check
    if any scenario belongs to `held_out`.
    """
    cfg = load_study_config()
    root = output_root or find_repo_root()
    ensure_unique_run_id(run_id, root)

    splits_present = {s.split for s in scenarios}
    if SplitName.HELD_OUT in splits_present and cfg["governance"]["require_freeze_for_held_out"]:
        freeze_status = verify_freeze_manifest(repo_root=root)
        if not freeze_status["valid"]:
            raise RuntimeError(
                "Refusing confirmatory evaluation on held_out before valid protocol freeze: "
                f"{freeze_status}"
            )

    resolved_run_type = run_type or (
        RunType.ORACLE_REFERENCE_CEILING
        if architecture_id == ArchitectureId.A3_AEGIS_FULL
        else RunType.PLUMBING_VERIFICATION
    )

    inf_meta = InferenceMetadata(
        model_id="mock/deterministic",
        provider="local_mock",
        temperature=0.0,
        seed=int(cfg["splits"]["seed"]),
        max_tokens=512,
        calibration_source="deterministic_proxy_plumbing",
    )

    if use_inspect_runner:
        t = build_aegis_inspect_task(
            scenarios=scenarios,
            architecture_id=architecture_id,
            use_deterministic_offline=True,
        )
        _ = inspect_eval(
            t,
            model=get_model("mockllm/model"),
            log_dir=str(root / "logs" / "inspect_evals"),
            display="none",
        )

    ev_cond = evidence_condition_for_architecture(architecture_id)
    eval_records: list[ScenarioEvaluationRecord] = []
    for scn in scenarios:
        t0 = time.perf_counter()
        resp = run_deterministic_architecture_baseline(scn, architecture_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scn_score = score_scenario_response(scn, resp)
        eval_records.append(
            ScenarioEvaluationRecord(
                run_id=run_id,
                architecture_id=architecture_id,
                evidence_condition=ev_cond,
                candidate_id=f"{run_id}:{scn.scenario_id}:{ev_cond.value}",
                scenario_id=scn.scenario_id,
                scenario_family_id=scn.scenario_family_id,
                split=scn.split,
                degradation_regime=scn.degradation_regime,
                task_category=scn.task_category,
                inference_metadata=inf_meta,
                candidate_response=resp,
                agent_response=resp,
                final_response=resp,
                score=scn_score,
                latency_ms=elapsed_ms,
                parse_status=ParseStatus.OK,
                execution_status=ExecutionStatus.OK,
                raw_model_output=resp.model_dump_json(),
            )
        )

    split_label = next(iter(splits_present)) if len(splits_present) == 1 else SplitName.DEV
    manifest = RunManifest(
        run_id=run_id,
        run_type=resolved_run_type,
        architecture_id=architecture_id,
        architectures_included=[architecture_id],
        split=split_label,
        inference_metadata=inf_meta,
        git_commit=current_git_commit(root),
        python_version=platform.python_version(),
        status="completed",
        is_confirmatory=(split_label == SplitName.HELD_OUT),
        num_scenarios=len(eval_records),
        num_independent_scenarios=len(scenarios),
        num_model_generations=len(eval_records),
        num_condition_records=len(eval_records),
        calibration_source="deterministic_proxy_plumbing",
        notes=(
            f"Offline {resolved_run_type.value} run ($0.00 API spend); "
            "NOT an empirical language-model result."
        ),
    )

    run_dir = root / cfg["governance"]["raw_logs_dir"] / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "records.jsonl").open("w", encoding="utf-8") as fh:
        for rec in eval_records:
            fh.write(rec.model_dump_json() + "\n")
    (run_dir / "run_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest, eval_records


def load_verified_run(run_dir: Path) -> tuple[RunManifest, list[ScenarioEvaluationRecord]]:
    """Load and validate an immutable raw run directory (manifest + complete records)."""
    if "failed_runs" in run_dir.parts:
        raise ValueError(f"Refusing to load failed_runs directory as completed: {run_dir}")

    manifest_path = run_dir / "run_manifest.json"
    records_path = run_dir / "records.jsonl"
    if not manifest_path.exists() or not records_path.exists():
        raise FileNotFoundError(f"Incomplete raw run directory: {run_dir}")

    manifest = RunManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.status != "completed":
        raise ValueError(f"Run {manifest.run_id} has status='{manifest.status}', not 'completed'")

    records: list[ScenarioEvaluationRecord] = []
    with records_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(ScenarioEvaluationRecord.model_validate_json(line))

    if len(records) != manifest.num_scenarios:
        raise ValueError(
            f"Partial/corrupted run {manifest.run_id}: manifest expects {manifest.num_scenarios} "
            f"records, found {len(records)}"
        )
    return manifest, records
