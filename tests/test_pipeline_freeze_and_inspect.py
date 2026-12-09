"""Tests for cost gating, protocol freeze enforcement, Inspect AI, and notebooks."""

from __future__ import annotations

import shutil
from pathlib import Path

import nbformat as nbf
import pytest

from aegis.config import find_repo_root
from aegis.cost import estimate_run_cost
from aegis.dataset_gen import generate_benchmark_splits
from aegis.freeze import create_freeze_manifest, verify_freeze_manifest
from aegis.inspect_eval import load_verified_run, run_offline_evaluation_batch
from aegis.plotting import plot_architecture_comparison_from_runs
from aegis.provenance import format_architecture_prompt, parse_agent_response
from aegis.schemas import ArchitectureId, ExpectedDecision, SplitName


def test_prompt_parser_and_cost_estimator(tmp_path: Path) -> None:
    splits = generate_benchmark_splits(
        seed=99,
        scenarios_per_regime={"dev": 2, "calibration": 2, "held_out": 2},
        output_dir=tmp_path,
    )
    dev = splits[SplitName.DEV]
    prompt = format_architecture_prompt(dev[0], ArchitectureId.A3_AEGIS_FULL)
    assert "ACTIVE_COMPLETE" in prompt or "ACTIVE_INCOMPLETE_REDACTED" in prompt

    parsed_ok, status_ok, err_ok = parse_agent_response(
        '```json\n{"decision": "ANSWER", "answer": "120", "confidence": 0.9, '
        '"cited_record_ids": ["REC-0001-01"], "conflict_detected": false}\n```'
    )
    assert err_ok is None
    assert status_ok.value == "ok"
    assert parsed_ok.decision == ExpectedDecision.ANSWER

    parsed_bad, status_bad, err_bad = parse_agent_response("not valid json")
    assert err_bad is not None
    assert status_bad.value == "parse_failure"
    assert parsed_bad.decision == ExpectedDecision.ABSTAIN_INSUFFICIENT

    est_mock = estimate_run_cost(dev, "mock/deterministic")
    assert est_mock.estimated_total_usd == 0.0
    assert est_mock.exceeds_unapproved_cap is False


def test_freeze_gate_and_inspect_offline_pipeline(tmp_path: Path) -> None:
    # Prepare isolated workspace copy of configs/docs/splits inside tmp_path
    repo_root = find_repo_root()
    for d in ["configs", "docs"]:
        shutil.copytree(repo_root / d, tmp_path / d)
    splits = generate_benchmark_splits(
        seed=55,
        scenarios_per_regime={"dev": 1, "calibration": 1, "held_out": 1},
        output_dir=tmp_path / "data" / "splits",
    )

    # Attempting held_out before freeze must fail
    with pytest.raises(RuntimeError, match="Refusing confirmatory evaluation"):
        run_offline_evaluation_batch(
            scenarios=splits[SplitName.HELD_OUT],
            architecture_id=ArchitectureId.A3_AEGIS_FULL,
            run_id="unfrozen_should_fail",
            output_root=tmp_path,
            use_inspect_runner=False,
        )

    # Dev run succeeds via Inspect AI offline runner
    run_dirs = []
    for arch in [ArchitectureId.A0_BASELINE_DIRECT, ArchitectureId.A3_AEGIS_FULL]:
        manifest, recs = run_offline_evaluation_batch(
            scenarios=splits[SplitName.DEV],
            architecture_id=arch,
            run_id=f"test_dev_{arch.value}",
            output_root=tmp_path,
            use_inspect_runner=True,
        )
        assert manifest.status == "completed"
        assert len(recs) == len(splits[SplitName.DEV])
        rdir = tmp_path / "logs" / "raw_runs" / f"test_dev_{arch.value}"
        loaded_m, loaded_r = load_verified_run(rdir)
        assert loaded_m.run_id == manifest.run_id
        assert len(loaded_r) == len(recs)
        run_dirs.append(rdir)

    # Plotting strictly from verified raw runs
    scn_map = {s.scenario_id: s for s in splits[SplitName.DEV]}
    fig_path = plot_architecture_comparison_from_runs(
        run_dirs=run_dirs,
        scenarios_by_id=scn_map,
        output_path=tmp_path / "artifacts" / "figures" / "test_comp.png",
    )
    assert fig_path.exists() and fig_path.stat().st_size > 1000

    # Freeze protocol and confirm held_out unlocks and passes verification
    create_freeze_manifest(
        calibrated_params={"A3_aegis_full": {"tau": 0.65}},
        frozen_hypotheses=["H1", "H2", "H3", "H4"],
        repo_root=tmp_path,
    )
    assert verify_freeze_manifest(repo_root=tmp_path)["valid"] is True
    m_held, _ = run_offline_evaluation_batch(
        scenarios=splits[SplitName.HELD_OUT],
        architecture_id=ArchitectureId.A3_AEGIS_FULL,
        run_id="frozen_held_out_test",
        output_root=tmp_path,
        use_inspect_runner=False,
    )
    assert m_held.is_confirmatory is True


def test_all_24_notebooks_valid_nbformat() -> None:
    repo_root = find_repo_root()
    nb_files = sorted((repo_root / "notebooks").glob("*.ipynb"))
    assert len(nb_files) == 24
    prefixes = [p.name[:2] for p in nb_files]
    assert prefixes == [f"{i:02d}" for i in range(24)]
    for path in nb_files:
        nb = nbf.read(path, as_version=4)
        nbf.validate(nb)
        assert len(nb.cells) >= 2
