"""Tests for synthetic dataset generation, split isolation, and DuckDB/Polars audits."""

from __future__ import annotations

from pathlib import Path

from aegis.dataset_gen import (
    assign_split_for_family,
    generate_benchmark_splits,
    load_split_jsonl,
    scenarios_to_polars,
    summarize_with_duckdb,
    verify_split_isolation,
)
from aegis.oracle import resolve_ground_truth
from aegis.schemas import SplitName


def test_deterministic_split_assignment() -> None:
    s1 = assign_split_for_family("FAM-XYZ-001")
    s2 = assign_split_for_family("FAM-XYZ-001")
    assert s1 == s2


def test_generate_and_verify_splits(tmp_path: Path) -> None:
    splits = generate_benchmark_splits(
        seed=12345,
        scenarios_per_regime={"dev": 4, "calibration": 4, "held_out": 6},
        output_dir=tmp_path,
    )
    isolation = verify_split_isolation(splits)
    assert isolation["isolated"] is True
    assert isolation["counts"] == {"dev": 20, "calibration": 20, "held_out": 30}
    assert (tmp_path / "dataset_manifest.json").exists()

    dev_loaded = load_split_jsonl(tmp_path / "dev.jsonl")
    assert len(dev_loaded) == 20
    # Independently re-verify oracle determinism on every generated scenario
    for scn in dev_loaded:
        recomputed = resolve_ground_truth(
            scn.records, scn.target_entity_id, scn.target_attribute, scn.query_time
        )
        assert recomputed == scn.ground_truth

    df = scenarios_to_polars(dev_loaded)
    assert df.height == 20
    summary = summarize_with_duckdb(df)
    assert summary["n_scenarios"].sum() == 20
    assert {s for s in splits} == {SplitName.DEV, SplitName.CALIBRATION, SplitName.HELD_OUT}
