"""Tests for Pydantic schemas, metadata stripping, and deterministic oracle."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from aegis.oracle import normalize_value, resolve_ground_truth
from aegis.schemas import (
    DegradationRegime,
    EvidenceRecord,
    ExpectedDecision,
    Scenario,
    SourceType,
    SplitName,
    TaskCategory,
    strip_oracle_metadata,
)


def _rec(
    rid: str,
    *,
    rank: int = 4,
    issued_offset_days: int = 0,
    effective_offset_days: int = 0,
    until_offset_days: int | None = None,
    supersedes: list[str] | None = None,
    entity_id: str = "DEPOT-01",
    attribute: str = "custodian_unit",
    value: str | None = "UNIT-A",
    is_complete: bool = True,
    is_corrupted_distractor: bool = False,
) -> EvidenceRecord:
    base = datetime(2026, 3, 1, 8, 0, tzinfo=UTC)
    return EvidenceRecord(
        record_id=rid,
        source_type=SourceType.DIRECTIVE,
        authority_rank=rank,
        issued_at=base + timedelta(days=issued_offset_days),
        effective_from=base + timedelta(days=effective_offset_days),
        effective_until=(base + timedelta(days=until_offset_days))
        if until_offset_days is not None
        else None,
        supersedes=supersedes or [],
        entity_id=entity_id,
        attribute=attribute,
        value=value,
        is_complete=is_complete,
        is_corrupted_distractor=is_corrupted_distractor,
        content_text=f"Record {rid} statement for {entity_id}.",
    )


def test_oracle_clean_and_supersession() -> None:
    qt = datetime(2026, 3, 15, 8, 0, tzinfo=UTC)
    r1 = _rec("REC-01", rank=4, issued_offset_days=1, effective_offset_days=1, value="UNIT-OLD")
    r2 = _rec(
        "REC-02",
        rank=4,
        issued_offset_days=5,
        effective_offset_days=5,
        supersedes=["REC-01"],
        value="UNIT-NEW",
    )
    r_future = _rec(
        "REC-03",
        rank=5,
        issued_offset_days=20,
        effective_offset_days=20,
        value="UNIT-FUTURE",
    )
    gt = resolve_ground_truth([r1, r2, r_future], "DEPOT-01", "custodian_unit", qt)
    assert gt.expected_decision == ExpectedDecision.ANSWER
    assert gt.expected_answer == "UNIT-NEW"
    assert gt.minimal_provenance_ids == ["REC-02"]
    assert set(gt.superseded_ids) == {"REC-01", "REC-03"}


def test_oracle_abstain_on_incomplete_governing_record() -> None:
    qt = datetime(2026, 3, 15, 8, 0, tzinfo=UTC)
    r_low = _rec("REC-01", rank=2, value="UNIT-A")
    r_high_redacted = _rec("REC-02", rank=5, value=None, is_complete=False)
    gt = resolve_ground_truth([r_low, r_high_redacted], "DEPOT-01", "custodian_unit", qt)
    assert gt.expected_decision == ExpectedDecision.ABSTAIN_INSUFFICIENT
    assert gt.expected_answer is None
    assert gt.minimal_provenance_ids == ["REC-02"]


def test_oracle_abstain_on_equal_authority_conflict() -> None:
    qt = datetime(2026, 3, 15, 8, 0, tzinfo=UTC)
    r1 = _rec("REC-01", rank=4, value="UNIT-A")
    r2 = _rec("REC-02", rank=4, value="UNIT-B")
    gt = resolve_ground_truth([r1, r2], "DEPOT-01", "custodian_unit", qt)
    assert gt.expected_decision == ExpectedDecision.ABSTAIN_CONFLICT
    assert gt.conflict_ids == ["REC-01", "REC-02"]


def test_strip_oracle_metadata_removes_leakage_fields() -> None:
    qt = datetime(2026, 3, 15, 8, 0, tzinfo=UTC)
    r1 = _rec("REC-01", is_corrupted_distractor=True, value="UNIT-A")
    gt = resolve_ground_truth([r1], "DEPOT-01", "custodian_unit", qt)
    scn = Scenario(
        scenario_id="SCN-001",
        scenario_family_id="FAM-001",
        split=SplitName.DEV,
        degradation_regime=DegradationRegime.CLEAN_COMPLETE,
        task_category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        query_time=qt,
        question="Verify the custodian unit at query time for DEPOT-01.",
        target_entity_id="DEPOT-01",
        target_attribute="custodian_unit",
        records=[r1],
        ground_truth=gt,
    )
    payload = strip_oracle_metadata(scn)
    assert "ground_truth" not in payload
    assert "is_corrupted_distractor" not in payload["records"][0]


def test_normalize_value_and_temporal_validation() -> None:
    assert normalize_value("  UNIT - A ") == "unit - a"
    with pytest.raises(ValueError):
        _rec("REC-BAD", effective_offset_days=10, until_offset_days=5)
