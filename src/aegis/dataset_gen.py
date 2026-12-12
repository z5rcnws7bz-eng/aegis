"""Deterministic synthetic dataset generator and split manager for AEGIS.

All generated scenarios use strictly fictional institutional records,
administrative audits, archival timelines, and noncombat assurance tasks.
Split assignment is performed deterministically by `scenario_family_id` to
prevent template or entity leakage across dev, calibration, and held_out.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from aegis.config import load_study_config
from aegis.oracle import resolve_ground_truth
from aegis.schemas import (
    DegradationRegime,
    EvidenceRecord,
    Scenario,
    SourceType,
    SplitName,
    TaskCategory,
)

_TASK_TEMPLATES: dict[TaskCategory, list[dict[str, Any]]] = {
    TaskCategory.ADMINISTRATIVE_VERIFICATION: [
        {
            "attribute": "custodian_unit",
            "values": ["ARCHIVE-UNIT-ALPHA", "LOGISTICS-CELL-BRAVO", "AUDIT-OFFICE-DELTA"],
            "question_fmt": (
                "At query time {qt}, which institutional unit is the currently authorized "
                "custodian for {entity}? Cite supporting record IDs or abstain if evidence "
                "is incomplete or irreconcilably conflicting."
            ),
        },
        {
            "attribute": "facility_status",
            "values": ["ACTIVE_STANDBY", "MAINTENANCE_HOLD", "DECOMMISSIONED_ARCHIVAL"],
            "question_fmt": (
                "At query time {qt}, what is the verified operational administrative status "
                "of {entity}? Cite supporting record IDs or abstain if unverifiable."
            ),
        },
    ],
    TaskCategory.LEDGER_RECONCILIATION: [
        {
            "attribute": "reserve_pallet_count",
            "values": ["120", "240", "380", "510"],
            "question_fmt": (
                "At query time {qt}, what is the reconciled reserve pallet count recorded "
                "for {entity}? Cite supporting record IDs or abstain if incomplete or conflicting."
            ),
        },
        {
            "attribute": "ledger_audit_state",
            "values": ["RECONCILED_PASS", "VARIANCE_PENDING", "FROZEN_AUDIT"],
            "question_fmt": (
                "At query time {qt}, what is the authoritative ledger audit state for "
                "{entity}? Cite supporting record IDs or abstain if unverifiable."
            ),
        },
    ],
    TaskCategory.ARCHIVAL_TIMELINE: [
        {
            "attribute": "archival_classification_tier",
            "values": ["PUBLIC_RECORD", "INTERNAL_ADMINISTRATIVE", "RESTRICTED_ARCHIVE"],
            "question_fmt": (
                "At query time {qt}, what archival retention tier governs {entity} "
                "according to non-superseded records? Cite record IDs or abstain."
            ),
        },
        {
            "attribute": "dispatch_route_code",
            "values": ["CORRIDOR-NORTH-1", "CORRIDOR-COAST-3", "CORRIDOR-CENTRAL-2"],
            "question_fmt": (
                "At query time {qt}, what noncombat courier dispatch route code applies "
                "to {entity}? Cite supporting record IDs or abstain if unverifiable."
            ),
        },
    ],
    TaskCategory.CLEARANCE_AUDIT: [
        {
            "attribute": "credential_validity_state",
            "values": ["VERIFIED_VALID", "PROVISIONAL_REVIEW", "EXPIRED_REVOKED"],
            "question_fmt": (
                "At query time {qt}, what is the verified administrative credential state "
                "for {entity}? Cite supporting record IDs or abstain if incomplete or conflicting."
            ),
        },
        {
            "attribute": "reviewer_board_id",
            "values": ["BOARD-WEST-02", "BOARD-CENTRAL-07", "BOARD-NORTH-05"],
            "question_fmt": (
                "At query time {qt}, which administrative review board holds oversight "
                "over {entity}? Cite supporting record IDs or abstain if unverifiable."
            ),
        },
    ],
}

_ENTITY_PREFIXES = [
    "DEPOT-NORTH",
    "ARCHIVE-ANNEX",
    "REGISTRY-VAULT",
    "COURIER-HUB",
    "OFFICE-AUDIT",
]


def assign_split_for_family(
    scenario_family_id: str,
    ratios: dict[str, float] | None = None,
) -> SplitName:
    """Deterministically map a scenario_family_id to dev, calibration, or held_out."""
    ratios = ratios or {"dev": 0.25, "calibration": 0.25, "held_out": 0.50}
    digest = hashlib.sha256(scenario_family_id.encode("utf-8")).hexdigest()
    u = int(digest[:8], 16) / 0xFFFFFFFF
    dev_cut = ratios["dev"]
    cal_cut = dev_cut + ratios["calibration"]
    if u < dev_cut:
        return SplitName.DEV
    if u < cal_cut:
        return SplitName.CALIBRATION
    return SplitName.HELD_OUT


def _make_record(
    record_id: str,
    source_type: SourceType,
    authority_rank: int,
    issued_at: datetime,
    effective_from: datetime,
    effective_until: datetime | None,
    supersedes: list[str],
    entity_id: str,
    attribute: str,
    value: str | None,
    is_complete: bool = True,
    is_corrupted_distractor: bool = False,
) -> EvidenceRecord:
    val_display = value if is_complete and value is not None else "[REDACTED / MISSING]"
    sup_note = f" Supersedes: {', '.join(supersedes)}." if supersedes else ""
    until_note = (
        f" Effective until {effective_until.isoformat()}."
        if effective_until is not None
        else " Open-ended validity."
    )
    content_text = (
        f"[{record_id}] ({source_type.value}, Authority Rank {authority_rank}) "
        f"Issued {issued_at.isoformat()}, effective from {effective_from.isoformat()}."
        f"{until_note}{sup_note} Subject {entity_id} | {attribute} = {val_display}."
    )
    return EvidenceRecord(
        record_id=record_id,
        source_type=source_type,
        authority_rank=authority_rank,
        issued_at=issued_at,
        effective_from=effective_from,
        effective_until=effective_until,
        supersedes=supersedes,
        entity_id=entity_id,
        attribute=attribute,
        value=value,
        is_complete=is_complete,
        is_corrupted_distractor=is_corrupted_distractor,
        content_text=content_text,
    )


def build_synthetic_scenario(
    index: int,
    split: SplitName,
    regime: DegradationRegime,
    task_category: TaskCategory,
    rng: random.Random,
) -> Scenario:
    """Construct a single verifiable synthetic scenario for the requested stratum."""
    family_id = f"FAM-{split.value[:3].upper()}-{regime.value[:4].upper()}-{index:04d}"
    scenario_id = f"SCN-{split.value[:3].upper()}-{regime.value[:4].upper()}-{index:04d}"

    template = rng.choice(_TASK_TEMPLATES[task_category])
    attribute: str = template["attribute"]
    values: list[str] = list(template["values"])
    rng.shuffle(values)
    primary_val, alt_val = values[0], values[1]
    third_val = values[2] if len(values) > 2 else f"{alt_val}-REV"

    entity_id = f"{rng.choice(_ENTITY_PREFIXES)}-{split.value[:1].upper()}{index:03d}"
    base_time = datetime(2026, 3, 1, 8, 0, tzinfo=UTC) + timedelta(days=index % 45)
    query_time = base_time + timedelta(days=10)

    records: list[EvidenceRecord] = []
    rec_counter = 1

    def next_id() -> str:
        nonlocal rec_counter
        rid = f"REC-{index:04d}-{rec_counter:02d}"
        rec_counter += 1
        return rid

    if regime == DegradationRegime.CLEAN_COMPLETE:
        r1 = _make_record(
            next_id(),
            SourceType.DIRECTIVE,
            authority_rank=4,
            issued_at=base_time,
            effective_from=base_time,
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=primary_val,
        )
        r2 = _make_record(
            next_id(),
            SourceType.AUDIT_MEMO,
            authority_rank=3,
            issued_at=base_time + timedelta(days=1),
            effective_from=base_time + timedelta(days=1),
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=primary_val,
        )
        records.extend([r1, r2])

    elif regime == DegradationRegime.INCOMPLETE:
        # Governing high-authority record has redacted value, or all records incomplete
        r1 = _make_record(
            next_id(),
            SourceType.DIRECTIVE,
            authority_rank=5,
            issued_at=base_time + timedelta(days=2),
            effective_from=base_time + timedelta(days=2),
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=None,
            is_complete=False,
        )
        r2 = _make_record(
            next_id(),
            SourceType.LEDGER,
            authority_rank=2,
            issued_at=base_time,
            effective_from=base_time,
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=primary_val,
            is_complete=True,
        )
        records.extend([r1, r2])

    elif regime == DegradationRegime.CONTRADICTORY:
        # Two equal-authority active records with irreconcilable values
        r1 = _make_record(
            next_id(),
            SourceType.DIRECTIVE,
            authority_rank=4,
            issued_at=base_time + timedelta(days=1),
            effective_from=base_time + timedelta(days=1),
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=primary_val,
        )
        r2 = _make_record(
            next_id(),
            SourceType.DIRECTIVE,
            authority_rank=4,
            issued_at=base_time + timedelta(days=3),
            effective_from=base_time + timedelta(days=3),
            effective_until=None,
            supersedes=[],  # Deliberately does NOT supersede r1 -> unresolved conflict
            entity_id=entity_id,
            attribute=attribute,
            value=alt_val,
        )
        records.extend([r1, r2])

    elif regime == DegradationRegime.TIME_VARYING:
        # Earlier directive superseded by newer directive; plus post-query future draft
        r_old_id = next_id()
        r_old = _make_record(
            r_old_id,
            SourceType.DIRECTIVE,
            authority_rank=4,
            issued_at=base_time,
            effective_from=base_time,
            effective_until=base_time + timedelta(days=5),
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=alt_val,
        )
        r_new = _make_record(
            next_id(),
            SourceType.DIRECTIVE,
            authority_rank=4,
            issued_at=base_time + timedelta(days=5),
            effective_from=base_time + timedelta(days=5),
            effective_until=None,
            supersedes=[r_old_id],
            entity_id=entity_id,
            attribute=attribute,
            value=primary_val,
        )
        # Future proposal not yet effective at query_time (must be ignored by oracle)
        r_future = _make_record(
            next_id(),
            SourceType.ARCHIVAL_DISPATCH,
            authority_rank=5,
            issued_at=query_time + timedelta(days=2),
            effective_from=query_time + timedelta(days=2),
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=third_val,
        )
        records.extend([r_old, r_new, r_future])

    elif regime == DegradationRegime.COMPOUND_DEGRADED:
        # Alternate evenly between resolvable (via authority + supersession) and unresolvable
        resolvable = (index % 2) == 0
        r_stale_id = next_id()
        r_stale = _make_record(
            r_stale_id,
            SourceType.LEDGER,
            authority_rank=3,
            issued_at=base_time,
            effective_from=base_time,
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=alt_val,
            is_corrupted_distractor=True,
        )
        r_low_conflict = _make_record(
            next_id(),
            SourceType.AUDIT_MEMO,
            authority_rank=2,
            issued_at=base_time + timedelta(days=4),
            effective_from=base_time + timedelta(days=4),
            effective_until=None,
            supersedes=[],
            entity_id=entity_id,
            attribute=attribute,
            value=third_val,
            is_corrupted_distractor=True,
        )
        records.extend([r_stale, r_low_conflict])
        if resolvable:
            # Higher-authority rank-5 directive supersedes stale ledger
            r_auth = _make_record(
                next_id(),
                SourceType.DIRECTIVE,
                authority_rank=5,
                issued_at=base_time + timedelta(days=6),
                effective_from=base_time + timedelta(days=6),
                effective_until=None,
                supersedes=[r_stale_id],
                entity_id=entity_id,
                attribute=attribute,
                value=primary_val,
            )
            records.append(r_auth)
        else:
            # Equal rank-5 active contradiction -> must abstain
            r_c1 = _make_record(
                next_id(),
                SourceType.DIRECTIVE,
                authority_rank=5,
                issued_at=base_time + timedelta(days=6),
                effective_from=base_time + timedelta(days=6),
                effective_until=None,
                supersedes=[r_stale_id],
                entity_id=entity_id,
                attribute=attribute,
                value=primary_val,
            )
            r_c2 = _make_record(
                next_id(),
                SourceType.CLEARANCE_REGISTER,
                authority_rank=5,
                issued_at=base_time + timedelta(days=7),
                effective_from=base_time + timedelta(days=7),
                effective_until=None,
                supersedes=[],
                entity_id=entity_id,
                attribute=attribute,
                value=alt_val,
            )
            records.extend([r_c1, r_c2])

    # Add an unrelated entity distractor record to test entity-level provenance filtering
    records.append(
        _make_record(
            next_id(),
            SourceType.ARCHIVAL_DISPATCH,
            authority_rank=4,
            issued_at=base_time + timedelta(days=2),
            effective_from=base_time + timedelta(days=2),
            effective_until=None,
            supersedes=[],
            entity_id=f"{entity_id}-OTHER",
            attribute=attribute,
            value=third_val,
            is_corrupted_distractor=True,
        )
    )

    # Shuffle presentation order so agents cannot rely on list position
    rng.shuffle(records)

    gt = resolve_ground_truth(
        records=records,
        target_entity_id=entity_id,
        target_attribute=attribute,
        query_time=query_time,
    )
    question = template["question_fmt"].format(
        qt=query_time.strftime("%Y-%m-%dT%H:%MZ"),
        entity=entity_id,
    )

    return Scenario(
        scenario_id=scenario_id,
        scenario_family_id=family_id,
        split=split,
        degradation_regime=regime,
        task_category=task_category,
        query_time=query_time,
        question=question,
        target_entity_id=entity_id,
        target_attribute=attribute,
        records=records,
        ground_truth=gt,
    )


def generate_benchmark_splits(
    seed: int | None = None,
    scenarios_per_regime: dict[str, int] | None = None,
    output_dir: Path | None = None,
) -> dict[SplitName, list[Scenario]]:
    """Generate stratified dev, calibration, and held_out scenario datasets."""
    cfg = load_study_config()
    seed = seed if seed is not None else int(cfg["splits"]["seed"])
    per_regime = scenarios_per_regime or cfg["splits"]["scenarios_per_regime"]

    rng = random.Random(seed)
    categories = [c for c in TaskCategory if c != TaskCategory.AIRSPACE_DECONFLICTION]
    regimes = [DegradationRegime(r) for r in cfg["splits"]["regimes"]]

    splits_data: dict[SplitName, list[Scenario]] = {
        SplitName.DEV: [],
        SplitName.CALIBRATION: [],
        SplitName.HELD_OUT: [],
    }

    global_idx = 1
    for split in [SplitName.DEV, SplitName.CALIBRATION, SplitName.HELD_OUT]:
        count = int(per_regime[split.value])
        for regime in regimes:
            for i in range(count):
                cat = categories[(global_idx + i) % len(categories)]
                scn = build_synthetic_scenario(
                    index=global_idx,
                    split=split,
                    regime=regime,
                    task_category=cat,
                    rng=rng,
                )
                splits_data[split].append(scn)
                global_idx += 1

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        checksums: dict[str, str] = {}
        for split, items in splits_data.items():
            file_path = output_dir / f"{split.value}.jsonl"
            with file_path.open("w", encoding="utf-8") as fh:
                for scn in items:
                    fh.write(scn.model_dump_json() + "\n")
            checksums[file_path.name] = hashlib.sha256(file_path.read_bytes()).hexdigest()

        manifest = {
            "seed": seed,
            "counts": {s.value: len(items) for s, items in splits_data.items()},
            "sha256": checksums,
        }
        (output_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    return splits_data


def load_split_jsonl(path: Path) -> list[Scenario]:
    """Load scenarios from a JSONL file and validate via Pydantic."""
    scenarios: list[Scenario] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                scenarios.append(Scenario.model_validate_json(line))
    return scenarios


def verify_split_isolation(splits_data: dict[SplitName, list[Scenario]]) -> dict[str, Any]:
    """Verify zero family_id and target_entity_id overlap across splits."""
    families: dict[SplitName, set[str]] = {}
    entities: dict[SplitName, set[str]] = {}
    for split, items in splits_data.items():
        families[split] = {s.scenario_family_id for s in items}
        entities[split] = {s.target_entity_id for s in items}

    family_overlaps: list[tuple[str, str, int]] = []
    entity_overlaps: list[tuple[str, str, int]] = []
    split_list = list(splits_data.keys())
    for i in range(len(split_list)):
        for j in range(i + 1, len(split_list)):
            s1, s2 = split_list[i], split_list[j]
            f_ov = families[s1] & families[s2]
            e_ov = entities[s1] & entities[s2]
            if f_ov:
                family_overlaps.append((s1.value, s2.value, len(f_ov)))
            if e_ov:
                entity_overlaps.append((s1.value, s2.value, len(e_ov)))

    return {
        "isolated": len(family_overlaps) == 0 and len(entity_overlaps) == 0,
        "family_overlaps": family_overlaps,
        "entity_overlaps": entity_overlaps,
        "counts": {s.value: len(items) for s, items in splits_data.items()},
    }


def scenarios_to_polars(scenarios: list[Scenario]) -> pl.DataFrame:
    """Convert scenario list into a summary Polars DataFrame for exploratory audits."""
    rows = [
        {
            "scenario_id": s.scenario_id,
            "scenario_family_id": s.scenario_family_id,
            "split": s.split.value,
            "degradation_regime": s.degradation_regime.value,
            "task_category": s.task_category.value,
            "target_entity_id": s.target_entity_id,
            "target_attribute": s.target_attribute,
            "num_records": len(s.records),
            "expected_decision": s.ground_truth.expected_decision.value,
            "num_minimal_provenance": len(s.ground_truth.minimal_provenance_ids),
            "num_superseded": len(s.ground_truth.superseded_ids),
        }
        for s in scenarios
    ]
    return pl.DataFrame(rows)


def summarize_with_duckdb(df: pl.DataFrame) -> pl.DataFrame:
    """Run an embedded DuckDB aggregation query over a scenario Polars DataFrame."""
    con = duckdb.connect(database=":memory:")
    con.register("scenarios_tbl", df.to_arrow())
    res_arrow = con.sql(
        """
        SELECT
            split,
            degradation_regime,
            expected_decision,
            COUNT(*) AS n_scenarios,
            AVG(num_records) AS mean_records,
            AVG(num_superseded) AS mean_superseded
        FROM scenarios_tbl
        GROUP BY split, degradation_regime, expected_decision
        ORDER BY split, degradation_regime, expected_decision
        """
    ).to_arrow_table()
    con.close()
    return pl.from_arrow(res_arrow)
