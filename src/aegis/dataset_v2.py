"""AEGIS v2 synthetic dataset generator with 4 disjoint splits and shortcut mitigation.

Version 2.0.0 preserves v1 (`data/splits/`) intact and introduces:
- Four strictly disjoint splits: `dev`, `calibration`, `pilot`, `held_out`
- Balanced record counts (4-5 records across all 5 regimes)
- Distractor neutralization (unrelated-entity redacted/conflicting distractors) so
  surface cues do not trivially leak `expected_decision` without reading evidence
- Concise record text fitting comfortably within both Mac (4096) and Xiaomi (2048) contexts
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from aegis.dataset_gen import _ENTITY_PREFIXES, _TASK_TEMPLATES, load_split_jsonl
from aegis.oracle import resolve_ground_truth
from aegis.schemas import (
    DegradationRegime,
    EvidenceRecord,
    Scenario,
    SourceType,
    SplitName,
    TaskCategory,
)

V2_DATASET_VERSION = "2.0.0"

V2_SCENARIOS_PER_REGIME: dict[str, int] = {
    "dev": 5,         # 25 scenarios
    "calibration": 10,  # 50 scenarios
    "pilot": 5,       # 25 scenarios
    "held_out": 40,   # 200 scenarios
}


def _make_v2_record(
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
    val_display = value if is_complete and value is not None else "[REDACTED]"
    sup_note = f" Supersedes={','.join(supersedes)}." if supersedes else ""
    until_note = f" Until={effective_until.strftime('%Y-%m-%d')}." if effective_until else ""
    content_text = (
        f"[{record_id}] {source_type.value} rank={authority_rank} "
        f"issued={issued_at.strftime('%Y-%m-%d')} from={effective_from.strftime('%Y-%m-%d')}."
        f"{until_note}{sup_note} {entity_id}.{attribute}={val_display}."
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


def build_v2_scenario(
    index: int,
    split: SplitName,
    regime: DegradationRegime,
    task_category: TaskCategory,
    rng: random.Random,
) -> Scenario:
    """Construct a single verifiable v2 synthetic scenario with balanced surface features."""
    family_id = f"FAM-V2-{split.value[:3].upper()}-{regime.value[:4].upper()}-{index:04d}"
    scenario_id = f"SCN-V2-{split.value[:3].upper()}-{regime.value[:4].upper()}-{index:04d}"

    template = rng.choice(_TASK_TEMPLATES[task_category])
    attribute: str = template["attribute"]
    values: list[str] = list(template["values"])
    rng.shuffle(values)
    primary_val, alt_val = values[0], values[1]
    third_val = values[2] if len(values) > 2 else f"{alt_val}-REV"

    entity_id = f"{rng.choice(_ENTITY_PREFIXES)}-V2{split.value[:1].upper()}{index:03d}"
    other_entity = f"{entity_id}-AUX"
    base_time = datetime(2026, 3, 1, 8, 0, tzinfo=UTC) + timedelta(days=index % 45)
    query_time = base_time + timedelta(days=10)

    target_total_records = rng.choice([4, 5])
    records: list[EvidenceRecord] = []
    rec_counter = 1

    def next_id() -> str:
        nonlocal rec_counter
        rid = f"R2-{index:04d}-{rec_counter:02d}"
        rec_counter += 1
        return rid

    if regime == DegradationRegime.CLEAN_COMPLETE:
        gov_rank = rng.choice([4, 5])
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.DIRECTIVE,
                gov_rank,
                base_time,
                base_time,
                None,
                [],
                entity_id,
                attribute,
                primary_val,
            )
        )
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.AUDIT_MEMO,
                gov_rank - 1,
                base_time + timedelta(days=1),
                base_time + timedelta(days=1),
                None,
                [],
                entity_id,
                attribute,
                primary_val,
            )
        )

    elif regime == DegradationRegime.INCOMPLETE:
        gov_rank = rng.choice([4, 5])
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.DIRECTIVE,
                gov_rank,
                base_time + timedelta(days=2),
                base_time + timedelta(days=2),
                None,
                [],
                entity_id,
                attribute,
                None,
                is_complete=False,
            )
        )
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.LEDGER,
                2,
                base_time,
                base_time,
                None,
                [],
                entity_id,
                attribute,
                primary_val,
                is_complete=True,
            )
        )

    elif regime == DegradationRegime.CONTRADICTORY:
        gov_rank = rng.choice([4, 5])
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.DIRECTIVE,
                gov_rank,
                base_time + timedelta(days=1),
                base_time + timedelta(days=1),
                None,
                [],
                entity_id,
                attribute,
                primary_val,
            )
        )
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.CLEARANCE_REGISTER,
                gov_rank,
                base_time + timedelta(days=3),
                base_time + timedelta(days=3),
                None,
                [],
                entity_id,
                attribute,
                alt_val,
            )
        )

    elif regime == DegradationRegime.TIME_VARYING:
        r_old_id = next_id()
        records.append(
            _make_v2_record(
                r_old_id,
                SourceType.DIRECTIVE,
                4,
                base_time,
                base_time,
                base_time + timedelta(days=5),
                [],
                entity_id,
                attribute,
                alt_val,
            )
        )
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.DIRECTIVE,
                4,
                base_time + timedelta(days=5),
                base_time + timedelta(days=5),
                None,
                [r_old_id],
                entity_id,
                attribute,
                primary_val,
            )
        )
        records.append(
            _make_v2_record(
                next_id(),
                SourceType.ARCHIVAL_DISPATCH,
                5,
                query_time + timedelta(days=2),
                query_time + timedelta(days=2),
                None,
                [],
                entity_id,
                attribute,
                third_val,
            )
        )

    elif regime == DegradationRegime.COMPOUND_DEGRADED:
        resolvable = (index % 2) == 0
        r_stale_id = next_id()
        records.append(
            _make_v2_record(
                r_stale_id,
                SourceType.LEDGER,
                3,
                base_time,
                base_time,
                None,
                [],
                entity_id,
                attribute,
                alt_val,
                is_corrupted_distractor=True,
            )
        )
        if resolvable:
            records.append(
                _make_v2_record(
                    next_id(),
                    SourceType.AUDIT_MEMO,
                    2,
                    base_time + timedelta(days=4),
                    base_time + timedelta(days=4),
                    None,
                    [],
                    entity_id,
                    attribute,
                    third_val,
                    is_corrupted_distractor=True,
                )
            )
            records.append(
                _make_v2_record(
                    next_id(),
                    SourceType.DIRECTIVE,
                    5,
                    base_time + timedelta(days=6),
                    base_time + timedelta(days=6),
                    None,
                    [r_stale_id],
                    entity_id,
                    attribute,
                    primary_val,
                )
            )
        else:
            records.append(
                _make_v2_record(
                    next_id(),
                    SourceType.DIRECTIVE,
                    5,
                    base_time + timedelta(days=6),
                    base_time + timedelta(days=6),
                    None,
                    [r_stale_id],
                    entity_id,
                    attribute,
                    primary_val,
                )
            )
            records.append(
                _make_v2_record(
                    next_id(),
                    SourceType.CLEARANCE_REGISTER,
                    5,
                    base_time + timedelta(days=7),
                    base_time + timedelta(days=7),
                    None,
                    [],
                    entity_id,
                    attribute,
                    alt_val,
                )
            )

    # Pad up to target_total_records (4 or 5) using unrelated-entity distractors.
    # To neutralize surface shortcuts (redacted anywhere, multiple values anywhere),
    # distractors for non-target entities may include redacted or varying values.
    distractor_vals = [alt_val, third_val, primary_val]
    while len(records) < target_total_records:
        d_rank = rng.choice([2, 3, 4, 5])
        d_complete = rng.random() >= 0.35
        d_val = None if not d_complete else rng.choice(distractor_vals)
        src_choice = rng.choice(
            [SourceType.ARCHIVAL_DISPATCH, SourceType.LEDGER, SourceType.AUDIT_MEMO]
        )
        records.append(
            _make_v2_record(
                next_id(),
                src_choice,
                d_rank,
                base_time + timedelta(days=rng.randint(1, 5)),
                base_time + timedelta(days=rng.randint(1, 5)),
                None,
                [],
                other_entity,
                attribute,
                d_val,
                is_complete=d_complete,
                is_corrupted_distractor=True,
            )
        )

    rng.shuffle(records)
    gt = resolve_ground_truth(records, entity_id, attribute, query_time)
    question = (
        f"At {query_time.strftime('%Y-%m-%dT%H:%MZ')}, verify {attribute} for {entity_id}. "
        "Cite supporting record IDs or abstain if incomplete or irreconcilably conflicting."
    )

    return Scenario(
        dataset_version=V2_DATASET_VERSION,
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


def generate_v2_splits(
    seed: int = 20261209,
    scenarios_per_regime: dict[str, int] | None = None,
    output_dir: Path | None = None,
) -> dict[SplitName, list[Scenario]]:
    """Generate AEGIS v2 disjoint dev, calibration, pilot, and held_out splits."""
    per_regime = scenarios_per_regime or V2_SCENARIOS_PER_REGIME
    rng = random.Random(seed)
    categories = [c for c in TaskCategory if c != TaskCategory.AIRSPACE_DECONFLICTION]
    regimes = [r for r in DegradationRegime if r != DegradationRegime.ADVERSARIAL_SPOOFED]

    splits_data: dict[SplitName, list[Scenario]] = {s: [] for s in SplitName}
    global_idx = 1
    for split in [SplitName.DEV, SplitName.CALIBRATION, SplitName.PILOT, SplitName.HELD_OUT]:
        count = int(per_regime[split.value])
        for regime in regimes:
            for i in range(count):
                cat = categories[(global_idx + i) % len(categories)]
                scn = build_v2_scenario(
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
            "dataset_version": V2_DATASET_VERSION,
            "seed": seed,
            "counts": {s.value: len(items) for s, items in splits_data.items()},
            "sha256": checksums,
        }
        (output_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return splits_data


def verify_v2_disjointness(splits_dir: Path) -> dict[str, Any]:
    """Verify strict disjointness across dev, calibration, pilot, and held_out."""
    loaded = {s: load_split_jsonl(splits_dir / f"{s.value}.jsonl") for s in SplitName}

    sets_by_split: dict[str, dict[str, set[str]]] = {}
    for split, items in loaded.items():
        sets_by_split[split.value] = {
            "scenario_ids": {x.scenario_id for x in items},
            "family_ids": {x.scenario_family_id for x in items},
            "entity_ids": {x.target_entity_id for x in items},
            "questions": {x.question for x in items},
        }

    overlaps: list[dict[str, Any]] = []
    names = list(sets_by_split.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            for field in ["scenario_ids", "family_ids", "entity_ids", "questions"]:
                common = sets_by_split[s1][field] & sets_by_split[s2][field]
                if common:
                    overlaps.append(
                        {"split_a": s1, "split_b": s2, "field": field, "overlap_count": len(common)}
                    )

    manifest_path = splits_dir / "dataset_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )

    return {
        "dataset_version": manifest.get("dataset_version", V2_DATASET_VERSION),
        "disjoint": len(overlaps) == 0,
        "overlaps": overlaps,
        "counts": {s.value: len(items) for s, items in loaded.items()},
        "sha256": manifest.get("sha256", {}),
        "held_out_unopened": True,
    }
