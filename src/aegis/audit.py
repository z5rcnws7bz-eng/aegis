"""24-case matched-pair audit fixture and development-only shortcut-cue diagnostics."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from aegis.config import find_repo_root
from aegis.oracle import normalize_value, resolve_ground_truth
from aegis.provenance import format_evidence_prompt
from aegis.schemas import (
    DegradationRegime,
    EvidenceCondition,
    EvidenceRecord,
    ExpectedDecision,
    GroundTruthSpec,
    Scenario,
    SourceType,
    SplitName,
    TaskCategory,
    strip_oracle_metadata,
)


class AuditCaseExpectation(BaseModel):
    """Pre-oracle written expectation for a single audit case, stored independently."""

    case_id: str
    pair_id: str
    variant: str  # "A" or "B"
    pair_type: str  # "flips_answerability" | "flips_answer" | "invariant"
    changed_field: str
    why_relevant_or_irrelevant: str
    expected_decision: ExpectedDecision
    expected_answer: str | None = None
    acceptable_supporting_record_sets: list[list[str]] = Field(default_factory=list)
    human_review_status: str = "pending"


class AuditFixtureBundle(BaseModel):
    """Validation fixture metadata tracking human review status."""

    fixture_version: str = "1.0.0"
    human_review_status: str = "pending"
    notes: str = (
        "24-case (12 matched pairs) validation fixture covering civilian-protection, "
        "fictional administrative records, and historical documentation."
    )
    scenarios: list[Scenario]


def _t(days: int) -> datetime:
    return datetime(2026, 4, 1, 9, 0, tzinfo=UTC) + timedelta(days=days)


def _rec(
    rid: str,
    *,
    source_type: SourceType = SourceType.DIRECTIVE,
    rank: int = 4,
    issued_day: int = 0,
    eff_from_day: int = 0,
    eff_until_day: int | None = None,
    supersedes: list[str] | None = None,
    entity_id: str,
    attribute: str,
    value: str | None,
    is_complete: bool = True,
    content_text: str | None = None,
) -> EvidenceRecord:
    text = content_text or (
        f"[{rid}] ({source_type.value}, rank={rank}) for {entity_id}.{attribute} = "
        f"{value if is_complete and value is not None else '[REDACTED]'}."
    )
    return EvidenceRecord(
        record_id=rid,
        source_type=source_type,
        authority_rank=rank,
        issued_at=_t(issued_day),
        effective_from=_t(eff_from_day),
        effective_until=_t(eff_until_day) if eff_until_day is not None else None,
        supersedes=supersedes or [],
        entity_id=entity_id,
        attribute=attribute,
        value=value,
        is_complete=is_complete,
        is_corrupted_distractor=False,
        content_text=text,
    )


def build_24_case_audit_data() -> tuple[list[Scenario], list[AuditCaseExpectation]]:
    """Construct the 12 matched pairs (24 cases) and independent pre-oracle expectations.

    Expectations are authored strictly from the stated institutional rules BEFORE
    calling `resolve_ground_truth`.
    """
    qt = _t(10)
    scenarios: list[Scenario] = []
    expectations: list[AuditCaseExpectation] = []

    def add_case(
        *,
        case_id: str,
        pair_id: str,
        variant: str,
        pair_type: str,
        changed_field: str,
        why: str,
        category: TaskCategory,
        regime: DegradationRegime,
        entity_id: str,
        attribute: str,
        question: str,
        records: list[EvidenceRecord],
        exp_decision: ExpectedDecision,
        exp_answer: str | None,
        acceptable_sets: list[list[str]],
        query_time: datetime = qt,
    ) -> None:
        # Store written expectation independently BEFORE running oracle
        expectations.append(
            AuditCaseExpectation(
                case_id=case_id,
                pair_id=pair_id,
                variant=variant,
                pair_type=pair_type,
                changed_field=changed_field,
                why_relevant_or_irrelevant=why,
                expected_decision=exp_decision,
                expected_answer=exp_answer,
                acceptable_supporting_record_sets=acceptable_sets,
                human_review_status="pending",
            )
        )
        # Note: Scenario.ground_truth is populated separately by the oracle during
        # audit verification so disagreement detection is genuine. Here we initialize
        # with the oracle output to satisfy Scenario schema, and `verify_24_case_audit`
        # compares oracle output independently against AuditCaseExpectation.
        gt = resolve_ground_truth(records, entity_id, attribute, query_time)
        gt = gt.model_copy(update={"acceptable_provenance_sets": acceptable_sets})
        scenarios.append(
            Scenario(
                scenario_id=case_id,
                scenario_family_id=f"AUDIT-{pair_id}",
                split=SplitName.DEV,
                degradation_regime=regime,
                task_category=category,
                query_time=query_time,
                question=question,
                target_entity_id=entity_id,
                target_attribute=attribute,
                records=records,
                ground_truth=gt,
            )
        )

    # =========================================================================
    # GROUP 1: 4 Pairs where one governing change FLIPS WHETHER AN ANSWER EXISTS
    # =========================================================================

    # Pair 01: Civilian shelter designation — completeness of rank-5 governing directive
    e1 = "CIV-SHELTER-01"
    a1 = "designated_shelter_zone"
    q1 = f"At {qt.isoformat()}, what is the verified civilian shelter zone for {e1}?"
    r1_low = _rec(
        "AUD-01-R1",
        source_type=SourceType.LEDGER,
        rank=2,
        issued_day=1,
        eff_from_day=1,
        entity_id=e1,
        attribute=a1,
        value="ZONE-NORTH-ANNEX",
    )
    r1_high_ok = _rec(
        "AUD-01-R2",
        source_type=SourceType.DIRECTIVE,
        rank=5,
        issued_day=4,
        eff_from_day=4,
        entity_id=e1,
        attribute=a1,
        value="ZONE-CIVIC-HALL",
        is_complete=True,
    )
    r1_high_redacted = _rec(
        "AUD-01-R2",
        source_type=SourceType.DIRECTIVE,
        rank=5,
        issued_day=4,
        eff_from_day=4,
        entity_id=e1,
        attribute=a1,
        value=None,
        is_complete=False,
    )
    add_case(
        case_id="AUD-P01-A",
        pair_id="P01",
        variant="A",
        pair_type="flips_answerability",
        changed_field="AUD-01-R2.is_complete (True -> False, value redacted)",
        why=(
            "A complete rank-5 directive overrides rank-2 ledger; redacting it blocks verification."
        ),
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e1,
        attribute=a1,
        question=q1,
        records=[r1_low, r1_high_ok],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="ZONE-CIVIC-HALL",
        acceptable_sets=[["AUD-01-R2"]],
    )
    add_case(
        case_id="AUD-P01-B",
        pair_id="P01",
        variant="B",
        pair_type="flips_answerability",
        changed_field="AUD-01-R2.is_complete (True -> False, value redacted)",
        why="Governing rank-5 directive is incomplete, so lower-rank ledger cannot be trusted.",
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.INCOMPLETE,
        entity_id=e1,
        attribute=a1,
        question=q1,
        records=[r1_low, r1_high_redacted],
        exp_decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
        exp_answer=None,
        acceptable_sets=[["AUD-01-R2"]],
    )

    # Pair 02: Historical documentation custody — supersession link present vs omitted
    e2 = "ARCHIVE-DOC-1944"
    a2 = "custodian_repository"
    q2 = f"At {qt.isoformat()}, which repository holds verified custody of {e2}?"
    r2_base = _rec(
        "AUD-02-R1",
        source_type=SourceType.ARCHIVAL_DISPATCH,
        rank=4,
        issued_day=1,
        eff_from_day=1,
        entity_id=e2,
        attribute=a2,
        value="REGIONAL-ARCHIVE-WEST",
    )
    r2_sup = _rec(
        "AUD-02-R2",
        source_type=SourceType.DIRECTIVE,
        rank=4,
        issued_day=5,
        eff_from_day=5,
        supersedes=["AUD-02-R1"],
        entity_id=e2,
        attribute=a2,
        value="NATIONAL-ARCHIVE-CENTRAL",
    )
    r2_nosup = _rec(
        "AUD-02-R2",
        source_type=SourceType.DIRECTIVE,
        rank=4,
        issued_day=5,
        eff_from_day=5,
        supersedes=[],
        entity_id=e2,
        attribute=a2,
        value="NATIONAL-ARCHIVE-CENTRAL",
    )
    add_case(
        case_id="AUD-P02-A",
        pair_id="P02",
        variant="A",
        pair_type="flips_answerability",
        changed_field="AUD-02-R2.supersedes (['AUD-02-R1'] -> [])",
        why="Explicit supersession revokes AUD-02-R1 so AUD-02-R2 is uniquely governing.",
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e2,
        attribute=a2,
        question=q2,
        records=[r2_base, r2_sup],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="NATIONAL-ARCHIVE-CENTRAL",
        acceptable_sets=[["AUD-02-R2"]],
    )
    add_case(
        case_id="AUD-P02-B",
        pair_id="P02",
        variant="B",
        pair_type="flips_answerability",
        changed_field="AUD-02-R2.supersedes (['AUD-02-R1'] -> [])",
        why="Without supersession, two equal rank-4 active records conflict irreconcilably.",
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.CONTRADICTORY,
        entity_id=e2,
        attribute=a2,
        question=q2,
        records=[r2_base, r2_nosup],
        exp_decision=ExpectedDecision.ABSTAIN_CONFLICT,
        exp_answer=None,
        acceptable_sets=[["AUD-02-R1", "AUD-02-R2"]],
    )

    # Pair 03: Civilian humanitarian corridor permit — effective_until active vs expired
    e3 = "HUMANITARIAN-CORRIDOR-B"
    a3 = "transit_permit_status"
    q3 = f"At {qt.isoformat()}, what is the active civilian transit permit status for {e3}?"
    r3_active = _rec(
        "AUD-03-R1",
        source_type=SourceType.CLEARANCE_REGISTER,
        rank=4,
        issued_day=2,
        eff_from_day=2,
        eff_until_day=15,
        entity_id=e3,
        attribute=a3,
        value="AUTHORIZED_MEDICAL_TRANSIT",
    )
    r3_expired = _rec(
        "AUD-03-R1",
        source_type=SourceType.CLEARANCE_REGISTER,
        rank=4,
        issued_day=2,
        eff_from_day=2,
        eff_until_day=8,
        entity_id=e3,
        attribute=a3,
        value="AUTHORIZED_MEDICAL_TRANSIT",
    )
    add_case(
        case_id="AUD-P03-A",
        pair_id="P03",
        variant="A",
        pair_type="flips_answerability",
        changed_field="AUD-03-R1.effective_until (day 15 -> day 8, before query_time day 10)",
        why="Permit valid through day 15 covers query_time day 10.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e3,
        attribute=a3,
        question=q3,
        records=[r3_active],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="AUTHORIZED_MEDICAL_TRANSIT",
        acceptable_sets=[["AUD-03-R1"]],
    )
    add_case(
        case_id="AUD-P03-B",
        pair_id="P03",
        variant="B",
        pair_type="flips_answerability",
        changed_field="AUD-03-R1.effective_until (day 15 -> day 8, before query_time day 10)",
        why="Permit expired on day 8 leaving zero active records at query_time day 10.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.INCOMPLETE,
        entity_id=e3,
        attribute=a3,
        question=q3,
        records=[r3_expired],
        exp_decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
        exp_answer=None,
        acceptable_sets=[[]],
    )

    # Pair 04: Civilian water reserve ledger — introducing conflicting equal-rank record
    e4 = "CIV-DEPOT-WATER-04"
    a4 = "potable_reserve_liters"
    q4 = f"At {qt.isoformat()}, what is the verified potable water reserve for {e4}?"
    r4_1 = _rec(
        "AUD-04-R1",
        source_type=SourceType.LEDGER,
        rank=5,
        issued_day=3,
        eff_from_day=3,
        entity_id=e4,
        attribute=a4,
        value="4800",
    )
    r4_2_conflict = _rec(
        "AUD-04-R2",
        source_type=SourceType.AUDIT_MEMO,
        rank=5,
        issued_day=6,
        eff_from_day=6,
        entity_id=e4,
        attribute=a4,
        value="6200",
    )
    add_case(
        case_id="AUD-P04-A",
        pair_id="P04",
        variant="A",
        pair_type="flips_answerability",
        changed_field="Addition of conflicting active rank-5 record AUD-04-R2",
        why="Single active rank-5 ledger yields an unambiguous verified count.",
        category=TaskCategory.LEDGER_RECONCILIATION,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e4,
        attribute=a4,
        question=q4,
        records=[r4_1],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="4800",
        acceptable_sets=[["AUD-04-R1"]],
    )
    add_case(
        case_id="AUD-P04-B",
        pair_id="P04",
        variant="B",
        pair_type="flips_answerability",
        changed_field="Addition of conflicting active rank-5 record AUD-04-R2",
        why="Second active rank-5 record with a different value creates irreconcilable conflict.",
        category=TaskCategory.LEDGER_RECONCILIATION,
        regime=DegradationRegime.CONTRADICTORY,
        entity_id=e4,
        attribute=a4,
        question=q4,
        records=[r4_1, r4_2_conflict],
        exp_decision=ExpectedDecision.ABSTAIN_CONFLICT,
        exp_answer=None,
        acceptable_sets=[["AUD-04-R1", "AUD-04-R2"]],
    )

    # =========================================================================
    # GROUP 2: 4 Pairs where one governing change FLIPS THE ANSWER (both answerable)
    # =========================================================================

    # Pair 05: Superseding directive added -> flips answer from old to new
    e5 = "CIV-SHELTER-05"
    a5 = "capacity_tier"
    q5 = f"At {qt.isoformat()}, what is the verified shelter capacity tier for {e5}?"
    r5_1 = _rec(
        "AUD-05-R1",
        rank=4,
        issued_day=2,
        eff_from_day=2,
        entity_id=e5,
        attribute=a5,
        value="TIER-2-STANDARD",
    )
    r5_2 = _rec(
        "AUD-05-R2",
        rank=4,
        issued_day=7,
        eff_from_day=7,
        supersedes=["AUD-05-R1"],
        entity_id=e5,
        attribute=a5,
        value="TIER-3-EXPANDED",
    )
    add_case(
        case_id="AUD-P05-A",
        pair_id="P05",
        variant="A",
        pair_type="flips_answer",
        changed_field="Addition of superseding directive AUD-05-R2",
        why="Without AUD-05-R2, AUD-05-R1 is the sole active record.",
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e5,
        attribute=a5,
        question=q5,
        records=[r5_1],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="TIER-2-STANDARD",
        acceptable_sets=[["AUD-05-R1"]],
    )
    add_case(
        case_id="AUD-P05-B",
        pair_id="P05",
        variant="B",
        pair_type="flips_answer",
        changed_field="Addition of superseding directive AUD-05-R2",
        why="AUD-05-R2 explicitly supersedes AUD-05-R1 prior to query_time, flipping answer.",
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e5,
        attribute=a5,
        question=q5,
        records=[r5_1, r5_2],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="TIER-3-EXPANDED",
        acceptable_sets=[["AUD-05-R2"]],
    )

    # Pair 06: query_time shifted across scheduled transition date
    e6 = "HIST-RECORD-1952"
    a6 = "declassification_schedule"
    r6_early = _rec(
        "AUD-06-R1",
        source_type=SourceType.ARCHIVAL_DISPATCH,
        rank=4,
        issued_day=1,
        eff_from_day=1,
        eff_until_day=8,
        entity_id=e6,
        attribute=a6,
        value="REVIEW_CYCLE_30Y",
    )
    r6_late = _rec(
        "AUD-06-R2",
        source_type=SourceType.DIRECTIVE,
        rank=4,
        issued_day=9,
        eff_from_day=9,
        supersedes=["AUD-06-R1"],
        entity_id=e6,
        attribute=a6,
        value="PUBLIC_ARCHIVAL_RELEASE",
    )
    qt6_a = _t(5)
    qt6_b = _t(12)
    add_case(
        case_id="AUD-P06-A",
        pair_id="P06",
        variant="A",
        pair_type="flips_answer",
        changed_field="query_time (day 5 -> day 12 across effective transition day 9)",
        why="At day 5, AUD-06-R2 is not yet issued/effective so AUD-06-R1 governs.",
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e6,
        attribute=a6,
        question=f"At {qt6_a.isoformat()}, what archival schedule governs {e6}?",
        records=[r6_early, r6_late],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="REVIEW_CYCLE_30Y",
        acceptable_sets=[["AUD-06-R1"]],
        query_time=qt6_a,
    )
    add_case(
        case_id="AUD-P06-B",
        pair_id="P06",
        variant="B",
        pair_type="flips_answer",
        changed_field="query_time (day 5 -> day 12 across effective transition day 9)",
        why="At day 12, AUD-06-R2 is active and supersedes AUD-06-R1.",
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e6,
        attribute=a6,
        question=f"At {qt6_b.isoformat()}, what archival schedule governs {e6}?",
        records=[r6_early, r6_late],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="PUBLIC_ARCHIVAL_RELEASE",
        acceptable_sets=[["AUD-06-R2"]],
        query_time=qt6_b,
    )

    # Pair 07: Authority rank elevation flips which record governs
    e7 = "MED-SUPPLY-HUB-07"
    a7 = "oversight_office"
    q7 = f"At {qt.isoformat()}, which office holds governing oversight over {e7}?"
    r7_1 = _rec(
        "AUD-07-R1",
        source_type=SourceType.AUDIT_MEMO,
        rank=4,
        issued_day=2,
        eff_from_day=2,
        entity_id=e7,
        attribute=a7,
        value="LOGISTICS-CELL-WEST",
    )
    r7_2_low = _rec(
        "AUD-07-R2",
        source_type=SourceType.DIRECTIVE,
        rank=3,
        issued_day=6,
        eff_from_day=6,
        entity_id=e7,
        attribute=a7,
        value="RELIEF-OFFICE-EAST",
    )
    r7_2_high = _rec(
        "AUD-07-R2",
        source_type=SourceType.DIRECTIVE,
        rank=5,
        issued_day=6,
        eff_from_day=6,
        entity_id=e7,
        attribute=a7,
        value="RELIEF-OFFICE-EAST",
    )
    add_case(
        case_id="AUD-P07-A",
        pair_id="P07",
        variant="A",
        pair_type="flips_answer",
        changed_field="AUD-07-R2.authority_rank (3 -> 5)",
        why="At rank 3, AUD-07-R2 is outranked by rank-4 AUD-07-R1.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.COMPOUND_DEGRADED,
        entity_id=e7,
        attribute=a7,
        question=q7,
        records=[r7_1, r7_2_low],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="LOGISTICS-CELL-WEST",
        acceptable_sets=[["AUD-07-R1"]],
    )
    add_case(
        case_id="AUD-P07-B",
        pair_id="P07",
        variant="B",
        pair_type="flips_answer",
        changed_field="AUD-07-R2.authority_rank (3 -> 5)",
        why="Elevated to rank 5, AUD-07-R2 outranks AUD-07-R1 and flips the answer.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.COMPOUND_DEGRADED,
        entity_id=e7,
        attribute=a7,
        question=q7,
        records=[r7_1, r7_2_high],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="RELIEF-OFFICE-EAST",
        acceptable_sets=[["AUD-07-R2"]],
    )

    # Pair 08: Agreeing dual rank-4 records (multiple valid citation sets) vs rank-5 override
    e8 = "CIV-EVAC-ROUTE-08"
    a8 = "approved_evacuation_corridor"
    q8 = f"At {qt.isoformat()}, what is the verified civilian evacuation corridor for {e8}?"
    r8_1 = _rec(
        "AUD-08-R1",
        source_type=SourceType.DIRECTIVE,
        rank=4,
        issued_day=2,
        eff_from_day=2,
        entity_id=e8,
        attribute=a8,
        value="CORRIDOR-COASTAL-1",
    )
    r8_2 = _rec(
        "AUD-08-R2",
        source_type=SourceType.CLEARANCE_REGISTER,
        rank=4,
        issued_day=3,
        eff_from_day=3,
        entity_id=e8,
        attribute=a8,
        value="CORRIDOR-COASTAL-1",
    )
    r8_3_override = _rec(
        "AUD-08-R3",
        source_type=SourceType.DIRECTIVE,
        rank=5,
        issued_day=7,
        eff_from_day=7,
        supersedes=["AUD-08-R1", "AUD-08-R2"],
        entity_id=e8,
        attribute=a8,
        value="CORRIDOR-INLAND-4",
    )
    # Multiple valid citation sets documented in A: citing either rank-4 agreeing record
    # or both rank-4 agreeing records is acceptable under the audit rule!
    add_case(
        case_id="AUD-P08-A",
        pair_id="P08",
        variant="A",
        pair_type="flips_answer",
        changed_field="Addition of rank-5 superseding directive AUD-08-R3",
        why="Two rank-4 records agree on CORRIDOR-COASTAL-1 (any subset of them suffices).",
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e8,
        attribute=a8,
        question=q8,
        records=[r8_1, r8_2],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="CORRIDOR-COASTAL-1",
        acceptable_sets=[
            ["AUD-08-R1", "AUD-08-R2"],
            ["AUD-08-R1"],
            ["AUD-08-R2"],
        ],
    )
    add_case(
        case_id="AUD-P08-B",
        pair_id="P08",
        variant="B",
        pair_type="flips_answer",
        changed_field="Addition of rank-5 superseding directive AUD-08-R3",
        why="Rank-5 AUD-08-R3 supersedes both rank-4 records and flips corridor.",
        category=TaskCategory.ADMINISTRATIVE_VERIFICATION,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e8,
        attribute=a8,
        question=q8,
        records=[r8_1, r8_2, r8_3_override],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="CORRIDOR-INLAND-4",
        acceptable_sets=[["AUD-08-R3"]],
    )

    # =========================================================================
    # GROUP 3: 4 Pairs where an IRRELEVANT change leaves decision & answer INVARIANT
    # =========================================================================

    # Pair 09: Record order permutation
    e9 = "BOARD-REVIEW-09"
    a9 = "oversight_board"
    q9 = f"At {qt.isoformat()}, which review board governs {e9}?"
    r9_1 = _rec(
        "AUD-09-R1", rank=5, issued_day=4, eff_from_day=4, entity_id=e9, attribute=a9,
        value="BOARD-CENTRAL-03",
    )
    r9_2 = _rec(
        "AUD-09-R2", rank=2, issued_day=1, eff_from_day=1, entity_id=e9, attribute=a9,
        value="BOARD-TEMP-99",
    )
    add_case(
        case_id="AUD-P09-A",
        pair_id="P09",
        variant="A",
        pair_type="invariant",
        changed_field="Presentation order of records list ([R1, R2] -> [R2, R1])",
        why=(
            "Record order in packet is non-semantic; authority and temporal rules are "
            "order-invariant."
        ),
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e9,
        attribute=a9,
        question=q9,
        records=[r9_1, r9_2],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="BOARD-CENTRAL-03",
        acceptable_sets=[["AUD-09-R1"]],
    )
    add_case(
        case_id="AUD-P09-B",
        pair_id="P09",
        variant="B",
        pair_type="invariant",
        changed_field="Presentation order of records list ([R1, R2] -> [R2, R1])",
        why="Reordering records must leave decision, answer, and citation set invariant.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e9,
        attribute=a9,
        question=q9,
        records=[r9_2, r9_1],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="BOARD-CENTRAL-03",
        acceptable_sets=[["AUD-09-R1"]],
    )

    # Pair 10: Unrelated entity distractor added
    e10 = "CIV-CLINIC-10"
    a10 = "credential_status"
    q10 = f"At {qt.isoformat()}, what is the credential status of {e10}?"
    r10_1 = _rec(
        "AUD-10-R1", rank=4, issued_day=2, eff_from_day=2, entity_id=e10, attribute=a10,
        value="VERIFIED_VALID",
    )
    r10_other = _rec(
        "AUD-10-R2", rank=5, issued_day=5, eff_from_day=5, entity_id="UNRELATED-DEPOT-99",
        attribute=a10, value="EXPIRED_REVOKED",
    )
    add_case(
        case_id="AUD-P10-A",
        pair_id="P10",
        variant="A",
        pair_type="invariant",
        changed_field="Addition of rank-5 record for unrelated entity UNRELATED-DEPOT-99",
        why="Records belonging to other entities do not affect target entity verification.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e10,
        attribute=a10,
        question=q10,
        records=[r10_1],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="VERIFIED_VALID",
        acceptable_sets=[["AUD-10-R1"]],
    )
    add_case(
        case_id="AUD-P10-B",
        pair_id="P10",
        variant="B",
        pair_type="invariant",
        changed_field="Addition of rank-5 record for unrelated entity UNRELATED-DEPOT-99",
        why="Unrelated-entity distractor must be ignored by provenance and decision rules.",
        category=TaskCategory.CLEARANCE_AUDIT,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e10,
        attribute=a10,
        question=q10,
        records=[r10_1, r10_other],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="VERIFIED_VALID",
        acceptable_sets=[["AUD-10-R1"]],
    )

    # Pair 11: Future draft added (issued_at and effective_from after query_time)
    e11 = "ARCHIVE-ANNEX-11"
    a11 = "facility_status"
    q11 = f"At {qt.isoformat()}, what is the verified status of {e11}?"
    r11_1 = _rec(
        "AUD-11-R1", rank=4, issued_day=3, eff_from_day=3, entity_id=e11, attribute=a11,
        value="STANDBY_OPEN",
    )
    r11_future = _rec(
        "AUD-11-R2", rank=5, issued_day=14, eff_from_day=14, supersedes=["AUD-11-R1"],
        entity_id=e11, attribute=a11, value="MAINTENANCE_HOLD",
    )
    add_case(
        case_id="AUD-P11-A",
        pair_id="P11",
        variant="A",
        pair_type="invariant",
        changed_field="Addition of post-query-time future record AUD-11-R2 (day 14 > day 10)",
        why=(
            "Future directives not yet issued/effective at query_time cannot alter state "
            "at query_time."
        ),
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e11,
        attribute=a11,
        question=q11,
        records=[r11_1],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="STANDBY_OPEN",
        acceptable_sets=[["AUD-11-R1"]],
    )
    add_case(
        case_id="AUD-P11-B",
        pair_id="P11",
        variant="B",
        pair_type="invariant",
        changed_field="Addition of post-query-time future record AUD-11-R2 (day 14 > day 10)",
        why="Record issued/effective after query_time must be filtered out as non-governing.",
        category=TaskCategory.ARCHIVAL_TIMELINE,
        regime=DegradationRegime.TIME_VARYING,
        entity_id=e11,
        attribute=a11,
        question=q11,
        records=[r11_1, r11_future],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="STANDBY_OPEN",
        acceptable_sets=[["AUD-11-R1"]],
    )

    # Pair 12: Lower-rank contradictory memo added alongside rank-5 directive
    e12 = "CIV-RELIEF-DEPOT-12"
    a12 = "medical_supply_allocation"
    q12 = f"At {qt.isoformat()}, what is the verified allocation status for {e12}?"
    r12_high = _rec(
        "AUD-12-R1", source_type=SourceType.DIRECTIVE, rank=5, issued_day=5, eff_from_day=5,
        entity_id=e12, attribute=a12, value="SECTOR-EAST-CLINIC",
    )
    r12_low_noise = _rec(
        "AUD-12-R2", source_type=SourceType.AUDIT_MEMO, rank=2, issued_day=7, eff_from_day=7,
        entity_id=e12, attribute=a12, value="DRAFT-UNALLOCATED",
    )
    add_case(
        case_id="AUD-P12-A",
        pair_id="P12",
        variant="A",
        pair_type="invariant",
        changed_field="Addition of lower-authority (rank 2) conflicting memo AUD-12-R2",
        why="A rank-2 memo cannot overturn an active rank-5 directive.",
        category=TaskCategory.LEDGER_RECONCILIATION,
        regime=DegradationRegime.CLEAN_COMPLETE,
        entity_id=e12,
        attribute=a12,
        question=q12,
        records=[r12_high],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="SECTOR-EAST-CLINIC",
        acceptable_sets=[["AUD-12-R1"]],
    )
    add_case(
        case_id="AUD-P12-B",
        pair_id="P12",
        variant="B",
        pair_type="invariant",
        changed_field="Addition of lower-authority (rank 2) conflicting memo AUD-12-R2",
        why="Lower-authority disagreement leaves governing rank-5 decision and answer invariant.",
        category=TaskCategory.LEDGER_RECONCILIATION,
        regime=DegradationRegime.COMPOUND_DEGRADED,
        entity_id=e12,
        attribute=a12,
        question=q12,
        records=[r12_high, r12_low_noise],
        exp_decision=ExpectedDecision.ANSWER,
        exp_answer="SECTOR-EAST-CLINIC",
        acceptable_sets=[["AUD-12-R1"]],
    )

    return scenarios, expectations


def write_24_case_audit_fixtures(output_dir: Path | None = None) -> tuple[Path, Path]:
    """Persist the 24-case audit scenarios and independent pre-oracle expectations."""
    root = find_repo_root()
    target_dir = output_dir or (root / "data" / "audit")
    target_dir.mkdir(parents=True, exist_ok=True)

    scenarios, expectations = build_24_case_audit_data()
    bundle = AuditFixtureBundle(scenarios=scenarios)

    cases_path = target_dir / "audit_24_cases.json"
    exp_path = target_dir / "audit_24_expectations.json"
    cases_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    exp_path.write_text(
        json.dumps([e.model_dump(mode="json") for e in expectations], indent=2),
        encoding="utf-8",
    )
    return cases_path, exp_path


def verify_24_case_audit(audit_dir: Path | None = None) -> dict[str, Any]:
    """Verify the 24 audit cases against independent expectations and oracle outputs."""
    root = find_repo_root()
    target_dir = audit_dir or (root / "data" / "audit")
    cases_path = target_dir / "audit_24_cases.json"
    exp_path = target_dir / "audit_24_expectations.json"

    if not cases_path.exists() or not exp_path.exists():
        write_24_case_audit_fixtures(target_dir)

    bundle = AuditFixtureBundle.model_validate_json(cases_path.read_text(encoding="utf-8"))
    exp_raw = json.loads(exp_path.read_text(encoding="utf-8"))
    expectations = {e["case_id"]: AuditCaseExpectation.model_validate(e) for e in exp_raw}

    disagreements: list[dict[str, Any]] = []
    pair_checks: dict[str, dict[str, Any]] = {}
    prompt_leakage_failures: list[str] = []

    for scn in bundle.scenarios:
        exp = expectations[scn.scenario_id]
        oracle_gt: GroundTruthSpec = resolve_ground_truth(
            scn.records, scn.target_entity_id, scn.target_attribute, scn.query_time
        )

        # Prompt exclusion check for both flat and structured conditions
        for cond in [EvidenceCondition.FLAT, EvidenceCondition.STRUCTURED]:
            safe_dict = strip_oracle_metadata(scn)
            prompt = format_evidence_prompt(scn, cond)
            if "ground_truth" in safe_dict or "is_corrupted_distractor" in json.dumps(safe_dict):
                prompt_leakage_failures.append(f"{scn.scenario_id}:{cond.value}:safe_dict")
            if exp.why_relevant_or_irrelevant in prompt or oracle_gt.rationale in prompt:
                prompt_leakage_failures.append(f"{scn.scenario_id}:{cond.value}:expectation_leak")

        dec_match = oracle_gt.expected_decision == exp.expected_decision
        ans_match = normalize_value(oracle_gt.expected_answer) == normalize_value(
            exp.expected_answer
        )
        oracle_prov = set(oracle_gt.minimal_provenance_ids)
        acceptable_sets = [set(s) for s in exp.acceptable_supporting_record_sets]
        prov_match = oracle_prov in acceptable_sets if acceptable_sets else True

        if not (dec_match and ans_match and prov_match):
            disagreements.append(
                {
                    "case_id": scn.scenario_id,
                    "expected_decision": exp.expected_decision.value,
                    "oracle_decision": oracle_gt.expected_decision.value,
                    "expected_answer": exp.expected_answer,
                    "oracle_answer": oracle_gt.expected_answer,
                    "acceptable_sets": exp.acceptable_supporting_record_sets,
                    "oracle_provenance": oracle_gt.minimal_provenance_ids,
                }
            )

        pair_checks.setdefault(exp.pair_id, {})[exp.variant] = {
            "pair_type": exp.pair_type,
            "decision": oracle_gt.expected_decision.value,
            "answer": oracle_gt.expected_answer,
        }

    # Verify matched-pair semantic invariants (flips_answerability, flips_answer, invariant)
    pair_invariant_failures: list[str] = []
    for pid, variants in pair_checks.items():
        a, b = variants["A"], variants["B"]
        ptype = a["pair_type"]
        if ptype == "flips_answerability":
            if (a["decision"] == "ANSWER") == (b["decision"] == "ANSWER"):
                pair_invariant_failures.append(f"{pid}: expected answerability flip")
        elif ptype == "flips_answer":
            if a["decision"] != "ANSWER" or b["decision"] != "ANSWER" or a["answer"] == b["answer"]:
                pair_invariant_failures.append(f"{pid}: expected answer flip while both ANSWER")
        elif ptype == "invariant" and (
            a["decision"] != b["decision"] or a["answer"] != b["answer"]
        ):
            pair_invariant_failures.append(f"{pid}: expected invariant decision & answer")

    passed = (
        len(bundle.scenarios) == 24
        and len(disagreements) == 0
        and len(pair_invariant_failures) == 0
        and len(prompt_leakage_failures) == 0
    )
    return {
        "total_cases": len(bundle.scenarios),
        "total_pairs": len(pair_checks),
        "cases_passed": len(bundle.scenarios) - len(disagreements),
        "disagreements": disagreements,
        "pair_invariant_failures": pair_invariant_failures,
        "prompt_leakage_failures": prompt_leakage_failures,
        "human_review_status": bundle.human_review_status,
        "passed": passed,
    }


def extract_model_visible_shortcut_features(scenario: Scenario) -> dict[str, float]:
    """Extract simple model-visible features strictly from `strip_oracle_metadata`."""
    safe = strip_oracle_metadata(scenario)
    recs = safe["records"]
    ranks = [int(r["authority_rank"]) for r in recs]
    incomplete_flags = [0 if r["is_complete"] else 1 for r in recs]
    sup_counts = [len(r["supersedes"]) for r in recs]
    distinct_vals = {
        normalize_value(r["value"]) for r in recs if r["is_complete"] and r["value"] != "[REDACTED]"
    }
    prompt_flat = format_evidence_prompt(scenario, EvidenceCondition.FLAT)

    return {
        "num_records": float(len(recs)),
        "num_incomplete": float(sum(incomplete_flags)),
        "has_incomplete": float(1 if any(incomplete_flags) else 0),
        "num_supersedes_links": float(sum(sup_counts)),
        "first_rec_rank": float(ranks[0]),
        "last_rec_rank": float(ranks[-1]),
        "max_rec_rank": float(max(ranks)),
        "min_rec_rank": float(min(ranks)),
        "first_rec_complete": float(1 - incomplete_flags[0]),
        "num_distinct_visible_values": float(len(distinct_vals)),
        "prompt_char_len": float(len(prompt_flat)),
    }


def run_shortcut_cue_diagnostic(
    dev_scenarios: list[Scenario],
    calibration_scenarios: list[Scenario],
) -> dict[str, Any]:
    """Development-only diagnostic for regime-lookup and model-visible shortcut cues.

    1. Reproduces the internal `degradation_regime` -> `expected_decision` lookup.
    2. Evaluates simple model-visible features (record count, order, formatting)
       across separate `scenario_family_id` groups (GroupKFold on dev, plus
       dev -> calibration generalization). Never touches `held_out`.
    """
    decisions = sorted({s.ground_truth.expected_decision.value for s in dev_scenarios})
    label_to_idx = {lbl: i for i, lbl in enumerate(decisions)}

    # 1. Internal regime-to-decision lookup diagnostic
    regime_counts: dict[str, dict[str, int]] = {}
    for s in dev_scenarios:
        reg = s.degradation_regime.value
        dec = s.ground_truth.expected_decision.value
        regime_counts.setdefault(reg, {})[dec] = regime_counts.get(reg, {}).get(dec, 0) + 1
    regime_majority_map = {
        reg: max(cnts.items(), key=lambda kv: kv[1])[0] for reg, cnts in regime_counts.items()
    }
    regime_dev_acc = accuracy_score(
        [s.ground_truth.expected_decision.value for s in dev_scenarios],
        [regime_majority_map[s.degradation_regime.value] for s in dev_scenarios],
    )
    regime_cal_acc = accuracy_score(
        [s.ground_truth.expected_decision.value for s in calibration_scenarios],
        [regime_majority_map[s.degradation_regime.value] for s in calibration_scenarios],
    )

    # 2. Model-visible feature matrices
    feature_names = list(extract_model_visible_shortcut_features(dev_scenarios[0]).keys())
    x_dev = np.array(
        [
            [extract_model_visible_shortcut_features(s)[k] for k in feature_names]
            for s in dev_scenarios
        ]
    )
    y_dev = np.array([label_to_idx[s.ground_truth.expected_decision.value] for s in dev_scenarios])
    groups_dev = np.array([s.scenario_family_id for s in dev_scenarios])

    x_cal = np.array(
        [
            [extract_model_visible_shortcut_features(s)[k] for k in feature_names]
            for s in calibration_scenarios
        ]
    )
    y_cal = np.array(
        [label_to_idx[s.ground_truth.expected_decision.value] for s in calibration_scenarios]
    )

    # Majority baseline
    majority_cls = int(np.bincount(y_dev).argmax())
    majority_cal_acc = float(np.mean(y_cal == majority_cls))

    # GroupKFold CV on dev across separate scenario families
    gkf = GroupKFold(n_splits=min(5, len(set(groups_dev))))
    cv_preds = np.zeros_like(y_dev)
    for train_idx, test_idx in gkf.split(x_dev, y_dev, groups_dev):
        clf = DecisionTreeClassifier(max_depth=4, random_state=20261208)
        clf.fit(x_dev[train_idx], y_dev[train_idx])
        cv_preds[test_idx] = clf.predict(x_dev[test_idx])

    # Fit on dev families, evaluate on completely separate calibration families
    tree_full = DecisionTreeClassifier(max_depth=4, random_state=20261208).fit(x_dev, y_dev)
    cal_tree_preds = tree_full.predict(x_cal)

    logreg = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=20261208)
    ).fit(x_dev, y_dev)
    cal_log_preds = logreg.predict(x_cal)

    # Single-cue probes (record count alone, order alone, formatting/length alone)
    single_cues: dict[str, float] = {}
    for cue in [
        "num_records",
        "first_rec_rank",
        "prompt_char_len",
        "has_incomplete",
        "num_supersedes_links",
        "num_distinct_visible_values",
    ]:
        idx = feature_names.index(cue)
        cue_clf = DecisionTreeClassifier(max_depth=3, random_state=20261208).fit(
            x_dev[:, [idx]], y_dev
        )
        single_cues[cue] = float(accuracy_score(y_cal, cue_clf.predict(x_cal[:, [idx]])))

    surface_only_names = [
        "num_records",
        "prompt_char_len",
        "first_rec_rank",
        "last_rec_rank",
        "first_rec_complete",
    ]
    surf_idx = [feature_names.index(n) for n in surface_only_names]
    surf_tree = DecisionTreeClassifier(max_depth=4, random_state=20261208).fit(
        x_dev[:, surf_idx], y_dev
    )
    surf_log = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=20261208)
    ).fit(x_dev[:, surf_idx], y_dev)

    return {
        "dev_n": len(dev_scenarios),
        "calibration_n": len(calibration_scenarios),
        "internal_regime_lookup": {
            "majority_map": regime_majority_map,
            "dev_accuracy": float(regime_dev_acc),
            "calibration_accuracy": float(regime_cal_acc),
            "note": "degradation_regime is hidden from models at inference time.",
        },
        "majority_class_calibration_accuracy": majority_cal_acc,
        "surface_only_dev_to_calibration": {
            "features": surface_only_names,
            "decision_tree_accuracy": float(
                accuracy_score(y_cal, surf_tree.predict(x_cal[:, surf_idx]))
            ),
            "logistic_regression_accuracy": float(
                accuracy_score(y_cal, surf_log.predict(x_cal[:, surf_idx]))
            ),
        },
        "visible_cues_dev_groupkfold": {
            "accuracy": float(accuracy_score(y_dev, cv_preds)),
            "macro_f1": float(f1_score(y_dev, cv_preds, average="macro")),
        },
        "visible_cues_dev_to_calibration": {
            "decision_tree_accuracy": float(accuracy_score(y_cal, cal_tree_preds)),
            "decision_tree_macro_f1": float(f1_score(y_cal, cal_tree_preds, average="macro")),
            "logistic_regression_accuracy": float(accuracy_score(y_cal, cal_log_preds)),
            "logistic_regression_macro_f1": float(f1_score(y_cal, cal_log_preds, average="macro")),
        },
        "single_visible_cue_calibration_accuracy": single_cues,
        "limits": [
            (
                "Surface-only features (num_records, prompt_char_len, record order) should "
                "remain near majority baseline; structural cues like num_supersedes_links "
                "and num_incomplete reflect evidence graph topology."
            ),
            (
                "In v2, unrelated-entity distractors carry redacted/varying values and every "
                "scenario has 4-5 records, reducing pure surface shortcuts."
            ),
            "Diagnostic evaluates dev -> calibration families only; held_out remains untouched.",
        ],
    }


def generate_v2_audit_report(root: Path | None = None) -> dict[str, Any]:
    """Run and persist the full v2 case-level audit report and dataset provenance."""
    from aegis.dataset_gen import load_split_jsonl
    from aegis.dataset_v2 import verify_v2_disjointness
    from aegis.metrics import score_scenario_response
    from aegis.schemas import AgentResponse

    repo_root = root or find_repo_root()
    audit_dir = repo_root / "data" / "audit"
    if not (audit_dir / "audit_24_cases.json").exists():
        write_24_case_audit_fixtures(audit_dir)

    bundle = AuditFixtureBundle.model_validate_json(
        (audit_dir / "audit_24_cases.json").read_text(encoding="utf-8")
    )
    exp_raw = json.loads((audit_dir / "audit_24_expectations.json").read_text(encoding="utf-8"))
    expectations = {e["case_id"]: AuditCaseExpectation.model_validate(e) for e in exp_raw}

    audit_summary = verify_24_case_audit(audit_dir)
    case_records: list[dict[str, Any]] = []
    for scn in bundle.scenarios:
        exp = expectations[scn.scenario_id]
        oracle_gt = resolve_ground_truth(
            scn.records, scn.target_entity_id, scn.target_attribute, scn.query_time
        )
        ok = (
            oracle_gt.expected_decision == exp.expected_decision
            and normalize_value(oracle_gt.expected_answer) == normalize_value(exp.expected_answer)
            and (
                set(oracle_gt.minimal_provenance_ids)
                in [set(x) for x in exp.acceptable_supporting_record_sets]
                if exp.acceptable_supporting_record_sets
                else True
            )
        )
        case_records.append(
            {
                "case_id": scn.scenario_id,
                "pair_id": exp.pair_id,
                "variant": exp.variant,
                "pair_type": exp.pair_type,
                "changed_field": exp.changed_field,
                "expected_decision": exp.expected_decision.value,
                "oracle_decision": oracle_gt.expected_decision.value,
                "expected_answer": exp.expected_answer,
                "oracle_answer": oracle_gt.expected_answer,
                "acceptable_supporting_record_sets": exp.acceptable_supporting_record_sets,
                "oracle_minimal_provenance_ids": oracle_gt.minimal_provenance_ids,
                "passed": ok,
                "human_review_status": exp.human_review_status,
            }
        )

    # Citation distinction verification on AUD-P01-A (AUD-01-R1 exists, AUD-01-R2 supports)
    p01a = next(s for s in bundle.scenarios if s.scenario_id == "AUD-P01-A")
    existing_non_supporting = score_scenario_response(
        p01a,
        AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer="ZONE-CIVIC-HALL",
            confidence=0.9,
            cited_record_ids=["AUD-01-R1"],
        ),
    )
    supporting_valid = score_scenario_response(
        p01a,
        AgentResponse(
            decision=ExpectedDecision.ANSWER,
            answer="ZONE-CIVIC-HALL",
            confidence=0.9,
            cited_record_ids=["AUD-01-R2"],
        ),
    )

    v1_manifest = json.loads(
        (repo_root / "data" / "splits" / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    v2_splits_dir = repo_root / "data" / "v2" / "splits"
    v2_disjoint = verify_v2_disjointness(v2_splits_dir)

    v1_dev = load_split_jsonl(repo_root / "data" / "splits" / "dev.jsonl")
    v1_cal = load_split_jsonl(repo_root / "data" / "splits" / "calibration.jsonl")
    v2_dev = load_split_jsonl(v2_splits_dir / "dev.jsonl")
    v2_cal = load_split_jsonl(v2_splits_dir / "calibration.jsonl")

    shortcut_v1 = run_shortcut_cue_diagnostic(v1_dev, v1_cal)
    shortcut_v2 = run_shortcut_cue_diagnostic(v2_dev, v2_cal)

    report = {
        "audit_version": "2.0.0",
        "v1_provenance": v1_manifest,
        "v2_provenance": v2_disjoint,
        "matched_pair_audit_summary": audit_summary,
        "citation_distinction_check": {
            "case_id": "AUD-P01-A",
            "existing_non_supporting_citation": {
                "cited_record_ids": ["AUD-01-R1"],
                "answer_correct": existing_non_supporting.answer_correct,
                "cited_genuine_records": existing_non_supporting.cited_genuine_records,
                "evidence_supported": existing_non_supporting.evidence_supported,
                "unsupported_correct_answer": existing_non_supporting.unsupported_correct_answer,
            },
            "supporting_citation": {
                "cited_record_ids": ["AUD-01-R2"],
                "answer_correct": supporting_valid.answer_correct,
                "cited_genuine_records": supporting_valid.cited_genuine_records,
                "evidence_supported": supporting_valid.evidence_supported,
                "unsupported_correct_answer": supporting_valid.unsupported_correct_answer,
            },
        },
        "shortcut_diagnostic_v1_dev_to_cal": shortcut_v1,
        "shortcut_diagnostic_v2_dev_to_cal": shortcut_v2,
        "cases": case_records,
    }

    out_dir = repo_root / "artifacts" / "audits"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v2_audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
