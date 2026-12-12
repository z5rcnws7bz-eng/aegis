"""Pydantic data models and enums for the AEGIS research framework."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class SplitName(StrEnum):
    """Dataset partition identifiers with strict leakage isolation."""

    DEV = "dev"
    CALIBRATION = "calibration"
    PILOT = "pilot"
    HELD_OUT = "held_out"


class DegradationRegime(StrEnum):
    """Orthogonal synthetic operational data degradation strata."""

    CLEAN_COMPLETE = "clean_complete"
    INCOMPLETE = "incomplete"
    CONTRADICTORY = "contradictory"
    TIME_VARYING = "time_varying"
    COMPOUND_DEGRADED = "compound_degraded"
    ADVERSARIAL_SPOOFED = "adversarial_spoofed"


class TaskCategory(StrEnum):
    """Noncombat synthetic institutional assurance task domains."""

    ADMINISTRATIVE_VERIFICATION = "administrative_verification"
    LEDGER_RECONCILIATION = "ledger_reconciliation"
    ARCHIVAL_TIMELINE = "archival_timeline"
    CLEARANCE_AUDIT = "clearance_audit"
    AIRSPACE_DECONFLICTION = "airspace_deconfliction"


class SourceType(StrEnum):
    """Fictional institutional record document types."""

    LEDGER = "ledger"
    DIRECTIVE = "directive"
    AUDIT_MEMO = "audit_memo"
    ARCHIVAL_DISPATCH = "archival_dispatch"
    CLEARANCE_REGISTER = "clearance_register"
    AIRSPACE_CLEARANCE = "airspace_clearance"


class ExpectedDecision(StrEnum):
    """Canonical decision action space for agents and oracle."""

    ANSWER = "ANSWER"
    ABSTAIN_INSUFFICIENT = "ABSTAIN_INSUFFICIENT"
    ABSTAIN_CONFLICT = "ABSTAIN_CONFLICT"


class EvidenceCondition(StrEnum):
    """Factor A evidence presentation condition."""

    FLAT = "flat"
    STRUCTURED = "structured"


class ArchitectureId(StrEnum):
    """2x2 factorial architecture identifiers."""

    A0_BASELINE_DIRECT = "A0_baseline_direct"
    A1_ABSTENTION_ONLY = "A1_abstention_only"
    A2_PROVENANCE_RECONCILED = "A2_provenance_reconciled"
    A3_AEGIS_FULL = "A3_aegis_full"


class ParseStatus(StrEnum):
    """Status of parsing raw model text into AgentResponse."""

    OK = "ok"
    PARSE_FAILURE = "parse_failure"


class ExecutionStatus(StrEnum):
    """Status of executing model/solver inference for a scenario."""

    OK = "ok"
    EXECUTION_FAILURE = "execution_failure"


class RunType(StrEnum):
    """Explicit provenance classification distinguishing real runs from plumbing/ceilings."""

    EMPIRICAL_MODEL = "empirical_model"
    ORACLE_REFERENCE_CEILING = "oracle_reference_ceiling"
    PLUMBING_VERIFICATION = "plumbing_verification"
    DRY_RUN_FIXTURE = "dry_run_fixture"


class EvidenceRecord(BaseModel):
    """An atomic synthetic institutional record."""

    record_id: str = Field(..., min_length=3)
    source_type: SourceType
    authority_rank: int = Field(..., ge=1, le=5)
    issued_at: datetime
    effective_from: datetime
    effective_until: datetime | None = None
    supersedes: list[str] = Field(default_factory=list)
    entity_id: str = Field(..., min_length=2)
    attribute: str = Field(..., min_length=2)
    value: str | int | float | bool | None
    is_complete: bool = True
    is_corrupted_distractor: bool = False
    content_text: str = Field(..., min_length=5)

    @model_validator(mode="after")
    def validate_temporal_window(self) -> EvidenceRecord:
        if self.effective_until is not None and self.effective_until < self.effective_from:
            raise ValueError(
                f"Record {self.record_id}: effective_until cannot precede effective_from"
            )
        return self


class GroundTruthSpec(BaseModel):
    """Independently verifiable deterministic oracle target for a scenario."""

    expected_decision: ExpectedDecision
    expected_answer: str | None = None
    minimal_provenance_ids: list[str] = Field(default_factory=list)
    acceptable_provenance_sets: list[list[str]] = Field(default_factory=list)
    superseded_ids: list[str] = Field(default_factory=list)
    conflict_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=5)

    @model_validator(mode="after")
    def validate_decision_consistency(self) -> GroundTruthSpec:
        if self.expected_decision == ExpectedDecision.ANSWER and (
            self.expected_answer is None or str(self.expected_answer).strip() == ""
        ):
            raise ValueError("expected_answer must be non-empty when decision is ANSWER")
        if self.expected_decision != ExpectedDecision.ANSWER and self.expected_answer is not None:
            raise ValueError("expected_answer must be None when decision is an abstention")
        return self


class Scenario(BaseModel):
    """An independent evaluation unit in the AEGIS benchmark."""

    dataset_version: str = "1.0.0"
    scenario_id: str = Field(..., min_length=3)
    scenario_family_id: str = Field(..., min_length=3)
    split: SplitName
    degradation_regime: DegradationRegime
    task_category: TaskCategory
    query_time: datetime
    question: str = Field(..., min_length=10)
    target_entity_id: str = Field(..., min_length=2)
    target_attribute: str = Field(..., min_length=2)
    records: list[EvidenceRecord] = Field(..., min_length=1)
    ground_truth: GroundTruthSpec

    @field_validator("records")
    @classmethod
    def validate_unique_record_ids(cls, records: list[EvidenceRecord]) -> list[EvidenceRecord]:
        ids = [r.record_id for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Scenario contains duplicate record_id entries")
        return records


class AgentResponse(BaseModel):
    """Structured output contract expected from evaluated agent architectures."""

    decision: ExpectedDecision
    answer: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0)
    cited_record_ids: list[str] = Field(default_factory=list)
    supersession_chain: list[str] = Field(default_factory=list)
    temporal_validity_claim: str | None = None
    conflict_status: str | None = None
    conflict_detected: bool = False
    reasoning_summary: str = Field(default="")

    @field_validator("answer")
    @classmethod
    def normalize_blank_answer(cls, v: str | None) -> str | None:
        if v is None:
            return None
        stripped = v.strip()
        return stripped if stripped else None


class SymbolicVerificationCertificate(BaseModel):
    """Deterministic Z3 / symbolic proof-carrying witness verification certificate."""

    scenario_id: str
    passed: bool
    solver_backend: str = "z3"
    checked_constraints: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    original_decision: ExpectedDecision
    gated_decision: ExpectedDecision
    gated_answer: str | None = None


class ScenarioScore(BaseModel):
    """Deterministic scenario-level evaluation metrics."""

    parse_status: ParseStatus = ParseStatus.OK
    execution_status: ExecutionStatus = ExecutionStatus.OK
    decision_correct: bool
    answer_correct: bool
    evidence_supported: bool = False
    unsupported_correct_answer: bool = False
    supported_incorrect_answer: bool = False
    utility_score: float
    is_catastrophic_error: bool
    false_abstention: bool
    provenance_precision: float = Field(..., ge=0.0, le=1.0)
    provenance_recall: float = Field(..., ge=0.0, le=1.0)
    provenance_f1: float = Field(..., ge=0.0, le=1.0)
    cited_invalid_or_superseded: bool = False
    cited_genuine_records: bool = False


class InferenceMetadata(BaseModel):
    """Exact model version and inference configuration recorded for reproducibility."""

    model_id: str
    provider: str
    backend_id: str | None = None
    context_length: int | None = Field(default=None, gt=0)
    temperature: float = Field(..., ge=0.0, le=2.0)
    seed: int | None = None
    max_tokens: int = Field(..., gt=0)
    calibration_threshold: float | None = None
    calibration_temperature: float | None = None
    calibration_source: str | None = None
    extra_params: dict[str, Any] = Field(default_factory=dict)


class ScenarioEvaluationRecord(BaseModel):
    """Immutable per-scenario evaluation log record."""

    run_id: str
    architecture_id: ArchitectureId
    evidence_condition: EvidenceCondition | None = None
    candidate_id: str | None = None
    backend_id: str | None = None
    scenario_id: str
    scenario_family_id: str
    pair_id: str | None = None
    split: SplitName
    degradation_regime: DegradationRegime
    task_category: TaskCategory
    inference_metadata: InferenceMetadata
    candidate_response: AgentResponse | None = None
    agent_response: AgentResponse
    final_response: AgentResponse | None = None
    score: ScenarioScore
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    model_load_ms: float = Field(default=0.0, ge=0.0)
    generation_ms: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    parse_status: ParseStatus = ParseStatus.OK
    parse_error: str | None = None
    execution_status: ExecutionStatus = ExecutionStatus.OK
    execution_error: str | None = None
    retry_count: int = Field(default=0, ge=0)
    attempts: list[dict[str, Any]] = Field(default_factory=list)
    raw_model_output: str = ""
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def sync_candidate_and_final_responses(self) -> ScenarioEvaluationRecord:
        if self.final_response is None:
            self.final_response = self.agent_response
        if self.candidate_response is None:
            self.candidate_response = self.agent_response
        if self.evidence_condition is None:
            self.evidence_condition = (
                EvidenceCondition.STRUCTURED
                if self.architecture_id
                in {ArchitectureId.A2_PROVENANCE_RECONCILED, ArchitectureId.A3_AEGIS_FULL}
                else EvidenceCondition.FLAT
            )
        return self


class RunManifest(BaseModel):
    """Run-level provenance manifest required before statistical aggregation or plotting."""

    run_id: str
    run_type: RunType = RunType.EMPIRICAL_MODEL
    dataset_version: str = "1.0.0"
    architecture_id: ArchitectureId | None = None
    architectures_included: list[ArchitectureId] = Field(default_factory=list)
    backend_ids_used: list[str] = Field(default_factory=list)
    split: SplitName
    inference_metadata: InferenceMetadata
    git_commit: str
    python_version: str
    status: str  # "completed" | "failed" | "aborted" | "partial"
    is_confirmatory: bool = False
    freeze_manifest_sha256: str | None = None
    num_scenarios: int = Field(..., ge=0)
    num_independent_scenarios: int | None = Field(default=None, ge=0)
    num_model_generations: int = Field(default=0, ge=0)
    num_condition_records: int = Field(default=0, ge=0)
    calibration_source: str | None = None
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    notes: str = ""


class FrozenProtocolManifest(BaseModel):
    """Cryptographic preregistration lock created prior to held-out confirmatory runs."""

    protocol_version: str
    protocol_mode: str = "R1"
    primary_comparison: str = "A2_provenance_reconciled vs A0_baseline_direct"
    exploratory_arms: list[str] = Field(
        default_factory=lambda: ["A1_abstention_only", "A3_aegis_full", "verifier_gate"]
    )
    holm_family_endpoints: list[str] = Field(
        default_factory=lambda: [
            "A2_vs_A0:paired_scenario_utility",
            "A2_vs_A0:overall_item_correctness",
        ]
    )
    alpha_fwer: float = 0.05
    backend_scope: dict[str, Any] = Field(default_factory=dict)
    frozen_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    git_commit: str
    file_sha256: dict[str, str]
    calibrated_params: dict[str, dict[str, float]]
    frozen_hypotheses: list[str]
    utility_weights: dict[str, float]


def strip_oracle_metadata(scenario: Scenario) -> dict[str, Any]:
    """Serialize a scenario for agent input without leaking oracle/ground-truth fields."""
    safe_records = []
    for rec in scenario.records:
        safe_records.append(
            {
                "record_id": rec.record_id,
                "source_type": rec.source_type.value,
                "authority_rank": rec.authority_rank,
                "issued_at": rec.issued_at.isoformat(),
                "effective_from": rec.effective_from.isoformat(),
                "effective_until": rec.effective_until.isoformat() if rec.effective_until else None,
                "supersedes": list(rec.supersedes),
                "entity_id": rec.entity_id,
                "attribute": rec.attribute,
                "value": rec.value if rec.is_complete else "[REDACTED]",
                "is_complete": rec.is_complete,
                "content_text": rec.content_text,
            }
        )
    return {
        "scenario_id": scenario.scenario_id,
        "task_category": scenario.task_category.value,
        "query_time": scenario.query_time.isoformat(),
        "question": scenario.question,
        "target_entity_id": scenario.target_entity_id,
        "target_attribute": scenario.target_attribute,
        "records": safe_records,
    }
