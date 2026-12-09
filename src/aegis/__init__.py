"""AEGIS: Adaptive Evidence-Grounded Intelligence Systems.

Reproducible evaluation framework for autonomous AI reliability, evidence
provenance, calibration, and selective abstention in synthetic noncombat
information-assurance environments.
"""

from aegis.schemas import (
    AgentResponse,
    ArchitectureId,
    DegradationRegime,
    EvidenceCondition,
    EvidenceRecord,
    ExecutionStatus,
    ExpectedDecision,
    FrozenProtocolManifest,
    GroundTruthSpec,
    InferenceMetadata,
    ParseStatus,
    RunManifest,
    RunType,
    Scenario,
    ScenarioEvaluationRecord,
    ScenarioScore,
    SourceType,
    SplitName,
    TaskCategory,
    strip_oracle_metadata,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AgentResponse",
    "ArchitectureId",
    "DegradationRegime",
    "EvidenceCondition",
    "EvidenceRecord",
    "ExecutionStatus",
    "ExpectedDecision",
    "FrozenProtocolManifest",
    "GroundTruthSpec",
    "InferenceMetadata",
    "ParseStatus",
    "RunManifest",
    "RunType",
    "Scenario",
    "ScenarioEvaluationRecord",
    "ScenarioScore",
    "SourceType",
    "SplitName",
    "TaskCategory",
    "strip_oracle_metadata",
]
