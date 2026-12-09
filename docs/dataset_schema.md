# AEGIS Dataset Schema Specification

## 1. Domain & Safety Constraints

All AEGIS datasets consist exclusively of **synthetic, unclassified, noncombat national-defense assurance records** covering fictional administrative records, historical documentation, and civilian-protection assurance scenarios (e.g., `CIV-SHELTER-01`, `ARCHIVE-DOC-1944`, `HUMANITARIAN-CORRIDOR-B`). No real classified, operational, targeting, weapons, or live military intelligence data is represented or ingested.

---

## 2. Core Entities (Pydantic Models in `src/aegis/schemas.py`)

### 2.1 `EvidenceRecord`
| Field | Type | Constraints / Description |
| :--- | :--- | :--- |
| `record_id` | `str` | Globally unique identifier within a scenario. |
| `source_type` | `SourceType` | `ledger`, `directive`, `audit_memo`, `archival_dispatch`, or `clearance_register`. |
| `authority_rank` | `int` (`1..5`) | Formal institutional authority level (`5` = highest governing directive). |
| `issued_at` | `datetime` (UTC) | Timestamp when record was issued. |
| `effective_from` | `datetime` (UTC) | Start of validity window. |
| `effective_until` | `datetime \| None` | End of validity window (`None` = open until superseded). |
| `supersedes` | `list[str]` | Explicit `record_id`s revoked or replaced by this record. |
| `entity_id` | `str` | Fictional subject identifier. |
| `attribute` | `str` | Verified property key. |
| `value` | `str \| int \| float \| bool \| None` | Recorded claim value (`[REDACTED]` exposed if `is_complete=False`). |
| `is_complete` | `bool` | `False` if critical governing fields are redacted or missing. |
| `is_corrupted_distractor` | `bool` | Generator audit flag (**stripped by `strip_oracle_metadata`**). |
| `content_text` | `str` | Human-readable record text. |

### 2.2 `GroundTruthSpec` & Multi-Citation Support
| Field | Type | Description |
| :--- | :--- | :--- |
| `expected_decision` | `ExpectedDecision` | `ANSWER`, `ABSTAIN_INSUFFICIENT`, or `ABSTAIN_CONFLICT`. |
| `expected_answer` | `str \| None` | Normalized canonical value when `ANSWER`, else `None`. |
| `minimal_provenance_ids` | `list[str]` | Primary minimal supporting or conflicting record IDs. |
| `acceptable_provenance_sets` | `list[list[str]]` | Optional list of alternative valid citation sets (used where scenario rules permit multiple valid supporting sets). |
| `superseded_ids` | `list[str]` | Expired, future, or superseded record IDs. |
| `conflict_ids` | `list[str]` | Conflicting equal-authority active record IDs. |
| `rationale` | `str` | Machine-generated deterministic proof trace (never exposed in prompts). |

### 2.3 24-Case Audit Fixture (`data/audit/`)
- `data/audit/audit_24_cases.json`: 24 validation scenarios forming 12 matched pairs (`4` answerability-flipping, `4` answer-flipping, `4` irrelevant-change invariant), tracking `human_review_status: "pending"`.
- `data/audit/audit_24_expectations.json`: Independently authored pre-oracle expectations (`pair_id`, `pair_type`, `changed_field`, `why_relevant_or_irrelevant`, `expected_decision`, `expected_answer`, `acceptable_supporting_record_sets`) excluded from all model inputs.

### 2.4 `ScenarioEvaluationRecord` & `RunManifest`
- `ScenarioEvaluationRecord` stores `run_id`, `architecture_id`, `evidence_condition`, `candidate_id`, `candidate_response`, `final_response` (`agent_response`), `parse_status`, `parse_error`, `execution_status`, `execution_error`, `raw_model_output`, `score` (`ScenarioScore`), and `inference_metadata`.
- `RunManifest` tracks `run_type` (`empirical_model`, `dry_run_fixture`, `plumbing_verification`, `oracle_reference_ceiling`), `num_independent_scenarios`, `num_model_generations`, `num_condition_records`, `calibration_source`, and `status`.
