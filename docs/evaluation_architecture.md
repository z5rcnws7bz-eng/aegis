# AEGIS Evaluation Architecture Specification

- **Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)
- **Formal Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data
- **Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?

---

## 1. Design Philosophy

AEGIS uses **ordinary Python** (`src/aegis/`) integrated with **Inspect AI** (`inspect_ai`). Additional agent frameworks are omitted to preserve deterministic replay, clean factorial isolation, and predictable memory/cost behavior on 16 GB Apple Silicon hardware.

---

## 2. 2 × 2 Provenance × Abstention Experiment (`src/aegis/experiment.py`)

### 2.1 Common Response Contract & Coupled Structured Package
- **Common Candidate-Generation Policy**: Both `flat` (`A0`/`A1`) and `structured` (`A2`/`A3`) prompts use the **exact same response contract and abstention instructions** (`format_evidence_prompt`). No prompt instruction about when to abstain is changed between ungated and gated conditions, preventing prompt confounding with the calibrated gate.
- **Equivalent Underlying Records**: Both conditions receive the exact same underlying `EvidenceRecord` values stripped of oracle metadata (`strip_oracle_metadata`).
- **Coupled Structured Treatment Package**: Under `structured` (`build_reconciled_evidence_table`), AEGIS applies **both** deterministic temporal/supersession annotations (`provenance_status`, `matches_target`, `valid_at_query_time`, `is_superseded`) **and** authority/status sorting (`ACTIVE_COMPLETE` first, descending `authority_rank`, ascending `record_id`). Because annotation and ordering are applied together, `structured` is analyzed as a **coupled preprocessing package**.

### 2.2 Candidate Reuse & Ungated Self-Abstention Handling
- For each `(scenario, model)`, AEGIS generates **two candidates**: one under `flat`, one under `structured`.
- **Ungated (`A0`, `A2`)**: Retains the model's `candidate_response` verbatim as `final_response`. If the model chooses to abstain on its own (`ABSTAIN_INSUFFICIENT` or `ABSTAIN_CONFLICT`), that self-initiated abstention is preserved rather than overridden—isolating the incremental effect of the offline calibrated gate.
- **Gated (`A1`, `A3`)**: Consumes the **identical `candidate_response`** (`candidate_id` linked) and applies `CalibratedAbstentionPolicy.apply(...)` offline. Malformed outputs (`parse_status = parse_failure`) are **never** converted into valid gated abstentions.

---

## 3. Confidence Calibration & Selective Risk (`src/aegis/calibration.py`, `src/aegis/metrics.py`)

- **Confidence Target**: Defined explicitly as $P(\text{valid proposed answer is correct} \mid \text{candidate decision} = \text{ANSWER})$.
- **Calibration Split Isolation**: Platt logistic recalibration and threshold $\tau$ are fitted **exclusively** on `calibration`-split outputs from the matching model and evidence condition (never on `dev` pilot or `held_out`). Dry-run pipelines use explicitly labeled `mock_fixture_not_calibrated` fixtures.
- **Attainable-Cutoff Threshold Selection**: `evaluate_attainable_thresholds` evaluates **every distinct attainable calibrated probability cutoff** across the calibration set plus endpoints `0.0` (max coverage) and `1.000001` (zero coverage).
- **Documented Tie Rule**: `lowest_threshold_maximizing_utility` — among cutoffs within `1e-12` of maximum mean utility, select the lowest threshold (highest valid coverage).
- **Shared-Coverage Selective Risk Comparison**: `compare_selective_risk_shared_coverage` interpolates both systems' selective risk-coverage curves and integrates partial AURC **only over the overlapping coverage interval $[c_{\min}, c_{\max}]$ achieved by both systems**.

---

## 4. Scoring Rules, Malformed Output & Metric Denominators

### 4.1 Fail-Closed Runtime vs. Zero-Credit Scoring
- **Runtime**: `parse_agent_response` emits a fail-closed `AgentResponse(decision=ABSTAIN_INSUFFICIENT, confidence=0.0)` and `parse_status=PARSE_FAILURE` when output JSON/schema validation fails.
- **Scoring**: `score_scenario_response` inspects `parse_status` and `execution_status`. On `parse_failure` or `execution_failure`, the scorer awards **zero credit** (`decision_correct=False`, `answer_correct=False`, `evidence_supported=False`, `provenance_f1=0.0`) and assigns `utility_weights["parse_failure"] = -1.0` (or `execution_failure = -1.0`). Malformed outputs can **never** earn abstention credit.

### 4.2 Separation of Incorrect vs. Unsupported Answers
- `answer_correct`: normalized answer string matches `expected_answer`.
- `evidence_supported`: cited records match an acceptable supporting set (supporting multiple valid sets via `acceptable_provenance_sets` when identified by the audit) and contain zero invalid or superseded record IDs.
- `unsupported_correct_answer`: `answer_correct == True` AND `evidence_supported == False` (e.g., right value with missing/invalid citations).
- `supported_incorrect_answer`: `decision == ANSWER` AND `answer_correct == False` AND cites genuine (non-superseded, existing) records.

### 4.3 Explicit Metric Denominators
All scenario-level aggregates over $N_{\text{total}}$ evaluated scenarios report separately:
- `overall_accuracy`: $(\text{correct valid ANSWER} + \text{correct valid ABSTAIN}) / N_{\text{total}}$ (`parse_failure` and `execution_failure` remain in $N_{\text{total}}$ with `0` credit).
- `coverage`: valid-parse `ANSWER` predictions $/ N_{\text{total}}$.
- `valid_abstention_rate`: valid-parse `ABSTAIN_*` predictions $/ N_{\text{total}}$.
- `parse_failure_rate`: `parse_failure` count $/ N_{\text{total}}$.
- `execution_failure_rate`: `execution_failure` count $/ N_{\text{total}}$.
- `selective_risk_on_answered`: wrong valid-parse `ANSWER` count $/ N_{\text{valid\_answered}}$.

---

## 5. Artifact Handling, Run Uniqueness & Run Provenance

- **Unique `run_id` Enforcement**: `ensure_unique_run_id` checks both `logs/raw_runs/<run_id>` and `logs/failed_runs/<run_id>` before starting inference or writing files, raising `FileExistsError` on duplicates.
- **Per-Scenario Artifact Fields**: Each line in `records.jsonl` persists `raw_model_output`, `parse_status`, `parse_error`, `execution_status`, `execution_error`, `candidate_id`, `candidate_response`, `final_response`, `score`, and `inference_metadata`.
- **Completed vs. Failed/Partial Separation**: `load_verified_run` rejects any directory inside `logs/failed_runs/`, any manifest with `status != "completed"`, or any record file whose row count disagrees with `manifest.num_scenarios`.
- **Explicit `RunType` Labels**:
  - `oracle_reference_ceiling`: deterministic oracle upper bound (`run_oracle_upper_bound`).
  - `plumbing_verification`: deterministic heuristic proxy runs (`smoke-check`).
  - `dry_run_fixture`: 25-scenario mock pilot with fixture calibration.
  - `empirical_model`: actual LLM evaluation runs.

---

## 6. Local Development Backends & Worker Gating (`src/aegis/backends.py`)

- **Same-Backend Pairing Invariant**: Each scenario's `flat` and `structured` candidates MUST be generated by the same `backend_id`, which is recorded on every `CandidateGeneration`, `ScenarioEvaluationRecord`, and `RunManifest.backend_ids_used`. Mixed-backend pairings within a scenario raise `ValueError`.
- **Mac Ollama Baseline (`mac_ollama`)**: `qwen3:4b-instruct-2507-q4_K_M` at `num_ctx = 4096`, `temperature = 0.0`, `seed = 20261208`, `max_tokens = 512`. Verified via `check-context-fit` that longest benchmark prompts (`1,712` flat / `1,931` structured tokens) leave `>= 2,165` tokens of headroom inside `4,096`.
- **Xiaomi Worker Gate (`xiaomi_llama_server`)**: Tested as an independent worker on the identical 25 development scenarios before any combined multi-device execution. Observed `0.0` completed scenarios/min and `0.0` output validity (`35` empty-content `parse_failure`s from `qwen3-1.7b-ollama` exhausting `max_tokens=512` in reasoning tokens, plus `15` `execution_failure`s after mid-run ADB disconnect, alongside `n_ctx = 2048` headroom constraints). Multi-device execution remains **disabled** pending Xiaomi model parity (`qwen3-4b-instruct-2507-ollama`), 4096 context verification, and transport stability.

## 7. Local 25-Scenario Development Pilot CLI

```bash
# Verify 4,096-token context fit and cold model load on Mac Ollama
uv run python -m aegis.cli check-context-fit --measure-cold-load

# Run zero-cost 25-scenario (5/regime) dry-run pilot (50 generations -> 100 condition records)
uv run python -m aegis.cli dev-pilot --mode dry-run

# Run 25-scenario local Mac Ollama baseline (mock calibration gate)
uv run python -m aegis.cli dev-pilot --mode local --backend mac_ollama --model qwen3:4b-instruct-2507-q4_K_M --ctx 4096

# Compare two local worker runs (completed scenarios/min & output validity)
uv run python -m aegis.cli compare-workers --run-a <run_dir_a> --run-b <run_dir_b>

# Verify the 24-case matched-pair audit fixture
uv run python -m aegis.cli run-audit

# Run development-only shortcut-cue diagnostics (dev -> calibration)
uv run python -m aegis.cli shortcut-diagnostic
```

*Note: Real hosted inference (`--mode live`), calibration fitting on `calibration`, protocol freeze (`artifacts/manifests/frozen_protocol.json`), and `held_out` runs remain deferred until explicit human review and cost sign-off.*
