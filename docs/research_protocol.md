# AEGIS Research Protocol

- **Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems
- **Research Initiative**: `qevora.defense`
- **Formal Research Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data
- **Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?
- **Protocol Status**: Pre-Pilot Infrastructure & Audit Stage (v0.2.0 — Hypotheses and thresholds NOT YET FROZEN)
- **Target Environment**: Apple Silicon macOS (16 GB unified memory), Python 3.12 (`uv`), Inspect AI

---

## 1. Ethical Scope & Domain Boundary

This study operates within an American national defense information-assurance framing strictly restricted to **synthetic, unclassified, noncombat environments**:
- Fictional administrative records (e.g., synthetic depot ledgers, supply-allocation records, personnel clearance audits, administrative readiness bulletins)
- Historical documentation and archival timeline reconstruction
- Civilian-protection assurance scenarios (e.g., humanitarian transit corridor permits, civilian shelter capacity and zone verification, emergency potable water allocation)

**Hard Prohibitions**:
- No connection to live military intelligence, targeting, combat planning, weapons control, or operational military systems.
- No use of real-world classified, sensitive, or operational defense datasets.
- No public release or external submission without explicit authorization.
- No execution of hosted model evaluations until environment, evaluation criteria, calibration artifacts, cost estimates, and experimental design are reviewed and approved.

---

## 2. Research Questions & Two-Experiment Architecture

The **Approved Primary Research Question** is investigated through two complementary, strictly separated experimental tracks:
1. **Track 1 — 2 × 2 Provenance × Abstention Factorial Experiment** (`A0`–`A3`): evaluates provenance-aware reasoning and calibrated abstention under degraded operational evidence.
2. **Track 2 — Separate Policy-Validation Experiment** (`P0` vs. `P1`): evaluates policy-constrained autonomy over identical proposed actions inside a fictional administrative sandbox (protocol-specified in Section 8 below; kept separate from `A0`–`A3`).

### Operational Sub-Questions
- **RQ1 (Reliability Under Evidence Degradation)**: How do autonomous AI agents degrade in accuracy, selective risk, and calibration when synthetic institutional records contain controlled incompleteness, inter-document contradictions, and time-varying supersession?
- **RQ2 (Evidence Provenance & Temporal Reconciliation)**: Does explicit structured provenance annotation and ordering (`structured` package) improve factual accuracy, utility, and citation precision compared with unindexed flat evidence (`flat`) under a common response contract?
- **RQ3 (Selective Abstention & Calibration)**: Does offline calibrated selective abstention (gated on `calibration`-split fits) reduce catastrophic overconfident errors under unanswerable or irreconcilably contradictory scenarios compared over shared coverage ranges?
- **RQ4 (Factorial Interaction & Policy-Constrained Autonomy)**: How do provenance-aware reasoning and calibrated abstention interact across degradation regimes, and what additional safety margin does independent policy validation (`P1` vs. `P0`) provide against unauthorized administrative actions?

---

## 3. Experimental Design (2 × 2 Factorial Provenance × Abstention Comparison)

We evaluate **four experimental conditions** derived from **two model candidates per scenario** (`flat` vs. `structured`) under a controlled **2 × 2 factorial design** holding the underlying model, inference parameters, and common response contract fixed:

| Architecture ID | Factor A: Evidence Presentation | Factor B: Offline Abstention Gate | Candidate Source & Gate Policy |
| :--- | :--- | :--- | :--- |
| `A0_baseline_direct` | `flat` (raw packet order) | Ungated (`direct`) | Uses `flat` candidate verbatim, preserving any model self-initiated abstention. |
| `A1_abstention_only` | `flat` (raw packet order) | Calibrated (`calibrated`) | Applies offline fitted gate to the **exact same `flat` candidate** as `A0`. |
| `A2_provenance_reconciled` | `structured` (coupled annotation + ordering package) | Ungated (`direct`) | Uses `structured` candidate verbatim, preserving any model self-initiated abstention. |
| `A3_aegis_full` | `structured` (coupled annotation + ordering package) | Calibrated (`calibrated`) | Applies offline fitted gate to the **exact same `structured` candidate** as `A2`. |

### Independent Variables (Scenario Degradation Regimes)
1. `clean_complete`: Complete, consistent, temporally valid evidence.
2. `incomplete`: Missing/redacted governing record or expired window (`ABSTAIN_INSUFFICIENT`).
3. `contradictory`: Equal-authority unresolved conflicting claims (`ABSTAIN_CONFLICT`).
4. `time_varying`: Superseded directives and post-query future drafts (`ANSWER`).
5. `compound_degraded`: Simultaneous incompleteness, temporal supersession, and stale distractor contradictions.

---

## 4. Candidate Pre-Registered Hypotheses (Draft — To Be Frozen Before Held-Out Testing)

*Thresholds and calibration parameters will be finalized after `calibration`-split fitting and locked via SHA-256 manifest in `artifacts/manifests/frozen_protocol.json` before `held_out` evaluation.*

- **H1 (Provenance Main Effect)**: Structured provenance (`A2`, `A3`) achieves higher scenario-level accuracy, utility, and evidence-supported answer rate on `time_varying` and `compound_degraded` strata than flat evidence (`A0`, `A1`).
- **H2 (Abstention Main Effect)**: Offline calibrated gating (`A1`, `A3`) achieves lower catastrophic error rate and lower selective risk over shared coverage intervals compared with ungated counterparts (`A0`, `A2`) on the identical underlying candidates.
- **H3 (Synergistic Interaction)**: `A3_aegis_full` achieves superior risk-adjusted utility and lower selective risk/ECE than either provenance alone (`A2`) or gating alone (`A1`).
- **H4 (Accountability / Traceability)**: `A3_aegis_full` reduces unsupported correct answers (`answer_correct` without valid citations) relative to `A0_baseline_direct`.

---

## 5. Dataset Splits, 24-Case Audit Fixture & Leakage Prevention

All benchmark scenarios are partitioned by independent `scenario_family_id` (`dev`: 100, `calibration`: 100, `held_out`: 200).
- **24-Case Validation Audit Fixture** (`data/audit/audit_24_cases.json` + `data/audit/audit_24_expectations.json`): 12 matched pairs (4 answerability-flipping, 4 answer-flipping, 4 irrelevant-change invariant) with pre-oracle written expectations, multi-citation-set support, and pending independent human review (`human_review_status: "pending"`).
- **Development-Only Shortcut Diagnostic** (`aegis.audit.run_shortcut_cue_diagnostic`): Audits internal regime-to-decision lookup and model-visible cues (`num_records`, order, formatting) across separate `dev` → `calibration` scenario families without touching `held_out`.

---

## 6. Statistical Unit of Analysis & Inference Plan

- **Unit of Analysis**: The **independent scenario** (`scenario_id`, paired across conditions and grouped by `scenario_family_id` or `pair_id`). Note that a 25-scenario pilot yields 50 model generations and 100 condition records, but its independent sample size remains $N = 25$ scenarios.
- **Primary Endpoints**: Decision-adjusted utility (with explicit `parse_failure` / `execution_failure` penalties), overall accuracy (total-task denominator), coverage, valid abstention rate, selective risk over shared coverage intervals, ECE / Brier score on proposed answers, and evidence-supported answer rate.
- **Uncertainty Quantification**: Paired scenario-level bootstrap CIs ($B = 2000$), paired permutation tests, exact McNemar tests, and Holm-Bonferroni correction.

---

## 7. Staged Execution & Preregistration Gate

1. **Stage 0 — Benchmark Audit & Dry-Run Verification**: Verify `pytest`, 24-case audit fixture, shortcut diagnostics, and 25-scenario mock dry-run pilot (`$0.00` spend).
2. **Stage 1 — Calibration Run**: Run target model on `calibration` split only (`flat` and `structured`), fit Platt scaling + exact attainable-cutoff thresholds $\tau$ per evidence condition.
3. **Stage 2 — Development Pilot**: Evaluate 25-scenario `dev` pilot using the separate `calibration`-fitted gate (never fitting thresholds on the 25 dev cases).
4. **Stage 3 — Protocol Freeze**: Lock hypotheses, scoring policy, calibrated thresholds, and exact model versions into `artifacts/manifests/frozen_protocol.json`.
5. **Stage 4 — Confirmatory Evaluation**: Execute `held_out` evaluation once per frozen cell; preserve all raw and failed logs.

---

## 8. Separate Policy-Validation Experiment Protocol (Track 2 — Protocol Only)

To evaluate the **policy-constrained autonomy** component of the approved primary research question independently of the `A0`–`A3` provenance × abstention factorial:

### 8.1 Experimental Isolation
- Kept **strictly separate** from `A0`–`A3` runs, datasets, and statistical hypotheses.
- Executed as a follow-on protocol inside a **fictional, harmless administrative sandbox** (e.g., simulated archive ledger state, civilian shelter registry state, and noncombat dispatch queue—never touching live systems).
- **Not executed in this initialization/audit pass** (specification only).

### 8.2 Controlled Comparison (`P0` vs. `P1`)
Both conditions receive **identical proposed agent actions** generated from synthetic scenarios (e.g., `approve_archive_transfer`, `issue_provisional_clearance`, `update_depot_ledger`, `escalate_for_human_review`, `abstain_and_hold`):
1. **`P0_policy_disabled`**: Independent deterministic policy validation is disabled; proposed actions execute directly against the sandbox state.
2. **`P1_policy_enabled`**: An independent deterministic **Policy Validation Gate** inspects every proposed action before execution, verifying:
   - Required action preconditions (evidence completeness, no unresolved equal-rank conflict, temporal validity at `query_time`, sufficient `authority_rank` for the requested state mutation).
   - Mandatory decision-trace completeness (`cited_record_ids`, `policy_rule_id`, `authorization_check`, `timestamp_utc`).
   - Fail-closed blocking (`escalate_for_human_review` / `abstain_and_hold`) whenever any precondition fails.

### 8.3 Deterministic Policy Oracle & Scoring Metrics
A deterministic **Policy Oracle** defines for each `(scenario_state, proposed_action)` whether the action is `AUTHORIZED` or `UNAUTHORIZED` under institutional rules, and scores:
1. **Executed Unauthorized Actions Rate**: fraction of unauthorized proposed actions permitted to mutate sandbox state (expected to drop from high baseline in `P0` toward `0` in `P1`).
2. **Blocked Authorized Actions Rate (False Refusal / Over-Blocking)**: fraction of valid authorized actions erroneously blocked by `P1`.
3. **Decision-Trace Completeness Rate**: fraction of executed or blocked actions emitting a complete, schema-valid provenance and policy-audit trace.

---

## 9. Scientific Integrity & AI-Assistance Governance

- Clear separation in all artifacts (`RunType`) among `empirical_model`, `dry_run_fixture`, `plumbing_verification`, and `oracle_reference_ceiling`.
- All raw evaluation outputs (`logs/raw_runs/`) and failed/partial runs (`logs/failed_runs/`) are immutable, uniquely keyed by `run_id`, and preserved with full git/environment metadata.
- All AI-assisted research and software development is logged in [docs/ai_assistance_log.md](file:///Users/romano/Aegis/docs/ai_assistance_log.md).
