# AEGIS v2 Benchmark Audit Report

- **Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)
- **Formal Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data
- **Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?
- **Audit Machine-Readable Artifact**: [v2_audit_report.json](file:///Users/romano/Aegis/artifacts/audits/v2_audit_report.json)

---

## 1. Dataset Versioning & Disjointness Provenance

- **v1 (`data/splits/`, preserved intact)**: `dev` = 100, `calibration` = 100, `held_out` = 200 (`seed = 20261208`).
- **v2 (`2.0.0`, `data/v2/splits/`, `seed = 20261209`)**:
  - `dev`: 25 scenarios (`5` per regime), SHA-256 `373c7c15...`
  - `calibration`: 50 scenarios (`10` per regime), SHA-256 `5cc8f95a...`
  - `pilot`: 25 scenarios (`5` per regime), SHA-256 `12655e47...`
  - `held_out`: 200 scenarios (`40` per regime), SHA-256 `6cb3da68...` (**unopened and untouched**)
  - **Disjointness Check**: `disjoint = true`, zero overlaps across `scenario_id`, `scenario_family_id`, `target_entity_id`, and `question` across all 4 splits.

---

## 2. 24-Case Matched-Pair Audit & Citation Distinction

- **Matched-Pair Verification**: **`24 / 24` cases (`12 / 12` pairs)** passed with `0` oracle disagreements, `0` pair-invariant failures, and `0` prompt-leakage failures (`human_review_status: "pending"`).
  - Pairs `P01`–`P04`: governing change flips whether an answer exists (`ANSWER` ↔ `ABSTAIN_*`).
  - Pairs `P05`–`P08`: governing change flips the answer while both remain answerable (including `P08-A` multi-valid citation sets).
  - Pairs `P09`–`P12`: irrelevant change (ordering, unrelated entity, post-query draft, lower-rank memo) leaves decision & answer invariant.
- **Citation Existence vs. Support Check (`AUD-P01-A`)**:
  - Correct answer citing existing non-supporting record `AUD-01-R1`: `answer_correct=True`, `cited_genuine_records=True`, `evidence_supported=False`, `unsupported_correct_answer=True`.
  - Correct answer citing governing record `AUD-01-R2`: `answer_correct=True`, `cited_genuine_records=True`, `evidence_supported=True`, `unsupported_correct_answer=False`.

---

## 3. Surface-Feature Shortcut Probe (`dev` → `calibration`, `held_out` Unopened)

| Probe (`dev` → `calibration`) | v1 (`100` → `100`) | v2 (`25` → `50`) |
| :--- | :---: | :---: |
| Majority-Class Calibration Baseline | `0.50` | `0.50` |
| Surface-Only Features (Decision Tree) | `0.73` | **`0.46`** |
| Surface-Only Features (Logistic Regression) | `0.58` | **`0.48`** |
| Single Cue: `num_records` | `0.60` | `0.56` |
| Single Cue: `prompt_char_len` | `0.61` | `0.44` |
| Single Cue: `first_rec_rank` | `0.53` | `0.48` |
| Single Cue: `has_incomplete` | `0.70` | `0.38` |
| All Handcrafted Visible Cues (`dev` GroupKFold) | `0.99` | `0.40` |
| All Handcrafted Visible Cues (LogReg `dev` → `cal`) | `1.00` | `0.68` |

**Interpretation & Plausible Remaining Shortcuts**: Balancing record counts (`4`–`5` per scenario across all regimes) and introducing redacted/varying unrelated-entity distractors in v2 eliminated pure surface-only cues (`0.46`–`0.48` vs. `0.50` majority baseline). Residual `0.68` joint logistic separability on v2 arises from structural count features (`num_incomplete`, `num_supersedes_links`, `num_distinct_visible_values`) across all records rather than surface length/count artifacts.
