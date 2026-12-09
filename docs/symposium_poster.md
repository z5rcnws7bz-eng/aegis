# AEGIS Symposium Poster Layout (Adaptable Board Draft)

> **Layout Adaptation Note**: No symposium board dimensions are fixed in the repository. This layout uses a **modular 3-column grid** adaptable to standard **48" × 36" landscape**, **36" × 48" portrait**, or **A0 (841 × 1189 mm)** conference posters. Confirmatory panels remain strictly reserved placeholders until independent sign-off, protocol freeze, and held-out execution complete.

---

## Top Banner (Full Width — 100%)

- **Title**: **Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data**
- **Program / Initiative**: **AEGIS** — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)
- **Scope Badge**: *Unclassified • Synthetic Administrative & Civilian-Protection Records • Noncombat Assurance Only*

---

## Column 1 — Research Question & Experimental Design (Width ~33%)

### 1. Approved Primary Research Question
> *"To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?"*

### 2. Why Single-Turn Accuracy Fails Operational Verification
- Institutional records frequently combine **redactions** (`ABSTAIN_INSUFFICIENT`), **equal-rank conflicts** (`ABSTAIN_CONFLICT`), and **temporal supersession** (`ANSWER` using latest valid authority).
- Surface cues can mask brittleness: AEGIS `v2` (`2.0.0`) balances record counts and adds redacted distractors, cutting surface-only shortcut Decision Tree accuracy from `0.73` (`v1`) to `0.46` (`v2`).

### 3. Controlled `2 × 2` Factorial Architecture (`concise_json_512`)
| Condition | Evidence Packet | Gate | Confirmatory Role |
| :--- | :--- | :--- | :--- |
| **`A0_baseline_direct`** | Raw `flat` JSON | Ungated | **Primary Control** |
| **`A1_abstention_only`** | Raw `flat` JSON | Calibrated $\tau$ | Exploratory (Gate collapsed) |
| **`A2_provenance_reconciled`** | **`structured`** (temporal/rank annotations + sort) | Ungated | **Primary Treatment** |
| **`A3_aegis_full`** | `structured` package | Calibrated $\tau$ | Exploratory (Gate collapsed) |

- **Disjoint `v2` Splits**: `dev (25)` | `cal (50)` | `pilot (25)` | `held_out (200 — UNOPENED)`.
- **Hardware Assignment (`60% / 40%` Stratified)**: Paired `flat` + `structured` prompts stay on the same backend (`mac_ollama` `qwen3:4b` @ `4096` ctx vs. `xiaomi_llama_server` `qwen3-1.7b` @ `2048` ctx when `prompt_tokens <= 1472`), with failed calls kept in `N_total` at utility `-1.0`.

---

## Column 2 — Verified Exploratory Pilot Result (Width ~34%)

### 4. Exploratory Pilot (`v2_pilot_calibrated_20261209`, `N = 25` Scenarios — *NOT CONFIRMATORY*)

![EXPLORATORY PILOT ONLY — Not Confirmatory (v2_pilot_calibrated_20261209, N=25)](file:///Users/romano/Aegis/artifacts/figures/exploratory_pilot_v2_summary.png)

- **Key Exploratory Signals** ([v2_pilot_report.json](file:///Users/romano/Aegis/artifacts/pilots/v2_pilot_calibrated_20261209/v2_pilot_report.json)):
  - **Provenance (`A2` vs `A0`)**: At identical `11/25` (`0.440`) coverage, `A2` cut unsupported-among-answered answers from `9/11` (`0.818`) to `4/11` (`0.364`) and selective errors from `6/11` (`0.545`) to `3/11` (`0.273`), raising mean utility from `-0.0096` to `+0.3112`.
  - **Paired `A2 - A0` Uncertainty**: Mean diff `+0.3208`; `B=2000` percentile bootstrap 95% CI `[+0.0480, +0.6480]` (assumes continuous tail behavior of mean diff under i.i.d. sampling) vs. two-sided exact sign-flip permutation `p = 0.1350` (tests sharp Fisher null without parametric tails) and exact McNemar `p = 0.2500` (`3` vs `0`). *Treated strictly as hypothesis-generating exploratory pilot data.*
  - **Calibration & Verifier Negative Findings (*Exploratory*)**: Constant verbalized confidences (`0.95`–`0.99`) collapsed `A1` to `0/25` coverage (`0/0` undefined rates), and a leak-free verifier study (`v2_verifier_fit/val`) remained inconclusive due to `< 6` FIT proposals per stratum and Xiaomi connection drops.

---

## Column 3 — Confirmatory Slot & Safeguards (Width ~33%)

### 5. Primary Confirmatory Result (`v2 held_out`, `N = 200`)
> **`[PLACEHOLDER — RESERVED FOR CONFIRMATORY PRIMARY RESULT: A2_provenance_reconciled vs A0_baseline_direct]`**
> - Pooled `N = 200` Utility Diff (`A2 - A0`), `B=2000` Bootstrap 95% CI, Sign-Flip Permutation `p` (`5000`), Exact McNemar `p`, Holm-Bonferroni `p_adj`, and Shared-Coverage Partial-AURC Diff
> - Separate Stratum Panels: `mac_ollama` (`4B`) vs. `xiaomi_llama_server` (`1.7B`) + `recovery_attempts.jsonl` sensitivity check
> - `[SPACE FOR CONFIRMATORY FIGURE ONCE held_out IS UNLOCKED & VERIFIED]`

### 6. Pre-Freeze Scientific Integrity & Limitations
- **Blinded 24-Case Audit**: [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json) (`blinded_to_oracle: true`, `human_review_status: "pending"`).
- **Pre-Registration Lock**: `frozen_protocol.json` intentionally uncreated until sign-off and backend-scope ratification; Track 2 policy validation (`P0` vs `P1`) runs sequentially after Track 1.
- **Reproducibility**: Scenario-clustered $2\times 2$ OLS SEs, zero listwise deletion of failures, full raw JSONL audit trail (`run_manifest.json`).
