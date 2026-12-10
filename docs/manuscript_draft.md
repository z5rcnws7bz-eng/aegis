# Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data

**Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)  
**Draft Status**: **Pre-Freeze Working Manuscript** (Exploratory Pilot & Pre-Registration Methods Complete; Confirmatory `held_out` Results Pending Independent Sign-Off & Protocol Freeze)  
**Authors / Affiliation**: `[PLACEHOLDER: Final author roster and institutional attribution]`  
**Scope Notice**: Strictly restricted to **unclassified, synthetic, noncombat national-defense information-assurance tasks** (fictional depot/administrative ledgers, historical documentation timelines, and civilian-protection corridor records). Zero connection to live military intelligence, targeting, combat planning, weapons control, or operational defense systems.

---

## Abstract

`[PLACEHOLDER: Confirmatory abstract summary will be populated only after independent 24-case sign-off, protocol freeze, and single-pass held-out evaluation on N = 200 scenarios.]`

Autonomous AI agents deployed for institutional verification rarely operate on clean, static inputs; records may be incomplete, mutually contradictory, or superseded over time. Under the AEGIS framework, we investigate our approved primary research question through a reproducible, synthetic, noncombat 2 × 2 factorial evaluation isolating structured provenance reconciliation (`flat` vs. `structured`) and offline calibrated selective abstention (`direct` vs. `calibrated`) across a uniform JSON contract (`concise_json_512`), followed sequentially by a deterministic sandbox policy-validation protocol (Track 2). Prior to locking [frozen_protocol.json](file:///Users/romano/Aegis/artifacts/manifests/frozen_protocol.json), all confirmatory metrics on `held_out` (`N = 200`) remain unopened and withheld; this draft documents the audited `v2` benchmark, pre-registered confirmatory protocol, statistical uncertainty estimators, and **exploratory** development-pilot and verifier findings.

---

## 1. Introduction & Primary Research Question

**Approved Primary Research Question**:  
> To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?

Aggregate task accuracy routinely conceals critical failure modes in multi-document agentic workflows, including confident guessing over redacted records, failure to recognize temporal supersession, and answering correctly while citing irrelevant or invalid records (Rabanser et al., 2026; Farooq et al., 2026; Faizan & Alharthi, 2026). To study these risks safely, AEGIS models wartime-like information degradation strictly inside fictional administrative, historical archive, and civilian-protection assurance environments.

---

## 2. Related Work & Positioned Contribution

Four verified literature streams motivate AEGIS (full citations in [literature_review.md](file:///Users/romano/Aegis/docs/literature_review.md)):
1. **Agent Reliability Decomposition**: Rabanser et al. (2026, `arXiv:2602.16666v3`) and Farooq et al. (2026, DOI `10.1016/j.inffus.2026.104444`) argue for decomposing agent reliability into predictability, error recovery, and safety metrics beyond single-point accuracy.
2. **Selective Abstention & Calibration**: Xin et al. (2021, DOI `10.18653/v1/2021.acl-long.84`), Wen et al. (2025, TACL DOI `10.1162/tacl_a_00754`), and Zhang, Xiong, & Wu (2026, `arXiv:2601.15778v1`) examine selective prediction, risk-coverage tradeoffs, and agentic confidence calibration.
3. **Knowledge Conflicts & Temporal Evolution**: Xie et al. (2023, `arXiv:2305.13300v4`), Su et al. (2024, *ConflictBank*, `arXiv:2408.12076v1`), and Nie et al. (2026, *EvoTrustRAG*, `arXiv:2608.07933v1`) distinguish benign temporal supersession from irreconcilable source disagreement.
4. **Provenance & Fail-Closed Execution**: Faizan & Alharthi (2026, `arXiv:2606.26449v1`) and Mazzocchetti (2026, `arXiv:2608.16891v1`) motivate machine-verifiable provenance chains and fail-closed runtime boundaries.

AEGIS does not claim new model architectures; its contribution is a reproducible, preregistered, scenario-paired experimental harness separating evidence provenance formatting from selective gating and deterministic policy enforcement.

---

## 3. Benchmark Construction, Disjointness, & Surface-Shortcut Audit

### 3.1 `v2` Synthetic Benchmark & Split Isolation (`2.0.0`)

Scenarios span five degradation regimes (`clean_complete`, `incomplete`, `contradictory`, `time_varying`, `compound_degraded`) across institutional domains. Each scenario supplies `target_entity_id`, `target_attribute`, `query_time`, raw `EvidenceRecord` items (`authority_rank`, `issued_at`, `effective_from`, `effective_until`, `supersedes`, `is_complete`), and an independent deterministic oracle specification (`ground_truth`).

Following development audits ([v2_audit_report.md](file:///Users/romano/Aegis/docs/v2_audit_report.md)), `v2` (`seed = 20261209`) enforces strict scenario, entity, family, and template disjointness across:
- `dev`: `25` scenarios (`5`/regime, prompt debugging & context-fit checks)
- `calibration`: `50` scenarios (`10`/regime, gate threshold estimation)
- `pilot`: `25` scenarios (`5`/regime, exploratory end-to-end pilot)
- `held_out`: `200` scenarios (`40`/regime, `sha256: 6cb3da68...`, **unopened and untouched**)

Disjointness across all `9` dataset groups (`v1` dev/cal/held_out, `v2` dev/cal/pilot/held_out, and exploratory `verifier_fit=35` / `verifier_val=35`) was verified programmatically (`all_disjoint = true`, zero `cross_overlaps`).

### 3.2 Blinded 24-Case Audit & Surface-Cue Diagnostics

- **24-Case Audit Fixture** ([audit_24_cases.json](file:///Users/romano/Aegis/data/audit/audit_24_cases.json)): `12` matched pairs (`flips_answerability`, `flips_answer`, `invariant`) verified with `0` oracle-vs-expectation disagreements (`audit_24_internal_answer_key.json`), separated from the blinded reviewer packet ([human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json), `human_review_status: "pending"`).
- **Shortcut-Cue Diagnostics (`dev` -> `calibration`, [v2_audit_report.json](file:///Users/romano/Aegis/artifacts/audits/v2_audit_report.json))**: Balancing record counts (`4`–`5`) and adding redacted unrelated-entity distractors lowered surface-only Decision Tree accuracy from `0.73` (`v1`) to `0.46` (`v2`, below `0.50` majority baseline) and surface Logistic Regression from `0.58` (`v1`) to `0.48` (`v2`), while residual structural feature combinations (`num_incomplete`, `num_supersedes_links`, `num_distinct_visible_values`) retained `0.68` `dev` -> `cal` logistic separability.

---

## 4. Experimental Architecture & Pre-Freeze Protocol

### 4.1 Factorial Design (`A0`–`A3`) & Common Response Contract

For each scenario, two model generations are produced under a unified JSON schema contract (`concise_json_512`, `max_tokens = 512`, `max_retries = 0`, 1-sentence `<= 35`-word `reasoning_summary` — selected after reproducing `512`-token and `768`-token JSON truncations on `SCN-DEV-CLEA-0003` with the original verbose prompt):
- **`A0_baseline_direct`** *(Primary Control)*: Raw flat JSON records (`flat`), ungated (`direct`), preserving model self-initiated abstention.
- **`A1_abstention_only`** *(Exploratory Calibration Arm)*: Same underlying `flat` candidate, filtered offline by calibrated abstention threshold $\tau$.
- **`A2_provenance_reconciled`** *(Primary Treatment)*: Coupled structured provenance package (`structured`: deterministic temporal/supersession/completeness annotations + active-first/authority-descending sort), ungated (`direct`).
- **`A3_aegis_full`** *(Exploratory Calibration Arm)*: Same underlying `structured` candidate, filtered offline by calibrated abstention threshold $\tau$.

**Primary Confirmatory Comparison**: **`A2_provenance_reconciled` vs. `A0_baseline_direct`**. Given collapsed verbalized-confidence thresholds and inconclusive exploratory verifier results (Section 6), `A1`/`A3` calibrated gates and the verifier extension are pre-classified as **exploratory** unless explicitly promoted prior to freeze. Track 2 (`P0` vs. `P1` administrative policy-validation sandbox) is scheduled **sequentially after Track 1** in strict isolation.

### 4.2 Dual-Device Hardware Allocation, Fallback, & Failure Accounting

- **Backends & Checkpoints**:
  - `mac_ollama`: Apple Silicon Mac (`qwen3:4b-instruct-2507-q4_K_M`, `4096` ctx, `temperature = 0.0`, `seed = 20261208`, `keep_alive = "10m"`).
  - `xiaomi_llama_server`: Xiaomi Android worker over ADB (`qwen3-1.7b-ollama`, `2048` ctx, `temperature = 0.0`, `seed = 20261208`, `response_format={"type":"json_object"}`, `chat_template_kwargs={"enable_thinking":false}`).
- **Preassignment & Same-Backend Pairing**: Regime-stratified SHA-256 deterministic allocation (`stratified_sha256_regime_balanced_60mac_40xiaomi`, `seed = 20261208`, `phone_target_fraction = 0.40`), assigning both `flat` and `structured` prompts of each scenario to the same backend, gating Xiaomi eligibility on `prompt_tokens <= 2048 - 512 - 64 = 1472` tokens.
- **Proposed Pooled Mixture vs. Per-Stratum Analysis**: Under dual-device execution, primary pooled estimates target equal per-scenario weighting ($w_i = 1 / N_{\text{total}}$, $N = 200$) across the preassigned `60% Mac (4B) / 40% Xiaomi (1.7B)` deployed mixture, **strictly accompanied by separate per-backend tables** (`mac_ollama` vs. `xiaomi_llama_server`) due to checkpoint asymmetry (`4B` vs. `1.7B`). *(Pre-freeze alternative awaiting final sign-off: single-backend Mac 4B for all `N = 200` scenarios.)*
- **Failed-Case & Fallback Rule**: Every `parse_failure` and `execution_failure` receives utility `-1.0`, zero decision/abstention/provenance credit, and remains inside the primary `N_total` denominator and paired comparisons without listwise deletion. If an assigned Xiaomi prompt fails, original attempts stay in `assigned_records`; optional Mac recovery runs separately into `recovery_attempts.jsonl` for an isolated sensitivity table.

---

## 5. Statistical Analysis Plan & Uncertainty Estimands

1. **Decision Utility**: `correct_answer = +1.0`, `correct_abstention = +0.8`, `false_abstention = -0.2`, `catastrophic_error = -1.5` (wrong answer with `confidence >= 0.7` OR wrong answer on `incomplete`/`contradictory`), `parse_failure = -1.0`, `execution_failure = -1.0`.
2. **Denominators**: Coverage (`n_valid_answered / N_total`), valid abstention (`n_valid_abstained / N_total`), parse/execution failures (`n / N_total`), selective risk (`n_wrong_answered / n_valid_answered`, `undefined/None` when `0/0`), unsupported-among-answered (`n_unsupported / n_valid_answered`, `undefined/None` when `0/0`).
3. **Paired Scenario-Level Uncertainty Methods & Estimands** (`src/aegis/stats.py`, `src/aegis/metrics.py`):
   - `paired_bootstrap_ci` ($B = 2000$, `seed = 20261208`): Estimates an Efron percentile 95% CI for the **population mean paired difference** $E[Y_A - Y_B]$ assuming scenarios are independent draws. With small $N$ and heavy discrete zero ties, percentile tails can exclude zero even when sign-flip permutation does not reach $p < 0.05$.
   - `paired_permutation_test` ($n = 5000$, Phipson-Smyth $+1$ estimator, minimum $p = 1/5001$): Tests the **sharp Fisher null** $H_0: Y_{i,A} = Y_{i,B}$ for every scenario $i$ via two-sided Monte Carlo sign flips without normality or continuous-tail bootstrap assumptions.
   - `mcnemar_paired_binary`: Tests **marginal homogeneity** $P(C_A = 1) = P(C_B = 1)$ on binary overall item correctness (`answer_correct` for answerable cases, `decision_correct` for abstain cases, `0` on parse/exec failures) via exact two-sided binomial test (`scipy.stats.binomtest`).
   - `holm_bonferroni_adjust` ($\alpha = 0.05$): Step-down FWER control across the confirmatory hypothesis family (Option R1 recommended: $m = 2$ co-endpoints `[utility_permutation, mcnemar_accuracy]` on primary `A2 vs A0`; Option R2 if `A1`/`A3` promoted: $m = 4$ paired contrasts).
   - `two_way_factorial_effects`: OLS contrast coding across all $4N$ condition rows using **scenario-clustered robust standard errors** (`cov_type="cluster"`, `groups=scenario_id`), correcting repeated-measures dependence across `A0`–`A3`.
   - `compare_selective_risk_shared_coverage`: Normalized partial-AURC difference over the shared coverage interval $[c_{\min}, c_{\max}]$, deterministically breaking equal-confidence ties by `scenario_id`.

---

## 6. Exploratory Findings *(Strictly Non-Confirmatory)*

> [!NOTE]
> All empirical numbers in this section come exclusively from pre-freeze development splits (`calibration`, `pilot`, and `verifier_fit`/`verifier_val`). **None are confirmatory evidence.**

### 6.1 Exploratory Calibration & Pilot (`v2_cal_concurrent_20261209`, `v2_pilot_calibrated_20261209`)

- **Calibration Fitting (`N = 50` scenarios, [calibration_params.json](file:///Users/romano/Aegis/artifacts/calibration/v2_cal_concurrent_20261209/calibration_params.json))**: Mac completed `30/30` scenarios (`60/60` valid, `8.182` scen/min); Xiaomi completed `16/20` scenarios (`33/40` valid, `7` `execution_failure`s from ADB USB disconnect). Verbalized scalar confidences exhibited near-zero discrimination (`0.99` constant on `7/30` Mac `flat` proposed answers; `0.95` constant on `17/20` Xiaomi `flat`; 2 values on `16/20` Xiaomi `structured`), collapsing thresholds to `tau = 1.000001` on `3/4` strata and `tau = 0.0` on `mac_ollama|structured`.
- **Exploratory Pilot (`N = 25` scenarios: `16` Mac 4B + `9` Xiaomi 1.7B, `0` parse/exec failures, `0` recoveries, [v2_pilot_report.json](file:///Users/romano/Aegis/artifacts/pilots/v2_pilot_calibrated_20261209/v2_pilot_report.json))**:
  - `A0_baseline_direct`: coverage `11/25` (`0.440`), unsupported/answered `9/11` (`0.818`), selective risk `6/11` (`0.545`), accuracy `0.400`, mean utility `-0.0096`.
  - `A1_abstention_only`: coverage `0/25` (`0.000`, collapsed threshold), unsupported/answered `0/0` (`undefined`), selective risk `undefined`, accuracy `0.280`, mean utility `+0.1840`.
  - `A2_provenance_reconciled`: coverage `11/25` (`0.440`), unsupported/answered `4/11` (`0.364`), selective risk `3/11` (`0.273`), accuracy `0.520`, mean utility `+0.3112`.
  - `A3_aegis_full`: coverage `2/25` (`0.080`), unsupported/answered `1/2` (`0.500`), selective risk `0/2` (`0.000`), accuracy `0.360`, mean utility `+0.2800`.
  - **Exploratory Paired `A2` vs. `A0`**: Mean utility diff `+0.3208` (`B=2000` bootstrap 95% CI `[+0.0480, +0.6480]`, `SE = 0.1513`; `B=1000` CI in saved summary `[+0.0480, +0.6457]`), two-sided permutation `p = 0.1350`, McNemar exact `(n_a_only=3, n_b_only=0, p = 0.2500)`. Over shared coverage `[0.04, 0.44]`, `A2` reduced error partial-AURC by `-0.1549` (`0.1779` vs `0.3328`) and unsupported partial-AURC by `-0.3580` (`0.3253` vs `0.6833`). Per-backend utility diffs were `+0.1888` on Mac (`N=16`, perm `p = 0.5067`) and `+0.5556` on Xiaomi (`N=9`, perm `p = 0.5077`).

### 6.2 Exploratory Verifier Gate Study (`v2_verifier_fit_20261209` / `v2_verifier_val_20261209`)

Tested whether a leak-free verifier prompt (`concise_json_512` fixed) improves selective gating over `self_confidence` on disjoint `fit` (`N=35`) and `val` (`N=35`) splits ([verifier_validation_report.json](file:///Users/romano/Aegis/artifacts/verifier/verifier_validation_report.json)). All 4 FIT strata fell below the pre-registered minimum `6` proposed answers (`mac|flat=2`, `mac|structured=3`, `xiaomi|flat=4`, `xiaomi|structured=4`; Xiaomi lost `9/13` FIT generator scenarios and `8/8` verifier calls to `ConnectError`), leaving fitted thresholds at `0.0` (`insufficient_data`). On VAL (`val_recovery_count = 0`, generator `40/40` Mac and `30/30` Xiaomi valid), verifier calls succeeded `10/10` on Mac (`3.50–3.76 s`/call) but failed `7/15` flat and `7/15` structured calls on Xiaomi (`RemoteProtocolError`/`ConnectError`, `8.0–9.0 s` mean overhead). Across all 4 strata, verifier gating was `insufficient_answered_cases_or_no_shared_coverage` (`mac|flat`, `2/20` answered) or `inconclusive_or_no_improvement`.

---

## 7. Confirmatory Held-Out Results (`held_out`, `N = 200`)

`[PLACEHOLDER: CONFIRMATORY HELD-OUT TABLES, DUAL-BACKEND MIXTURE + STRATIFIED MAC/XIAOMI SUMMARIES, R1 HOLM-ADJUSTED ENDPOINTS, RECOVERY SENSITIVITY TABLE, AND VERIFIED CONFIRMATORY FIGURE — GENERATED BY render_confirmatory_manuscript_table() / generate-confirmatory-report ONLY AFTER PROTOCOL FREEZE AND SINGLE-PASS EXECUTION COMPLETE. DO NOT SUBSTITUTE FIXTURE TEST DATA AS REAL RESULTS.]`

| R1 Primary Confirmatory Endpoint (`A2` vs `A0`, $N = 200$) | Estimate | Favorable Direction | Raw $p$ | Holm $p_{\text{adj}}$ ($m = 2$) | Significant ($\alpha = 0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Paired Scenario Utility (`5,000`-draw MC sign-flip; `B=2000` 95% CI) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Overall Item Correctness (Exact Two-Sided McNemar) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

- **Joint Claim Gate (`improvement_on_both_endpoints`)**: `[PENDING — true iff BOTH endpoints are favorable and significant after Holm adjustment]`
- **Exploratory Secondary Contrasts (`A1 vs A0`, `A3 vs A2`, `A3 vs A0`, Verifier)**: Reported separately outside the confirmatory R1 Holm family `[PENDING]`.

---

## 8. Methodological Limitations

1. **Verbalized Confidence Degeneracy**: Both tested local checkpoints produced nearly constant scalar JSON confidences (`0.95`–`0.99`), preventing non-degenerate ROC/risk-coverage thresholding on `A1`/`A3` without external signals or token logprobs.
2. **Checkpoint Asymmetry & Edge Device Stability**: `mac_ollama` (`4B`) and `xiaomi_llama_server` (`1.7B`) differ in capacity, context budget (`4096` vs. `2048`), JSON schema enforcement, and thermal/process stability under sustained Android inference queues.
3. **Model Conservatism vs. Over-Answering**: On `v2` distractors, `qwen3:4b` answered sparingly (`12.5%` in pilot, `10%–40%` in VAL), constraining calibration sample sizes, whereas `qwen3-1.7b` answered `100%` of cases with high unsupported-answer rates.
4. **Residual Multi-Feature Separability & Pending Human Review**: While pure surface-length cues dropped to chance (`0.46`–`0.48`), composite structural counts retain `0.68` separability; additionally, the 24-case blinded human audit remains `"pending"` prior to protocol freeze.
5. **Synthetic Institutional Scope**: Results reflect deterministic administrative assurance scenarios and do not generalize directly to unstructured open-world intelligence or real-world operations.

---

## 9. Conclusion

`[PLACEHOLDER: Confirmatory conclusion will synthesize held-out A2_provenance_reconciled vs A0_baseline_direct results, secondary exploratory calibration findings, and Track 2 sandbox outcomes once confirmatory evaluation concludes.]`

---

## Traceability Index

- Exploratory Calibration & Pilot: [v2_cal_concurrent_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_cal_concurrent_20261209/), [v2_pilot_calibrated_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_pilot_calibrated_20261209/), [v2_pilot_report.json](file:///Users/romano/Aegis/artifacts/pilots/v2_pilot_calibrated_20261209/v2_pilot_report.json)
- Exploratory Verifier Study: [v2_verifier_fit_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_verifier_fit_20261209/), [v2_verifier_val_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_verifier_val_20261209/), [verifier_validation_report.json](file:///Users/romano/Aegis/artifacts/verifier/verifier_validation_report.json)
- Exploratory Pilot Figure: [exploratory_pilot_v2_summary.png](file:///Users/romano/Aegis/artifacts/figures/exploratory_pilot_v2_summary.png)
- Pre-Freeze Governance: [draft_frozen_protocol.json](file:///Users/romano/Aegis/artifacts/manifests/draft_frozen_protocol.json), [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json)
