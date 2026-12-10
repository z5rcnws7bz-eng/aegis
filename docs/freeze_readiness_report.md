# AEGIS Confirmatory Freeze-Readiness & Statistical Audit Report

**Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)  
**Formal Research Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data  
**Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?  
**Primary Confirmatory Comparison**: `A2_provenance_reconciled` vs. `A0_baseline_direct` (structured provenance package vs. flat packet).  
**Verifier Study Status**: `EXPLORATORY_ONLY` (excluded from confirmatory gating; documented in [verifier_validation_report.md](file:///Users/romano/Aegis/docs/verifier_validation_report.md)).

> [!IMPORTANT]
> **Confirmatory Execution Boundary Maintained**: `human_review_status` remains `"pending"`, [frozen_protocol.json](file:///Users/romano/Aegis/artifacts/manifests/frozen_protocol.json) does **not** exist, and [held_out.jsonl](file:///Users/romano/Aegis/data/v2/splits/held_out.jsonl) has not been loaded for prompts or inference.

---

## 1. Blinded 24-Case Human-Review Audit Packet

Earlier packet drafts leaked `written_expectation`, `oracle_output`, and answer-revealing rationales directly in the reviewer table/JSON. This was fixed in [freeze_package.py](file:///Users/romano/Aegis/src/aegis/freeze_package.py):

- **Blinded Reviewer Packet JSON**: [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json) (`packet_version: "2.0.0-blinded"`, `human_review_status: "pending"`, `blinded_to_oracle: true`, `24` cases / `12` pairs).
- **Blinded Reviewer Markdown Summary**: [human_review_packet_24_cases.md](file:///Users/romano/Aegis/docs/human_review_packet_24_cases.md).
- **Separate Post-Review Reconciliation Key**: [audit_24_internal_answer_key.json](file:///Users/romano/Aegis/artifacts/audits/audit_24_internal_answer_key.json) (not exposed to the reviewer packet; used solely after sign-off via `reconcile_human_review_packet`).
- **Automated Blinding Verification (`verify-reviewer-packet`)**: Passed with `blinded: true`, `leaked_keys: []`, `unredacted_incomplete: []`, and `leaked_md_tokens: []` (redacted `is_complete=false` values masked as `"[REDACTED]"`).

---

## 2. Exploratory Paired Statistics Reproduction & Uncertainty Audit (`v2_pilot_calibrated_20261209`)

Reproduced directly from [records.jsonl](file:///Users/romano/Aegis/logs/raw_runs/v2_pilot_calibrated_20261209/records.jsonl) (`25` scenarios pooled; `16` Mac 4B, `9` Xiaomi 1.7B):

### 2.1 Reproduced Exploratory Contrasts (`n_resamples=2000` / `1000`, `n_permutations=5000`, `seed=20261208`)

| Scope (`N`) | Contrast | Mean Utility Diff | 95% Bootstrap CI (`B=2000` / `B=1000`) | Perm `p` (`5000`) | McNemar `(n_a_only, n_b_only, p)` | Shared-Cov Risk Diff (Err / Unsup) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pooled (`25`)** | **`A2` vs `A0`** | `+0.3208` | `[+0.0480, +0.6480]` / `[+0.0480, +0.6457]` | `0.1350` | `(3, 0, 0.2500)` | `-0.1549` / `-0.3580` (`[0.04, 0.44]`) |
| **Pooled (`25`)** | `A1` vs `A0` | `+0.1936` | `[-0.2113, +0.6345]` / `[-0.2113, +0.6336]` | `0.3893` | `(2, 5, 0.4531)` | `None` / `None` (no shared cov) |
| **Pooled (`25`)** | `A3` vs `A2` | `-0.0312` | `[-0.3840, +0.3755]` / `[-0.3841, +0.3448]` | `0.8256` | `(2, 6, 0.2891)` | `0.0000` / `+0.7500` (`[0.04, 0.08]`) |
| **Pooled (`25`)** | `A3` vs `A0` | `+0.2896` | `[-0.1136, +0.7096]` / `[-0.1152, +0.6858]` | `0.1898` | `(3, 4, 1.0000)` | `-0.2500` / `+0.5000` (`[0.04, 0.08]`) |
| **Mac 4B (`16`)** | `A2` vs `A0` | `+0.1888` | `[0.0000, +0.4912]` / same | `0.5067` | `(1, 0, 1.0000)` | `-0.2500` / `+0.5000` (`[0.0625, 0.125]`) |
| **Xiaomi 1.7B (`9`)** | `A2` vs `A0` | `+0.5556` | `[0.0000, +1.3889]` / `[0.0000, +1.1181]` | `0.5077` | `(2, 0, 0.5000)` | `+0.0433` / `-0.6217` (`[0.1111, 1.00]`) |

### 2.2 Estimand & Implementation Findings in [stats.py](file:///Users/romano/Aegis/src/aegis/stats.py), [calibrated_pilot.py](file:///Users/romano/Aegis/src/aegis/calibrated_pilot.py), and [metrics.py](file:///Users/romano/Aegis/src/aegis/metrics.py)

1. **`paired_bootstrap_ci`**: Estimand is Efron percentile 95% CI on mean paired scenario difference $E[Y_A - Y_B]$. *Code audit finding*: `calibrated_pilot.py` previously hardcoded `n_resamples=1000` instead of the `study_config.yaml` value `2000` (now updated to `2000`, `seed=20261208`). On `N=25` pooled `A2 vs A0`, the discrete heavy-zero difference distribution yields a 95% bootstrap CI excluding zero (`[+0.0480, +0.6480]`) while the 5,000-draw Monte Carlo two-sided sign-flip permutation test yields `p = 0.1350`, showing why percentile CIs alone at small $N$ should be reported alongside permutation p-values.
2. **`paired_permutation_test`**: Estimand is sharp Fisher null $H_0: Y_{i,A} = Y_{i,B}$ via Phipson-Smyth $+1$ Monte Carlo sign-flips (`n=5000`, min $p = 1/5001$). Added `-1e-12` tolerance to prevent floating-point cancellation from dropping exact equality ties; wired into `_paired_comparison` and [confirmatory.py](file:///Users/romano/Aegis/src/aegis/confirmatory.py).
3. **`mcnemar_paired_binary`**: Estimand is marginal homogeneity of `_overall_item_correct` (`answer_correct` for `ANSWER` ground truth, `decision_correct` for abstain ground truth, `0` on parse/exec failures) via exact two-sided binomial test (`scipy.stats.binomtest`). Appropriate for small discordant counts (e.g., `(3, 0) -> p = 0.25`).
4. **`holm_bonferroni_adjust`**: Step-down FWER adjustment. Under **`R1`** ([confirmatory.py](file:///Users/romano/Aegis/src/aegis/confirmatory.py)), the confirmatory Holm family contains **strictly $m = 2$ tests for `A2 vs A0`**: (1) paired scenario utility (5,000-draw MC sign-flip permutation) and (2) overall item correctness (exact two-sided McNemar binomial). Exploratory `A1`/`A3` contrasts and the verifier study are excluded from R1's Holm family. Each endpoint is reported separately, and a joint claim (`improvement_on_both_endpoints`) is reserved strictly for when both endpoints show favorable direction and Holm-adjusted $p < 0.05$.
5. **`two_way_factorial_effects`**: *Critical bug fixed*: previously ran `sm.OLS(...).fit(cov_type="HC3")` treating all $4N$ condition rows as independent despite within-scenario repeated measures and shared `flat`/`structured` candidates. Updated to support `cluster_ids` (`cov_type="cluster", cov_kwds={"groups": scenario_ids}`), enforced in confirmatory analysis.
6. **`compare_selective_risk_shared_coverage`**: Estimand is normalized partial-AURC difference over shared achieved coverage $c = k / N_{\text{total}}$. *Note*: tied confidence values are deterministically broken by `scenario_id` (`(-confidence, scenario_id)`); under degenerate constant confidence (`0.99`), within-tie curve slope depends on `scenario_id` ordering.

---

## 3. Draft Manifest Lock Review & Unresolved Blockers

Reviewed [draft_frozen_protocol.json](file:///Users/romano/Aegis/artifacts/manifests/draft_frozen_protocol.json) and updated [freeze.py](file:///Users/romano/Aegis/src/aegis/freeze.py), [freeze_package.py](file:///Users/romano/Aegis/src/aegis/freeze_package.py), and [confirmatory.py](file:///Users/romano/Aegis/src/aegis/confirmatory.py) to close code-level missing locks:

- **Now Locked in Draft & Confirmatory Code**:
  - `freeze.py` now hashes `v2` datasets (`calibration.jsonl`, `pilot.jsonl`, `held_out.jsonl`), `configs/cost_model.yaml`, and all `src/aegis/*.py` modules alongside protocol docs.
  - `backend_assignment_policy`: locks exact `preassignment_seed = 20261208`, `phone_target_fraction = 0.40`, `stratified_sha256_regime_balanced_60mac_40xiaomi`, eligibility formula `prompt_tokens <= ctx - max_tokens - 64`, same-backend pairing, and explicit **proposed confirmatory roles + target mixture (`60% Mac 4B / 40% Xiaomi 1.7B` with equal per-scenario weighting $w_i = 1/N_{\text{total}}$ + mandatory separate Mac/Xiaomi tables; Mac-only $N=200$ listed as pre-freeze alternative)**.
  - `fallback_and_failed_case_policy`: locks `max_retries = 0`, `timeout_seconds = 180.0`, Mac recovery logging solely in `recovery_attempts.jsonl`, and primary fail-closed retention (all `parse_failure` / `execution_failure` cases remain inside `N_total = 200` at utility `-1.0` and inside paired tests without listwise deletion).
  - `models_and_inference_settings`: locks `keep_alive = "10m"`, `mac_ollama.json_mode_enforced = false`, `xiaomi_llama_server.extra_params`, and `catastrophic_confidence_threshold = 0.7`.
  - `calibration_and_exploratory_thresholds` & `statistical_analysis_plan`: recommends keeping `A1`/`A3` collapsed gates (`1.000001` / `0.0`) and `verifier_study` strictly **`EXPLORATORY_ONLY`** (`Option R1`: `m = 2` Holm co-endpoints `[utility_permutation, mcnemar_accuracy]` on `A2 vs A0`; `Option R2`: `m = 4` contrasts if `A1`/`A3` promoted before freeze), and locks **Track 2 (`P0` vs `P1`) strictly sequential after Track 1**.
- **Reviewer Reconciliation Command (Ready for Post-Sign-Off Verification)**:
  - `uv run python -m aegis.cli verify-reviewer-packet` (confirms zero leaked expectations/oracle answers)
  - `uv run python -m aegis.cli reconcile-reviewer-packet` (reconciles signed [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json) against [audit_24_internal_answer_key.json](file:///Users/romano/Aegis/artifacts/audits/audit_24_internal_answer_key.json))
- **Deliverables Linked**:
  - Working Manuscript Draft: [manuscript_draft.md](file:///Users/romano/Aegis/docs/manuscript_draft.md)
  - Adaptable Symposium Poster Draft & Verified Exploratory Figure: [symposium_poster.md](file:///Users/romano/Aegis/docs/symposium_poster.md) & [exploratory_pilot_v2_summary.png](file:///Users/romano/Aegis/artifacts/figures/exploratory_pilot_v2_summary.png)
- **Unresolved Items Preventing Freeze Even After Human Sign-Off**:
  1. `human_review_status` is `"pending"` on [human_review_packet_24_cases.json](file:///Users/romano/Aegis/artifacts/audits/human_review_packet_24_cases.json) (must be independently reviewed and `"approved"`).
  2. Clean local Git snapshot must be maintained/committed at the exact frozen state so `frozen_protocol.json` binds to the active commit SHA.
  3. **Confirmatory backend scope lock (`PROPOSED_PENDING_APPROVAL`)**: ratify dual-worker `60% Mac 4B / 40% Xiaomi 1.7B` deployed mixture + separate strata tables vs. Mac-only `4B` (`N = 200`).
  4. **Gate (`A1`/`A3`) & Holm family lock**: ratify keeping `A1`/`A3` collapsed verbalized gates exploratory (`Option R1`, `m = 2` Holm co-endpoints on `A2 vs A0`) vs. running all 4 arms confirmatory (`Option R2`, `m = 4` contrasts).
  5. **Track 2 scheduling sign-off**: ratify sequential execution of Track 2 (`P0` vs `P1` sandbox) following Track 1 completion.

---

## 4. Synthetic-Fixture Freeze & Confirmatory Runner Dry-Run

Executed `uv run python -m aegis.cli dry-run-confirmatory --dry-run-id confirmatory_fixture_dry_20261209` against synthetic fixtures inside isolated sandbox [confirmatory_fixture_dry_20261209](file:///Users/romano/Aegis/artifacts/dry_runs/confirmatory_fixture_dry_20261209/):

- **Sandbox Freeze Verification**: Passed (`valid: true`, `mismatches: []`, `manifest_sha256: c0620fbcfc34fcce9a436c93338307f44c5dc9458edf8c610e97bbc924747dee`) in sandbox; `real_repo_frozen_manifest_exists` remained `false`.
- **Confirmatory 2×2 Runner Dry-Run**: Exercised `10` synthetic held-out scenarios (`40` condition records across `A0`–`A3`), preassigned `5` Mac + `5` Xiaomi, simulated mid-run phone failure (`execution_failure_rate = 0.3`, `3/10` failed scenarios preserved at `-1.0` in `N_total = 10` and `n_paired = 10` without listwise deletion), logged `6` recovered candidate calls (`3` scenarios) separately to `recovery_attempts.jsonl`, and executed `paired_bootstrap_ci(B=2000)`, `paired_permutation_test(n=5000)`, `mcnemar_paired_binary`, `holm_bonferroni_adjust`, and `two_way_factorial_effects(cov_type="cluster_scenario")`.
