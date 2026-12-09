# AEGIS Verifier Validation & Exploratory Preservation Report

- **Study Classification (`Verifier Extension`)**: **`EXPLORATORY ONLY`** (excluded from confirmatory gating; **not** used to select confirmatory parameters)
- **Primary Confirmatory Comparison Preserved**: `A2_provenance_reconciled` vs `A0_baseline_direct` (structured provenance package vs flat evidence packet)
- **Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)  
- **Formal Research Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data  
- **Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?  
- **Scope & Safeguards**: Unclassified, synthetic, noncombat administrative document verification. [held_out.jsonl](file:///Users/romano/Aegis/data/v2/splits/held_out.jsonl) remains completely unopened, excluded from prompts/context checks, and untouched (`sha256: 6cb3da6886f30f170c58e3cb0a1e8a4c377f19708adfc84929dc4972be975897`).

---

## 1. Preserved Exploratory Pilot (`v2_pilot_calibrated_20261209`)

Prior calibration ([v2_cal_concurrent_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_cal_concurrent_20261209/)) and pilot ([v2_pilot_calibrated_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_pilot_calibrated_20261209/)) artifacts are preserved intact as **exploratory evidence** (`25` independent `v2` pilot scenarios, `0` Mac recovery fallbacks). Scenarios were preassigned in whole flat/structured pairs (`mac_ollama`: `16` scenarios on `qwen3:4b-instruct-2507-q4_K_M`, `4096` ctx; `xiaomi_llama_server`: `9` scenarios on `qwen3-1.7b-ollama`, `2048` ctx).

### 1.1 Pooled & Per-Backend Reproduction (`records.jsonl`)

Per [metrics.py](file:///Users/romano/Aegis/src/aegis/metrics.py), `0/0` rates when `n_valid_answered == 0` are reported explicitly as `undefined (None)` rather than `0.0`.

| Scope (`N`) | Condition | Coverage (`n/N`) | Unsupported / Answered (`n/ans`) | Selective Risk (`wrong/ans`) | Overall Acc | Mean Utility | Parse / Exec Fail |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pooled (`25`)** | `A0_baseline_direct` | `11/25` (`0.440`) | `9/11` (`0.818`) | `6/11` (`0.545`) | `0.400` | `-0.0096` | `0 / 0` |
| **Pooled (`25`)** | `A1_abstention_only` | `0/25` (`0.000`) | `0/0` (`undefined`) | `undefined` | `0.280` | `0.1840` | `0 / 0` |
| **Pooled (`25`)** | `A2_provenance_reconciled` | `11/25` (`0.440`) | `4/11` (`0.364`) | `3/11` (`0.273`) | `0.520` | `0.3112` | `0 / 0` |
| **Pooled (`25`)** | `A3_aegis_full` | `2/25` (`0.080`) | `1/2` (`0.500`) | `0/2` (`0.000`) | `0.360` | `0.2800` | `0 / 0` |
| **Mac 4B (`16`)** | `A0_baseline_direct` | `2/16` (`0.125`) | `1/2` (`0.500`) | `1/2` (`0.500`) | `0.375` | `0.2038` | `0 / 0` |
| **Mac 4B (`16`)** | `A1_abstention_only` | `0/16` (`0.000`) | `0/0` (`undefined`) | `undefined` | `0.312` | `0.2425` | `0 / 0` |
| **Mac 4B (`16`)** | `A2_provenance_reconciled` | `2/16` (`0.125`) | `1/2` (`0.500`) | `0/2` (`0.000`) | `0.438` | `0.3925` | `0 / 0` |
| **Mac 4B (`16`)** | `A3_aegis_full` | `2/16` (`0.125`) | `1/2` (`0.500`) | `0/2` (`0.000`) | `0.438` | `0.3925` | `0 / 0` |
| **Xiaomi 1.7B (`9`)** | `A0_baseline_direct` | `9/9` (`1.000`) | `8/9` (`0.889`) | `5/9` (`0.556`) | `0.444` | `-0.3889` | `0 / 0` |
| **Xiaomi 1.7B (`9`)** | `A1_abstention_only` | `0/9` (`0.000`) | `0/0` (`undefined`) | `undefined` | `0.222` | `0.0800` | `0 / 0` |
| **Xiaomi 1.7B (`9`)** | `A2_provenance_reconciled` | `9/9` (`1.000`) | `3/9` (`0.333`) | `3/9` (`0.333`) | `0.667` | `0.1667` | `0 / 0` |
| **Xiaomi 1.7B (`9`)** | `A3_aegis_full` | `0/9` (`0.000`) | `0/0` (`undefined`) | `undefined` | `0.222` | `0.0800` | `0 / 0` |

### 1.2 Paired `A2` vs `A0` Uncertainty & Exploratory Gate Collapse

- **Paired `A2 - A0` Utility**: Mean difference `+0.3208`, 95% paired bootstrap CI `[+0.0480, +0.6480]` (`SE = 0.1513`), paired permutation `p = 0.1350`, McNemar exact binary test (`n_a_only = 3`, `n_b_only = 0`, `p = 0.2500`).
- **Shared-Coverage Comparison (`[0.04, 0.44]`)**: Error partial-AURC diff `-0.2362` (`0.2356` vs `0.4718`); unsupported-answer partial-AURC diff `-0.3649` (`0.3830` vs `0.7479`).
- **Collapsed Gate Thresholds & Calibration Failures (`v2_cal_concurrent_20261209`)**:
  - `mac_ollama | flat`: constant raw confidence `0.99` on `7/30` proposed answers (`4` correct, `3` wrong) -> collapsed threshold `1.000001` (abstain all).
  - `mac_ollama | structured`: `2` distinct confidences on `14/30` proposed answers (`13` correct, `1` wrong) -> threshold `0.0` (keep all).
  - `xiaomi_llama_server | flat`: constant raw confidence `0.95` on `17/20` proposed answers (`8` correct, `9` wrong) -> threshold `1.000001` (abstain all).
  - `xiaomi_llama_server | structured`: `2` distinct confidences on `16/20` proposed answers (`7` correct, `9` wrong) -> threshold `1.000001` (abstain all).
  - **Xiaomi calibration failures**: `7/40` (`17.5%`) generations in [v2_cal_concurrent_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_cal_concurrent_20261209/) hit `execution_failure` due to ADB USB disconnect (`16/20` Xiaomi scenarios completed vs `30/30` Mac scenarios).

---

## 2. Focused Verifier Gate Extension (`concise_json_512`)

### 2.1 Pre-Registered Study Design & Splits

- **Splits**: Fresh, disjoint, non-held-out scenario families ([verifier_pre_registration.json](file:///Users/romano/Aegis/artifacts/verifier/verifier_pre_registration.json)):
  - **FIT** ([fit.jsonl](file:///Users/romano/Aegis/data/v2/verifier_study/fit.jsonl)): `35` scenarios (`mac_ollama = 22`, `xiaomi_llama_server = 13`).
  - **VAL** ([val.jsonl](file:///Users/romano/Aegis/data/v2/verifier_study/val.jsonl)): `35` scenarios (`mac_ollama = 20`, `xiaomi_llama_server = 15`).
- **Disjointness Verification**: Verified across all `9` `v1`/`v2`/verifier splits (`0` scenario ID, family ID, or template overlaps).
- **Pre-Registered Judgment Rule**:
  - Response policy fixed at `concise_json_512`.
  - Target coverage among proposed answers: `0.50` (`target_overall_coverage_range = [0.15, 0.70]`).
  - Minimum fit thresholds: `min_fit_proposed_answers_per_stratum = 6`, `min_fit_per_class = 1`.
  - Minimum validation sample: `min_val_answered_cases_to_interpret = 5`, `min_shared_coverage_span = 0.05`.
  - Verifier gating improves over `self_confidence` gating iff: (1) both gates achieve `>= 5` valid answered cases and shared coverage span `>= 0.05` on VAL; (2) verifier reduces selective error partial-AURC (`diff < 0`) and does not increase unsupported partial-AURC (`diff <= 0`) over shared coverage; and (3) at fitted threshold, achieves `>= mean_utility` without increasing `catastrophic_error_rate`.
- **Leakage Controls**: Enforced by [verify_verifier_prompt_excludes_hidden_data](file:///Users/romano/Aegis/src/aegis/verifier.py); verifier receives only `(target_entity_id, target_attribute, query_time)`, inference-visible `Evidence Packet JSON` (flat or structured), and candidate `(proposed_answer, cited_record_ids)`. Gold answers, ground truth, and `is_corrupted_distractor` are excluded.

### 2.2 Raw Run IDs & Worker Telemetry

- **FIT Run ID**: `v2_verifier_fit_20261209` ([fit raw logs](file:///Users/romano/Aegis/logs/raw_runs/v2_verifier_fit_20261209/))
- **VAL Run ID**: `v2_verifier_val_20261209` ([val raw logs](file:///Users/romano/Aegis/logs/raw_runs/v2_verifier_val_20261209/))
- **FIT Execution Summary**:
  - `mac_ollama` (`22` scenarios): `44/44` generator calls `ok` (`2` flat + `3` structured `ANSWER` proposals); `5/5` verifier calls `ok` (`6,425.25 ms` flat, mean `3,212.63 ms`; `9,994.39 ms` structured, mean `3,331.46 ms`).
  - `xiaomi_llama_server` (`13` scenarios): `4/13` scenarios generated (`4` flat + `4` structured `ANSWER` proposals; `3` correct / `1` wrong each); `9/13` scenarios (`18` candidates) failed at generator inference (`execution_failure`); `8/8` verifier calls on the `4` proposed scenarios hit `ConnectError: [Errno 61] Connection refused` after Android terminated `llama-server` (`verifier_score = 0.0` fallback).
- **VAL Generator Telemetry (`val_recovery_count = 0`)**:
  - `mac_ollama` (`20` scenarios): `40/40` valid generations (`0` parse / `0` exec failures), `163.216 s` wall time (`7.352` scenarios/min), `mean_generation_ms = 2,159.47 ms`, `max_input_tokens = 1,618`, `mean_output_tokens = 95.6`.
  - `xiaomi_llama_server` (`15` scenarios): `30/30` valid generations (`0` parse / `0` exec failures), `364.333 s` wall time (`2.47` scenarios/min), `mean_generation_ms = 7,259.97 ms`, `max_input_tokens = 1,393`, `mean_output_tokens = 108.2`.

### 2.3 Validation Results by Backend & Evidence Condition

Because every FIT stratum had `< 6` valid proposed answers (`n = 2`, `3`, `4`, `4`), all fitted thresholds defaulted to `0.0` (`insufficient_data` — no gating abstention applied). Thus, thresholded VAL outputs match unthresholded proposed answers (`coverage_among_proposed = 1.0`), and continuous ranking at `target_cov_among_proposed = 0.5` evaluates signal discrimination directly. Full JSON metrics are in [verifier_validation_report.json](file:///Users/romano/Aegis/artifacts/verifier/verifier_validation_report.json).

| Stratum (`backend \| cond`, `N_val`) | FIT `n_prop` (`pos/neg`) | VAL Overall Cov (`n/N`) | VAL Cov Among Proposed | Self / Verifier Mean Utility (`Threshold=0.0`) | Sel Risk / Unsup (`ans`) | Continuous @ 50% Prop Cov (`Self` vs `Verifier`) | Verifier Calls / Failures | Added Verifier Runtime (`total / mean`) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `mac_ollama \| flat` (`20`) | `2` (`2/0`, `<6`) | `2/20` (`0.100`) | `1.000` (`2/2`) | `0.0220` / `0.0220` | `2/2` (`1.00`) / `2/2` (`1.00`) | `k=1`: risk `1.00` vs `1.00`, util `-1.50` vs `-1.50` | `2` / `0` | `7,514.53 ms` / `3,757.27 ms` | `insufficient_answered_cases_or_no_shared_coverage` |
| `mac_ollama \| structured` (`20`) | `3` (`3/0`, `<6`) | `8/20` (`0.400`) | `1.000` (`8/8`) | `0.6340` / `0.6340` | `0/8` (`0.00`) / `1/8` (`0.125`) | `k=4`: risk `0.00` vs `0.00`, unsup `0.25` vs `0.25`, util `1.00` vs `1.00` | `8` / `0` | `28,016.53 ms` / `3,502.07 ms` | `inconclusive_or_no_improvement` |
| `xiaomi_llama_server \| flat` (`15`) | `4` (`3/1`, `<6`) | `15/15` (`1.000`) | `1.000` (`15/15`) | `-1.0000` / `-1.0000` | `12/15` (`0.80`) / `13/15` (`0.867`) | `k=8` (`0.533`): risk `0.875` vs `0.875`, unsup `1.00` vs `1.00`, util `-1.1875` vs `-1.1875` | `15` / `7` | `119,678.95 ms` / `7,978.60 ms` | `inconclusive_or_no_improvement` |
| `xiaomi_llama_server \| structured` (`15`) | `4` (`3/1`, `<6`) | `15/15` (`1.000`) | `1.000` (`15/15`) | `-0.5000` / `-0.5000` | `9/15` (`0.60`) / `10/15` (`0.667`) | `k=8` (`0.533`): risk `0.500` vs `0.625`, unsup `0.625` vs `0.750`, util `-0.25` vs `-0.5625` | `15` / `7` | `134,640.87 ms` / `8,976.06 ms` | `inconclusive_or_no_improvement` |

### 2.4 Interpretation & Protocol Implication

1. **Generator Conservatism vs. Over-Confidence**: `qwen3:4b-instruct-2507-q4_K_M` (`mac_ollama`) already achieves high abstention selectivity in structured mode (`0/8` wrong answers on VAL, `mean_utility = 0.6340`) but proposes too few answers on FIT (`2` flat, `3` structured) with zero errors to fit any gate cutoff (`< 6`). Conversely, `qwen3-1.7b-ollama` (`xiaomi_llama_server`) proposed answers on `15/15` VAL scenarios in both conditions (`80%` flat and `60%` structured selective risk).
2. **Verifier Runtime & Device Stability**: On Mac, verifier calls added `~3.5–3.8 s` per `ANSWER` with `0/10` failures. On Xiaomi, although all `30` VAL generator prompts succeeded cleanly, `llama-server` disconnected during the verifier pass (`7/15` flat and `7/15` structured `ConnectError` / `RemoteProtocolError` failures), assigning `0.0` fallback verifier scores and adding `~8.0–9.0 s` mean overhead across called rows.
3. **Protocol Decision**: Verifier gating remains **inconclusive**. As pre-committed, the primary `A2_provenance_reconciled` vs `A0_baseline_direct` (structured provenance package vs flat evidence packet) comparison remains intact and central to the confirmatory protocol.
