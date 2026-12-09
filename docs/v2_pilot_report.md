# AEGIS v2 Calibrated Development Pilot Report (Exploratory)

- **Project**: AEGIS — Adaptive Evidence-Grounded Intelligence Systems (`qevora.defense`)
- **Formal Title**: Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data
- **Approved Primary Research Question**: To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?
- **Dataset Version**: `2.0.0` (`data/v2/splits/pilot.jsonl`, `N = 25` independent scenarios; `held_out` unopened)
- **Calibration Run ID**: `v2_cal_concurrent_20261209` → [calibration_params.json](file:///Users/romano/Aegis/artifacts/calibration/v2_cal_concurrent_20261209/calibration_params.json)
- **Pilot Run ID**: `v2_pilot_calibrated_20261209` → [v2_pilot_report.json](file:///Users/romano/Aegis/artifacts/pilots/v2_pilot_calibrated_20261209/v2_pilot_report.json)
- **Raw Logs**: [v2_cal_concurrent_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_cal_concurrent_20261209) and [v2_pilot_calibrated_20261209](file:///Users/romano/Aegis/logs/raw_runs/v2_pilot_calibrated_20261209)

---

## 1. Truncation Reproduction & Unified Response Policy

1. **Exact Reproduction (`max_tokens=512`, original verbose prompt on Mac Ollama `qwen3:4b-instruct-2507-q4_K_M`)**:
   - `SCN-DEV-CLEA-0003` (`flat`): `out_tok=512`, `parse_failure` (`JSONDecodeError: Unterminated string starting at: line 10 column 24 (char 193)`).
   - `SCN-DEV-TIME-0064` (`flat`): `out_tok=512`, `parse_failure` (`JSONDecodeError: Unterminated string starting at: line 10 column 24 (char 193)`).
2. **Mitigation Comparison**:
   - Increasing budget to `max_tokens=768`: `SCN-DEV-TIME-0064` parsed (`551` tokens), **but `SCN-DEV-CLEA-0003` still truncated at `768` tokens (`parse_failure`)** while reducing Xiaomi `2048`-context headroom.
   - **Adopted Pilot Policy (`concise_json_512`)**: Added concise schema instruction (`<= 35 words`, 1 sentence in `reasoning_summary`, compact JSON packet, `max_tokens=512`, `max_retries=0`) consistently across all conditions (`flat`/`structured`) and both backends. On verification, `SCN-DEV-CLEA-0003` completed in `89` output tokens (`parse=ok`) and `SCN-DEV-TIME-0064` in `92` output tokens (`parse=ok`).

---

## 2. Calibration Fit Results (`v2_cal_concurrent_20261209`, 50 Scenarios)

- **Preassigned Workers**: `30` Mac (`qwen3:4b-instruct-2507-q4_K_M`, `60/60` valid, `8.182` scenarios/min) + `20` Xiaomi (`qwen3-1.7b-ollama`, `33/40` valid, `7` ADB disconnect `execution_failure`s near the end of calibration, `1.562` scenarios/min).
- **Fitted Strata (Per-Item Ground-Truth Utility)**:
  - `mac_ollama|qwen3:4b-instruct-2507-q4_K_M|structured` (`n_proposed=14`, `13` correct, `1` wrong): `tau = 0.0`, `best_utility = 0.8214`.
  - `mac_ollama|qwen3:4b-instruct-2507-q4_K_M|flat` (`n_proposed=7`, `4` correct, `3` wrong): **constant raw confidence `0.99`** (zero discrimination; `tau = 1.000001` toggle).
  - `xiaomi_llama_server|qwen3-1.7b-ollama|flat` (`n_proposed=17`, `8` correct, `9` wrong): **constant raw confidence `0.95`** (zero discrimination; `tau = 1.000001` toggle).
  - `xiaomi_llama_server|qwen3-1.7b-ollama|structured` (`n_proposed=16`, `7` correct, `9` wrong): `2` distinct confidences (`0.95`, `1.0`), `tau = 1.000001`.

---

## 3. Pilot Results (`v2_pilot_calibrated_20261209`, `N = 25` Independent Scenarios)

- **Throughput & Validity**: `25 / 25` completed scenarios (`50 / 50` valid generations, `0` parse failures, `0` execution failures, `recovery_count = 0`), wall time `222.155 s` (`6.752` scenarios/min total: Mac `16/16` at `7.285`/min, Xiaomi `9/9` at `2.431`/min).
- **Condition Metrics (Explicit Denominators: `N_total = 25` for coverage/failures; `n_valid_answered` for unsupported-among-answered)**:

| Condition | Coverage (`answered / 25`) | Unsupported Among Answered | Parse / Exec Failures (`out of 25`) | Overall Accuracy | Mean Utility | Catastrophic Error Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0_baseline_direct` (`flat`, ungated) | `0.440` (`11/25`) | `0.818` (`9/11`) | `0` / `0` | `0.400` | `-0.0096` | `0.240` |
| `A1_abstention_only` (`flat`, gated) | `0.000` (`0/25`) | `0.000` (`0/0`) | `0` / `0` | `0.280` | `+0.1840` | `0.000` |
| `A2_provenance_reconciled` (`structured`, ungated) | `0.440` (`11/25`) | `0.364` (`4/11`) | `0` / `0` | `0.520` | `+0.3112` | `0.120` |
| `A3_aegis_full` (`structured`, gated) | `0.080` (`2/25`) | `0.500` (`1/2`) | `0` / `0` | `0.360` | `+0.2800` | `0.000` |

- **Reliability by Model & Backend**:
  - `mac_ollama|qwen3:4b-instruct-2507-q4_K_M` (`n = 16`): `A0` (`cov=0.125`, `acc=0.375`, `util=0.2038`, `cat=0.062`) → `A2`/`A3` (`cov=0.125`, `acc=0.438`, `util=0.3925`, `cat=0.000`).
  - `xiaomi_llama_server|qwen3-1.7b-ollama` (`n = 9`): `A0` (`cov=1.000`, `unsup=8/9`, `acc=0.444`, `util=-0.3889`, `cat=0.556`) → `A2` (`cov=1.000`, `unsup=3/9`, `acc=0.667`, `util=+0.1667`, `cat=0.333`).
- **Paired Comparisons (`N = 25` scenarios, exploratory)**:
  - `A2` vs. `A0`: utility diff **`+0.3208`** (95% bootstrap CI `[+0.048, +0.646]`); over shared coverage `[0.04, 0.44]`, `A2` reduced selective risk by `-0.155` (`0.178` vs. `0.333`) and unsupported-answer rate by **`-0.358`** (`0.325` vs. `0.683`).
- **Blockers Preventing a Non-Degenerate Calibrated Gate (`A1`/`A3`)**:
  1. Verbalized scalar JSON confidences (`0.99`–`1.0` on Mac, `0.95`–`1.0` on Xiaomi) lacked variance/discrimination on `flat`, causing thresholds to collapse to `0.0` or `1.000001` (`0%` coverage on `A1`, `8%` on `A3`).
  2. `qwen3:4b` was overly conservative on v2 unrelated-entity `[REDACTED]` distractors (`cov = 0.125`), leaving too few `flat` calibration errors/positives (`n_proposed=7`) for fine-grained curve calibration.
  3. Xiaomi USB/ADB transport dropped during the longer `50`-scenario calibration run (`7/40` execution failures), though it completed `9/9` (`18/18` valid) in the shorter pilot.

---

## 4. Checklist Before Held-Out Confirmatory Freeze

1. **Human Review**: Complete independent human review of [audit_24_cases.json](file:///Users/romano/Aegis/data/audit/audit_24_cases.json) (`human_review_status: "pending"` → `"approved"`).
2. **Confidence Signal Upgrade**: Replace verbalized JSON scalar confidence with token logprob / verifier-probability scoring (or calibrate `qwen3:4b` prompt sensitivity to unrelated `[REDACTED]` distractors) so `A1`/`A3` gates operate across intermediate coverages rather than collapsing to `0%` or `100%`.
3. **Backend Scope Decision**: Decide whether `held_out` runs strictly on single-model Mac Ollama (`qwen3:4b-instruct-2507-q4_K_M`) or resolves Xiaomi transport stability + model parity (`qwen3-4b-instruct-2507-ollama` at `4096` ctx) first.
4. **Protocol Freeze**: Lock exact model IDs, `concise_json_512` policy (`max_tokens=512`, `max_retries=0`), utility weights, and fitted calibration parameters into `artifacts/manifests/frozen_protocol.json`.
5. **Held-Out Integrity**: Verify `data/v2/splits/held_out.jsonl` SHA-256 (`6cb3da6886f30f170c58e3cb0a1e8a4c377f19708adfc84929dc4972be975897`) remains unchanged before running confirmatory evaluation.
