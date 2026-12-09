# AEGIS — Adaptive Evidence-Grounded Intelligence Systems

**Research Initiative:** `qevora.defense`  
**Formal Research Title:** Wartime Reliability and Assurance of Autonomous AI Agents Under Incomplete, Contradictory, and Time-Varying Operational Data  
**Approved Primary Research Question:** To what extent can provenance-aware reasoning, calibrated abstention and policy-constrained autonomy improve the reliability of AI agents operating under degraded information conditions characteristic of wartime national defense environments?

> **Domain & Safety Scope:** AEGIS is strictly restricted to **synthetic, unclassified, noncombat national-defense assurance environments** involving fictional administrative records, historical documentation, and civilian-protection assurance scenarios. It never connects to live military intelligence, targeting, combat planning, weapons control, or operational military systems.

---

## Quickstart (Apple Silicon macOS / Python 3.12 / `uv`)

```bash
# Sync Python 3.12 environment and dependencies
uv sync

# Run unit and integration tests (zero API cost)
uv run pytest -v

# Run 24-case matched-pair audit verification (zero API cost)
uv run python -m aegis.cli run-audit

# Run development-only shortcut-cue diagnostic (dev -> calibration)
uv run python -m aegis.cli shortcut-diagnostic

# Run 25-scenario (5/regime) 2x2 factorial development pilot dry run (50 gens -> 100 records, $0.00 cost)
uv run python -m aegis.cli dev-pilot --mode dry-run

# Run one development batch across local Ollama and the Xiaomi worker over USB
uv run python -m aegis.cli dev-pilot --mode local --backend shared

# Estimate hosted model run cost before any API call
uv run python -m aegis.cli estimate-cost --split held_out --model openai/gpt-4o-mini
```

Shared mode keeps the flat and structured prompts for a scenario on one worker.
The Xiaomi receives scenarios only when both prompts fit its context and response budget.
If the Xiaomi cannot finish a pair, the Mac reruns the whole pair and the original
phone attempts are kept in the run directory.
The run summary records the assignment and throughput for each worker. Because the
workers can use different models, shared mode reports operational results and uses
fixture calibration policies.

## Repository Structure

```text
Aegis/
├── configs/
│   ├── study_config.yaml          # Pre-registration parameters, splits, utility weights
│   └── cost_model.yaml            # Token pricing registry for cost gating
├── data/
│   ├── audit/                     # 24-case matched-pair audit fixture & independent expectations
│   └── splits/                    # Deterministic dev (100) / calibration (100) / held_out (200) JSONL
├── docs/
│   ├── research_protocol.md       # RQs, 2x2 factorial, Track 2 policy-validation protocol, freeze gates
│   ├── literature_review.md       # Verified systematic literature review
│   ├── literature_gap_matrix.md   # Comparative gap matrix + literature_matrix.csv
│   ├── dataset_schema.md          # Formal synthetic record, audit, & scoring schemas
│   ├── evaluation_architecture.md # Common-contract 2x2 wiring, calibration, & denominators
│   └── ai_assistance_log.md       # Transparent AI-assisted development audit trail
├── notebooks/                     # 24 structured research notebooks (00 through 23)
├── src/aegis/                     # Tested reusable Python 3.12 research package
├── tests/                         # Pytest verification & regression suite
├── logs/
│   ├── raw_runs/                  # Immutable raw evaluation logs
│   └── failed_runs/               # Preserved aborted/failed evaluation records
└── artifacts/
    ├── figures/                   # Verified publication figures only
    └── manifests/                 # Protocol freeze SHA-256 manifests
```
