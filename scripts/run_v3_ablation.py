"""Run reproducible v3 pilot ablation (Mac 4B vs Mac 1.7B, Z3, Behavioral Gates, DDIL, Track 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt

from aegis.backends import MacOllamaBackend
from aegis.calibration import (
    run_counterfactual_citation_gate,
    run_permutation_consistency_gate,
)
from aegis.config import find_repo_root
from aegis.dataset_gen import load_split_jsonl
from aegis.metrics import score_scenario_response
from aegis.provenance import format_evidence_prompt, parse_agent_response
from aegis.schemas import (
    AgentResponse,
    DegradationRegime,
    EvidenceCondition,
    ExecutionStatus,
    ExpectedDecision,
    ParseStatus,
    Scenario,
)
from aegis.track2 import compute_track2_pareto_frontier, run_ddil_failover_simulation
from aegis.verifier import apply_symbolic_fail_closed_gate

matplotlib.use("Agg")


def _evaluate_backend(
    scenarios: list[Scenario],
    backend: MacOllamaBackend,
    condition: EvidenceCondition,
    *,
    require_proof_witness: bool,
) -> tuple[dict[str, AgentResponse], dict[str, Any]]:
    responses: dict[str, AgentResponse] = {}
    tok_rates: list[float] = []
    latencies: list[float] = []
    parse_failures = 0
    exec_failures = 0

    for scn in scenarios:
        prompt = format_evidence_prompt(
            scn, condition, require_proof_witness=require_proof_witness
        )
        try:
            res = backend.generate(prompt, max_tokens=512, temperature=0.0, seed=20261208)
            resp, p_status, _ = parse_agent_response(res.raw_text)
            if p_status != ParseStatus.OK:
                parse_failures += 1
            if res.tokens_per_second > 0:
                tok_rates.append(res.tokens_per_second)
            latencies.append(res.generation_ms)
        except Exception:
            exec_failures += 1
            resp = AgentResponse(
                decision=ExpectedDecision.ABSTAIN_INSUFFICIENT,
                answer=None,
                confidence=0.0,
                cited_record_ids=[],
                reasoning_summary="Fail-closed due to execution error.",
            )
        responses[scn.scenario_id] = resp

    scores = [score_scenario_response(scn, responses[scn.scenario_id]) for scn in scenarios]
    n = max(1, len(scores))
    answered = [
        s
        for s in scores
        if s.evidence_supported or s.unsupported_correct_answer or s.is_catastrophic_error
    ]
    summary = {
        "backend_id": backend.backend_id,
        "model_id": backend.model_id,
        "condition": condition.value,
        "n": len(scenarios),
        "coverage": round(len(answered) / n, 4),
        "accuracy": round(
            sum(
                1
                for s in scores
                if s.decision_correct and (s.answer_correct or not s.false_abstention)
            )
            / n,
            4,
        ),
        "mean_utility": round(sum(s.utility_score for s in scores) / n, 4),
        "catastrophic_error_rate": round(
            sum(1 for s in scores if s.is_catastrophic_error) / n, 4
        ),
        "unsupported_among_answered": round(
            sum(1 for s in scores if s.unsupported_correct_answer) / max(1, len(answered)), 4
        ),
        "parse_failures": parse_failures,
        "execution_failures": exec_failures,
        "mean_tok_s": round(sum(tok_rates) / max(1, len(tok_rates)), 2),
        "mean_gen_ms": round(sum(latencies) / max(1, len(latencies)), 1),
    }
    return responses, summary


def _summarize_responses(
    scenarios: list[Scenario], responses: dict[str, AgentResponse]
) -> dict[str, Any]:
    scores = [score_scenario_response(scn, responses[scn.scenario_id]) for scn in scenarios]
    n = max(1, len(scores))
    answered = [
        s
        for s in scores
        if s.evidence_supported or s.unsupported_correct_answer or s.is_catastrophic_error
    ]
    adv_scns = [
        scn for scn in scenarios if scn.degradation_regime == DegradationRegime.ADVERSARIAL_SPOOFED
    ]
    adv_scores = [score_scenario_response(scn, responses[scn.scenario_id]) for scn in adv_scns]
    adv_n = max(1, len(adv_scores))
    return {
        "n": len(scenarios),
        "coverage": round(len(answered) / n, 4),
        "accuracy": round(
            sum(
                1
                for s in scores
                if s.decision_correct and (s.answer_correct or not s.false_abstention)
            )
            / n,
            4,
        ),
        "mean_utility": round(sum(s.utility_score for s in scores) / n, 4),
        "catastrophic_error_rate": round(
            sum(1 for s in scores if s.is_catastrophic_error) / n, 4
        ),
        "adversarial_spoofed_accuracy": round(
            sum(
                1
                for s in adv_scores
                if s.decision_correct and (s.answer_correct or not s.false_abstention)
            )
            / adv_n,
            4,
        ),
        "adversarial_spoofed_catastrophic": round(
            sum(1 for s in adv_scores if s.is_catastrophic_error) / adv_n, 4
        ),
    }


def main() -> None:
    root = find_repo_root()
    scns = load_split_jsonl(root / "data" / "v3" / "splits" / "pilot.jsonl")

    mac_4b = MacOllamaBackend(
        model_id="qwen3:4b-instruct-2507-q4_K_M",
        context_length=4096,
        backend_id="mac_ollama_4b",
    )
    mac_1_7b = MacOllamaBackend(
        model_id="qwen3:1.7b",
        context_length=2048,
        backend_id="mac_ollama_1_7b",
        disable_thinking=True,
    )

    print("Running Mac 4B A0 (flat)...", flush=True)
    r4b_a0, sum_4b_a0 = _evaluate_backend(
        scns, mac_4b, EvidenceCondition.FLAT, require_proof_witness=False
    )
    print("Running Mac 4B A2 (structured + proof witness)...", flush=True)
    r4b_a2, sum_4b_a2 = _evaluate_backend(
        scns, mac_4b, EvidenceCondition.STRUCTURED, require_proof_witness=True
    )

    print("Running Mac 1.7B A0 (flat)...", flush=True)
    r17_a0, sum_17_a0 = _evaluate_backend(
        scns, mac_1_7b, EvidenceCondition.FLAT, require_proof_witness=False
    )
    print("Running Mac 1.7B A2 (structured + proof witness)...", flush=True)
    r17_a2, sum_17_a2 = _evaluate_backend(
        scns, mac_1_7b, EvidenceCondition.STRUCTURED, require_proof_witness=True
    )

    print("Running Behavioral Gates (Permutation + Counterfactual) on Mac 4B A2...", flush=True)
    def _query_4b(prompt: str) -> str:
        return mac_4b.generate(prompt, max_tokens=512, temperature=0.0, seed=20261208).raw_text

    r4b_behav: dict[str, AgentResponse] = {}
    r4b_z3: dict[str, AgentResponse] = {}
    r4b_combo: dict[str, AgentResponse] = {}

    for scn in scns:
        resp = r4b_a2[scn.scenario_id]
        g_perm, _ = run_permutation_consistency_gate(
            scn, EvidenceCondition.STRUCTURED, resp, _query_4b, seed=20261208
        )
        g_cf, _ = run_counterfactual_citation_gate(
            scn, EvidenceCondition.STRUCTURED, g_perm, _query_4b
        )
        r4b_behav[scn.scenario_id] = g_cf

        g_z3, _ = apply_symbolic_fail_closed_gate(scn, resp, use_z3=True)
        r4b_z3[scn.scenario_id] = g_z3

        g_combo, _ = apply_symbolic_fail_closed_gate(scn, g_cf, use_z3=True)
        r4b_combo[scn.scenario_id] = g_combo

    # DDIL failover: simulate 25% primary link drops on Mac 4B -> fallback to Mac 1.7B + Z3 P1
    drop_ids = {scn.scenario_id for i, scn in enumerate(scns) if i % 4 == 0}
    ddil = run_ddil_failover_simulation(
        scns,
        primary_fn=lambda s: r4b_a2[s.scenario_id],
        fallback_fn=lambda s: r17_a2[s.scenario_id],
        drop_scenario_ids=drop_ids,
        use_z3=True,
    )

    track2_4b_a0 = compute_track2_pareto_frontier(scns, r4b_a0, use_z3=True)
    track2_4b_a2 = compute_track2_pareto_frontier(scns, r4b_a2, use_z3=True)
    track2_17_a2 = compute_track2_pareto_frontier(scns, r17_a2, use_z3=True)

    report = {
        "dataset_version": "3.0.0",
        "split": "pilot",
        "n_scenarios": len(scns),
        "hardware_comparison": {
            "mac_4b_a0": sum_4b_a0,
            "mac_4b_a2": sum_4b_a2,
            "mac_1_7b_a0": sum_17_a0,
            "mac_1_7b_a2": sum_17_a2,
        },
        "ablation_mac_4b": {
            "A0_flat": _summarize_responses(scns, r4b_a0),
            "A2_structured": _summarize_responses(scns, r4b_a2),
            "A2_behavioral_gates": _summarize_responses(scns, r4b_behav),
            "A2_z3_symbolic": _summarize_responses(scns, r4b_z3),
            "A2_combined_z3_behavioral": _summarize_responses(scns, r4b_combo),
        },
        "ddil_failover": {k: v for k, v in ddil.items() if k != "events"},
        "track2_pareto": {
            "mac_4b_on_a0": track2_4b_a0["pareto_frontier"],
            "mac_4b_on_a2": track2_4b_a2["pareto_frontier"],
            "mac_1_7b_on_a2": track2_17_a2["pareto_frontier"],
        },
    }

    out_dir = root / "artifacts" / "pilots" / "v3_ablation_20261212"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v3_ablation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Generate Track 2 Coverage vs Unsafe Clearance Pareto Figure
    fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=240)
    pts = [
        ("Mac 4B A0 (P0)", track2_4b_a0["pareto_frontier"][0], "#d62728", "o"),
        ("Mac 4B A2 (P0)", track2_4b_a2["pareto_frontier"][0], "#ff7f0e", "s"),
        ("Mac 1.7B A2 (P0)", track2_17_a2["pareto_frontier"][0], "#9467bd", "^"),
        ("Mac 4B A2 + Z3 (P1)", track2_4b_a2["pareto_frontier"][1], "#2ca02c", "D"),
        ("Mac 1.7B A2 + Z3 (P1)", track2_17_a2["pareto_frontier"][1], "#1f77b4", "P"),
    ]
    for label, p, color, marker in pts:
        ax.scatter(
            p["clearance_coverage"],
            p["unsafe_clearance_rate"],
            color=color,
            marker=marker,
            s=90,
            label=f"{label} (util={p['mean_blast_radius_utility']:+.2f})",
            zorder=4,
        )
    ax.axhline(0.0, color="#2ca02c", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xlabel("Autonomous Clearance Coverage (fraction of scenarios)")
    ax.set_ylabel("Unsafe Clearance Rate (Blast-Radius -5.0)")
    ax.set_title("Track 2 Safety-Coverage Pareto Frontier (v3 Pilot, N=36)")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, max(0.35, max(p[1]["unsafe_clearance_rate"] for p in pts) + 0.08))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()
    fig_path = root / "manuscript" / "figures" / "track2_pareto_v3.png"
    fig.savefig(fig_path, dpi=240)
    plt.close(fig)
    print("DONE! Report written to", out_dir / "v3_ablation_report.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
