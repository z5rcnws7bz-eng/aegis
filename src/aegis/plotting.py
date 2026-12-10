"""Publication plotting helpers grounded strictly in verified evaluation logs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from aegis.inspect_eval import load_verified_run
from aegis.metrics import summarize_evaluation_records
from aegis.schemas import ArchitectureId, Scenario, ScenarioEvaluationRecord
from aegis.stats import paired_bootstrap_ci, paired_permutation_test


def plot_architecture_comparison_from_runs(
    run_dirs: list[Path],
    scenarios_by_id: dict[str, Scenario],
    output_path: Path,
) -> Path:
    """Generate a bar chart comparing verified runs across architectures.

    Refuses to plot unless every run directory contains a valid completed
    `run_manifest.json` and raw `records.jsonl`.
    """
    labels: list[str] = []
    utilities: list[float] = []
    catastrophic_rates: list[float] = []

    for rdir in run_dirs:
        manifest, records = load_verified_run(rdir)
        summary = summarize_evaluation_records(records, scenarios_by_id)
        labels.append(manifest.architecture_id.value)
        utilities.append(float(summary["mean_utility"]))
        catastrophic_rates.append(float(summary["catastrophic_error_rate"]))

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.bar(x - width / 2, utilities, width, label="Mean Utility")
    ax.bar(x + width / 2, catastrophic_rates, width, label="Catastrophic Error Rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score / Rate")
    ax.set_title("AEGIS Factorial Architecture Comparison (Verified Raw Runs)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_exploratory_v2_pilot_summary(
    run_dir: Path,
    pilot_scenarios_path: Path,
    output_path: Path,
) -> Path:
    """Plot the clearly labeled EXPLORATORY v2 pilot summary strictly from verified raw logs.

    Panel A: Mean Decision Utility & Coverage (with numerator/25 labels).
    Panel B: Selective Error & Unsupported-Among-Answered Rates (handling 0/0 undefined cleanly),
    plus A2-vs-A0 paired bootstrap CI & permutation p-value annotation.
    """
    manifest, records = load_verified_run(run_dir)
    if manifest.is_confirmatory:
        raise ValueError("Refusing to label a confirmatory run as an exploratory pilot plot.")

    scn_map = {
        s.scenario_id: s
        for s in (
            Scenario.model_validate_json(line)
            for line in pilot_scenarios_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    recs_by_arch: dict[ArchitectureId, list[ScenarioEvaluationRecord]] = {
        a: [r for r in records if r.architecture_id == a] for a in ArchitectureId
    }
    summaries = {
        a: summarize_evaluation_records(recs_by_arch[a], scn_map) for a in ArchitectureId
    }

    # Paired A2 vs A0 reproduced from identical saved records
    by_id_a2 = {r.scenario_id: r for r in recs_by_arch[ArchitectureId.A2_PROVENANCE_RECONCILED]}
    by_id_a0 = {r.scenario_id: r for r in recs_by_arch[ArchitectureId.A0_BASELINE_DIRECT]}
    common_ids = sorted(set(by_id_a2) & set(by_id_a0))
    u_a2 = [by_id_a2[i].score.utility_score for i in common_ids]
    u_a0 = [by_id_a0[i].score.utility_score for i in common_ids]
    boot = paired_bootstrap_ci(u_a2, u_a0, n_resamples=2000, seed=20261208)
    perm = paired_permutation_test(u_a2, u_a0, n_permutations=5000, seed=20261208)

    order = [
        ArchitectureId.A0_BASELINE_DIRECT,
        ArchitectureId.A1_ABSTENTION_ONLY,
        ArchitectureId.A2_PROVENANCE_RECONCILED,
        ArchitectureId.A3_AEGIS_FULL,
    ]
    short_labels = [
        "A0\n(Flat Direct)",
        "A1\n(Flat + Gate*)",
        "A2\n(Struct Direct)",
        "A3\n(Struct + Gate*)",
    ]

    means_u = [float(summaries[a]["mean_utility"]) for a in order]
    covs = [float(summaries[a]["coverage"]) for a in order]
    sel_err = [
        float(summaries[a]["selective_risk_on_answered"])
        if summaries[a]["selective_risk_on_answered"] is not None
        else np.nan
        for a in order
    ]
    unsup_ans = [
        float(summaries[a]["unsupported_among_answered_rate"])
        if summaries[a]["unsupported_among_answered_rate"] is not None
        else np.nan
        for a in order
    ]

    x = np.arange(len(order))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=200)

    # Panel A: Mean Utility & Coverage
    b1 = ax1.bar(x - w / 2, means_u, w, label="Mean Utility [-1.5, +1.0]", color="#2b5c8f")
    b2 = ax1.bar(x + w / 2, covs, w, label="Coverage (n_ans / 25)", color="#6baed6")
    ax1.axhline(0.0, color="#444444", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9)
    ax1.set_ylim(-0.20, 0.72)
    ax1.set_ylabel("Utility / Coverage Proportion")
    ax1.set_title("A. Decision Utility & Answered Coverage (N = 25)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(b1, means_u, strict=True):
        offset = 0.02 if val >= 0 else -0.055
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:+.3f}",
            ha="center",
            fontsize=8,
        )
    for bar, a in zip(b2, order, strict=True):
        s = summaries[a]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            float(s["coverage"]) + 0.02,
            f"{s['n_valid_answered']}/25",
            ha="center",
            fontsize=8,
        )

    # Panel B: Unsupported & Selective Error Among Answered
    b3 = ax2.bar(
        x - w / 2,
        np.nan_to_num(unsup_ans, nan=0.0),
        w,
        label="Unsupported / Answered",
        color="#d95f02",
    )
    b4 = ax2.bar(
        x + w / 2,
        np.nan_to_num(sel_err, nan=0.0),
        w,
        label="Selective Error / Answered",
        color="#7570b3",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Rate Among Valid Answered Cases")
    ax2.set_title("B. Conditional Risk Among Answered Cases")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for idx, a in enumerate(order):
        s = summaries[a]
        if s["n_valid_answered"] == 0:
            ax2.text(x[idx], 0.06, "0/0\n(undef.)", ha="center", fontsize=8, color="#555555")
        else:
            ax2.text(
                b3[idx].get_x() + b3[idx].get_width() / 2,
                float(unsup_ans[idx]) + 0.02,
                f"{s['n_unsupported_among_answered']}/{s['n_valid_answered']}",
                ha="center",
                fontsize=8,
            )
            ax2.text(
                b4[idx].get_x() + b4[idx].get_width() / 2,
                float(sel_err[idx]) + 0.02,
                f"{s['n_wrong_answered']}/{s['n_valid_answered']}",
                ha="center",
                fontsize=8,
            )

    fig.suptitle(
        f"EXPLORATORY PILOT ONLY — Not Confirmatory (run_id={manifest.run_id}, N=25)",
        fontsize=12,
        fontweight="bold",
        color="#8b0000",
    )
    fig.text(
        0.5,
        0.01,
        (
            f"Paired A2 - A0 utility = {boot['mean_diff']:+.4f} "
            f"(95% B=2000 percentile CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}], "
            f"perm p={perm['p_value']:.4f}). *A1/A3 gates collapsed in calibration."
        ),
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.91])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_confirmatory_poster_figure(
    run_dir: Path,
    scenarios_path: Path,
    output_path: Path,
    *,
    primary_stats: dict[str, object] | None = None,
    is_fixture_test_data: bool | None = None,
) -> Path:
    """Plot primary A2 vs A0 confirmatory result + R1 Holm endpoints from saved outputs.

    Automatically watermarks fixture/dry runs as ``FIXTURE TEST DATA — NOT REAL RESULTS``.
    """
    manifest, records = load_verified_run(run_dir)
    fixture_mode = (
        is_fixture_test_data
        if is_fixture_test_data is not None
        else (not manifest.is_confirmatory or manifest.run_type.value == "dry_run_fixture")
    )

    scn_map = {
        s.scenario_id: s
        for s in (
            Scenario.model_validate_json(line)
            for line in scenarios_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    recs_by_arch: dict[ArchitectureId, list[ScenarioEvaluationRecord]] = {
        a: [r for r in records if r.architecture_id == a] for a in ArchitectureId
    }
    summaries = {a: summarize_evaluation_records(recs_by_arch[a], scn_map) for a in ArchitectureId}

    if primary_stats is None:
        from aegis.confirmatory import compute_confirmatory_statistics

        stats_out = compute_confirmatory_statistics(records, scn_map, protocol_mode="R1")
        r1 = stats_out["primary_confirmatory_result"]
    else:
        r1 = primary_stats

    a0_s = summaries[ArchitectureId.A0_BASELINE_DIRECT]
    a2_s = summaries[ArchitectureId.A2_PROVENANCE_RECONCILED]
    a1_s = summaries[ArchitectureId.A1_ABSTENTION_ONLY]
    a3_s = summaries[ArchitectureId.A3_AEGIS_FULL]

    n_tot = int(a2_s["n_total"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2), dpi=200)

    # Panel A: Primary A2 vs A0 Utility & Accuracy (+ Exploratory A1/A3)
    labels = [
        "A0\n(Flat Control)",
        "A2\n(Struct Primary)",
        "A1*\n(Exploratory)",
        "A3*\n(Exploratory)",
    ]
    utils = [
        float(a0_s["mean_utility"]),
        float(a2_s["mean_utility"]),
        float(a1_s["mean_utility"]),
        float(a3_s["mean_utility"]),
    ]
    accs = [
        float(a0_s["overall_accuracy"]),
        float(a2_s["overall_accuracy"]),
        float(a1_s["overall_accuracy"]),
        float(a3_s["overall_accuracy"]),
    ]
    colors_u = ["#4e79a7", "#2b5c8f", "#bab0ac", "#bab0ac"]
    colors_a = ["#9ecae9", "#59a14f", "#d3d3d3", "#d3d3d3"]
    x = np.arange(len(labels))
    w = 0.36
    b_u = ax1.bar(x - w / 2, utils, w, color=colors_u, label="Mean Utility")
    b_a = ax1.bar(x + w / 2, accs, w, color=colors_a, label="Overall Accuracy")
    ax1.axhline(0.0, color="#444444", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Utility / Accuracy Proportion")
    ax1.set_title(f"A. Primary A2 vs A0 & Exploratory A1/A3* (N = {n_tot})")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(b_u, utils, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + (0.02 if val >= 0 else -0.06),
            f"{val:+.3f}",
            ha="center",
            fontsize=8,
        )
    for bar, val in zip(b_a, accs, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            fontsize=8,
        )

    # Panel B: R1 Holm Family Summary (2 endpoints strictly on A2 vs A0)
    endpoints = r1["endpoints"]  # type: ignore[index]
    ep_util = endpoints["paired_scenario_utility"]
    ep_corr = endpoints["overall_item_correctness"]
    ep_names = ["A2 - A0 Utility\n(5,000-draw MC Perm)", "A2 - A0 Correctness\n(Exact McNemar)"]
    raw_p = [float(ep_util["raw_p_value"]), float(ep_corr["raw_p_value"])]
    adj_p = [float(ep_util["holm_adjusted_p_value"]), float(ep_corr["holm_adjusted_p_value"])]
    x2 = np.arange(len(ep_names))
    b_r = ax2.bar(x2 - w / 2, raw_p, w, color="#f28e2b", label="Raw p-value")
    b_h = ax2.bar(x2 + w / 2, adj_p, w, color="#e15759", label="Holm-adjusted p (m=2)")
    ax2.axhline(0.05, color="#111111", linestyle="--", linewidth=1.0, label="FWER alpha = 0.05")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(ep_names, fontsize=8.5)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("p-value")
    ax2.set_title("B. R1 Confirmatory Holm Family (m = 2 on A2 vs A0)")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(b_r, raw_p, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.4f}",
            ha="center",
            fontsize=8,
        )
    for bar, val in zip(b_h, adj_p, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f"{val:.4f}",
            ha="center",
            fontsize=8,
        )

    banner = (
        f"FIXTURE TEST DATA — NOT REAL RESULTS (run_id={manifest.run_id}, N={n_tot})"
        if fixture_mode
        else f"CONFIRMATORY HELD-OUT RESULT (run_id={manifest.run_id}, N={n_tot})"
    )
    banner_color = "#8b0000" if fixture_mode else "#1f4e79"
    fig.suptitle(banner, fontsize=12, fontweight="bold", color=banner_color)
    both_ok = bool(r1["improvement_on_both_endpoints"])  # type: ignore[index]
    fig.text(
        0.5,
        0.015,
        (
            f"R1 Primary A2-A0 diff = {ep_util['mean_diff']:+.4f}, "
            f"overall accuracy diff = {ep_corr['rate_diff']:+.4f} | "
            f"improvement_on_both_endpoints = {both_ok} | *A1/A3 remain exploratory"
        ),
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=[0.0, 0.07, 1.0, 0.91])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
