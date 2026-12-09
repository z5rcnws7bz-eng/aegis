"""Token and USD cost estimator with budget gating for hosted model evaluations."""

from __future__ import annotations

from dataclasses import dataclass

from aegis.config import load_cost_model, load_study_config
from aegis.provenance import format_architecture_prompt
from aegis.schemas import ArchitectureId, Scenario


@dataclass(frozen=True)
class CostEstimate:
    """Estimated token volume and USD spend for a planned experiment sweep."""

    model_id: str
    num_scenarios: int
    num_architectures: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_total_usd: float
    exceeds_unapproved_cap: bool
    cap_usd: float


def approx_token_count(text: str) -> int:
    """Conservative ~3.8 chars/token heuristic for pre-run cost estimation."""
    return max(1, int(len(text) / 3.8) + 1)


def estimate_run_cost(
    scenarios: list[Scenario],
    model_id: str,
    architectures: list[ArchitectureId] | None = None,
    expected_output_tokens_per_call: int = 220,
) -> CostEstimate:
    """Estimate total input/output tokens and USD cost before running an evaluation."""
    cost_cfg = load_cost_model()
    study_cfg = load_study_config()
    archs = architectures or list(ArchitectureId)

    pricing = cost_cfg["models"].get(model_id)
    if pricing is None:
        raise KeyError(
            f"Model '{model_id}' not found in configs/cost_model.yaml. "
            f"Available: {list(cost_cfg['models'].keys())}"
        )

    total_in = 0
    for arch in archs:
        for scn in scenarios:
            prompt = format_architecture_prompt(scn, arch)
            total_in += approx_token_count(prompt)

    total_out = len(scenarios) * len(archs) * expected_output_tokens_per_call
    usd_in = (total_in / 1_000_000.0) * float(pricing["input_per_1m_usd"])
    usd_out = (total_out / 1_000_000.0) * float(pricing["output_per_1m_usd"])
    total_usd = round(usd_in + usd_out, 6)
    cap = float(study_cfg["governance"]["max_estimated_cost_usd_without_approval"])

    return CostEstimate(
        model_id=model_id,
        num_scenarios=len(scenarios),
        num_architectures=len(archs),
        estimated_input_tokens=total_in,
        estimated_output_tokens=total_out,
        estimated_total_usd=total_usd,
        exceeds_unapproved_cap=(total_usd > cap),
        cap_usd=cap,
    )
