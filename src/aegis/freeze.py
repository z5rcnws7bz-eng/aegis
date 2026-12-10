"""Preregistration protocol freeze and SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from aegis.config import find_repo_root, load_study_config
from aegis.schemas import FrozenProtocolManifest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current_git_commit(repo_root: Path | None = None) -> str:
    """Return HEAD git commit hash or 'uncommitted-workspace' if not initialized."""
    root = repo_root or find_repo_root()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "uncommitted-workspace"


def create_freeze_manifest(
    calibrated_params: dict[str, dict[str, float]],
    frozen_hypotheses: list[str],
    repo_root: Path | None = None,
    output_path: Path | None = None,
    *,
    protocol_mode: str = "R1",
    primary_comparison: str = "A2_provenance_reconciled vs A0_baseline_direct",
    exploratory_arms: list[str] | None = None,
    holm_family_endpoints: list[str] | None = None,
    alpha_fwer: float = 0.05,
    backend_scope: dict[str, object] | None = None,
) -> FrozenProtocolManifest:
    """Create and persist a cryptographic protocol freeze manifest before held-out testing."""
    root = repo_root or find_repo_root()
    cfg = load_study_config(repo_root=root)

    tracked_files = [
        "configs/study_config.yaml",
        "configs/cost_model.yaml",
        "docs/research_protocol.md",
        "docs/dataset_schema.md",
        "docs/evaluation_architecture.md",
        "data/splits/held_out.jsonl",
        "data/v2/splits/calibration.jsonl",
        "data/v2/splits/pilot.jsonl",
        "data/v2/splits/held_out.jsonl",
    ]
    hashes: dict[str, str] = {}
    for rel in tracked_files:
        p = root / rel
        if p.exists():
            hashes[rel] = _sha256_file(p)
    for src_py in sorted((root / "src" / "aegis").glob("*.py")):
        if src_py.is_file():
            hashes[str(src_py.relative_to(root))] = _sha256_file(src_py)

    manifest = FrozenProtocolManifest(
        protocol_version=str(cfg["project"]["version"]),
        protocol_mode=protocol_mode,
        primary_comparison=primary_comparison,
        exploratory_arms=exploratory_arms
        or ["A1_abstention_only", "A3_aegis_full", "verifier_gate"],
        holm_family_endpoints=holm_family_endpoints
        or [
            "A2_vs_A0:paired_scenario_utility",
            "A2_vs_A0:overall_item_correctness",
        ],
        alpha_fwer=alpha_fwer,
        backend_scope=backend_scope or {},
        git_commit=current_git_commit(root),
        file_sha256=hashes,
        calibrated_params=calibrated_params,
        frozen_hypotheses=frozen_hypotheses,
        utility_weights={k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
    )
    target = output_path or (root / cfg["governance"]["freeze_manifest_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def verify_freeze_manifest(
    manifest_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, object]:
    """Verify that current repository files still match the frozen protocol hashes."""
    root = repo_root or find_repo_root()
    cfg = load_study_config(repo_root=root)
    path = manifest_path or (root / cfg["governance"]["freeze_manifest_path"])
    if not path.exists():
        return {"valid": False, "reason": f"Freeze manifest not found at {path}", "mismatches": []}

    manifest = FrozenProtocolManifest.model_validate_json(path.read_text(encoding="utf-8"))
    mismatches: list[str] = []
    for rel, expected_hash in manifest.file_sha256.items():
        file_path = root / rel
        if not file_path.exists():
            mismatches.append(f"MISSING:{rel}")
        elif _sha256_file(file_path) != expected_hash:
            mismatches.append(f"MODIFIED:{rel}")

    return {
        "valid": len(mismatches) == 0,
        "mismatches": mismatches,
        "manifest_sha256": _sha256_file(path),
        "frozen_at_utc": manifest.frozen_at_utc.isoformat(),
    }
