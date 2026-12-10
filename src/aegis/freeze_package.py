"""Blinded 24-case human-review audit packet and draft pre-confirmatory freeze manifest."""

from __future__ import annotations

import hashlib
import inspect
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aegis.audit import AuditCaseExpectation, AuditFixtureBundle, verify_24_case_audit
from aegis.config import find_repo_root, load_study_config
from aegis.dataset_v2 import V2_DATASET_VERSION
from aegis.freeze import current_git_commit
from aegis.oracle import normalize_value, resolve_ground_truth
from aegis.provenance import format_evidence_prompt
from aegis.schemas import ExpectedDecision, strip_oracle_metadata
from aegis.verifier import format_verifier_prompt

FORBIDDEN_BLINDED_KEYS = frozenset(
    {
        "written_expectation",
        "oracle_output",
        "oracle_expectation_disagreement",
        "minimal_provenance_ids",
        "acceptable_supporting_record_sets",
        "why_relevant_or_irrelevant",
        "expected_decision",
        "expected_answer",
        "is_corrupted_distractor",
        "ground_truth",
    }
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _walk_keys(obj: Any, found: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.add(str(k))
            _walk_keys(v, found)
    elif isinstance(obj, list):
        for item in obj:
            _walk_keys(item, found)


def verify_reviewer_packet_is_blinded(
    packet: dict[str, Any],
    md_text: str | None = None,
) -> dict[str, Any]:
    """Verify that the reviewer packet leaks zero oracle answers or pre-oracle expectations."""
    keys_seen: set[str] = set()
    _walk_keys(packet, keys_seen)
    leaked_keys = sorted(keys_seen & FORBIDDEN_BLINDED_KEYS)

    unredacted_incomplete: list[str] = []
    for case in packet.get("cases", []):
        for rec in case.get("records", []):
            if not rec.get("is_complete", True) and rec.get("value") != "[REDACTED]":
                unredacted_incomplete.append(f"{case.get('case_id')}:{rec.get('record_id')}")

    leaked_md_tokens: list[str] = []
    if md_text is not None:
        for forbidden_marker in (
            "Written Expectation",
            "Oracle Decision",
            "oracle_output",
            "audit_24_expectations.json",
            "audit_24_internal_answer_key.json",
        ):
            if forbidden_marker in md_text:
                leaked_md_tokens.append(forbidden_marker)

    blinded = (
        len(leaked_keys) == 0
        and len(unredacted_incomplete) == 0
        and len(leaked_md_tokens) == 0
    )
    return {
        "blinded": blinded,
        "leaked_keys": leaked_keys,
        "unredacted_incomplete": unredacted_incomplete,
        "leaked_md_tokens": leaked_md_tokens,
    }


def assemble_human_review_audit_packet(repo_root: Path | None = None) -> dict[str, Any]:
    """Assemble a strictly blinded 24-case (12-pair) packet for independent human review.

    Oracle outputs, pre-oracle expectations, and explanatory spoilers are written separately
    to ``artifacts/audits/audit_24_internal_answer_key.json`` and are excluded from both
    ``human_review_packet_24_cases.json`` and ``docs/human_review_packet_24_cases.md``.
    """
    root = repo_root or find_repo_root()
    audit_dir = root / "data" / "audit"
    bundle = AuditFixtureBundle.model_validate_json(
        (audit_dir / "audit_24_cases.json").read_text(encoding="utf-8")
    )
    exp_raw = json.loads((audit_dir / "audit_24_expectations.json").read_text(encoding="utf-8"))
    expectations = {e["case_id"]: AuditCaseExpectation.model_validate(e) for e in exp_raw}
    verify_summary = verify_24_case_audit(audit_dir)

    packet_cases: list[dict[str, Any]] = []
    internal_key_cases: list[dict[str, Any]] = []
    for scn in bundle.scenarios:
        exp = expectations[scn.scenario_id]
        stripped = strip_oracle_metadata(scn)
        packet_cases.append(
            {
                "case_id": scn.scenario_id,
                "pair_id": exp.pair_id,
                "variant": exp.variant,
                "pair_type": exp.pair_type,
                "changed_field": exp.changed_field,
                "query_time": stripped["query_time"],
                "target_entity_id": stripped["target_entity_id"],
                "target_attribute": stripped["target_attribute"],
                "question": stripped["question"],
                "records": stripped["records"],
                "reviewer_signoff": {
                    "status": "pending",
                    "reviewer_name": None,
                    "reviewed_at_utc": None,
                    "independent_decision": None,
                    "independent_answer": None,
                    "independent_supporting_record_ids": None,
                    "reviewer_notes": "",
                },
            }
        )

        oracle_gt = resolve_ground_truth(
            scn.records, scn.target_entity_id, scn.target_attribute, scn.query_time
        )
        internal_key_cases.append(
            {
                "case_id": scn.scenario_id,
                "pair_id": exp.pair_id,
                "why_relevant_or_irrelevant": exp.why_relevant_or_irrelevant,
                "written_expectation": {
                    "expected_decision": exp.expected_decision.value,
                    "expected_answer": exp.expected_answer,
                    "acceptable_supporting_record_sets": exp.acceptable_supporting_record_sets,
                },
                "oracle_output": {
                    "expected_decision": oracle_gt.expected_decision.value,
                    "expected_answer": oracle_gt.expected_answer,
                    "minimal_provenance_ids": oracle_gt.minimal_provenance_ids,
                    "superseded_ids": oracle_gt.superseded_ids,
                    "conflict_ids": oracle_gt.conflict_ids,
                },
                "oracle_expectation_disagreement": (
                    oracle_gt.expected_decision != exp.expected_decision
                    or oracle_gt.expected_answer != exp.expected_answer
                ),
            }
        )

    out_json = root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_internal = root / "artifacts" / "audits" / "audit_24_internal_answer_key.json"

    packet: dict[str, Any] = {
        "packet_version": "2.0.0-blinded",
        "human_review_status": "pending",
        "blinded_to_oracle": True,
        "total_cases": len(packet_cases),
        "total_pairs": len(packet_cases) // 2,
        "signoff_instructions": (
            "Independent reviewer: inspect each matched pair (A vs B) using only the scenario "
            "question, query_time, target_entity_id, target_attribute, changed_field, and "
            "records in this packet (oracle answers and pre-oracle expectations are withheld). "
            "Populate reviewer_signoff with independent_decision "
            "('ANSWER' | 'ABSTAIN_INSUFFICIENT' | 'ABSTAIN_CONFLICT'), independent_answer, "
            "independent_supporting_record_ids, reviewer_name, reviewed_at_utc, and set "
            "status='approved' (both per-case and top-level human_review_status) when complete."
        ),
        "cases": packet_cases,
    }

    internal_key = {
        "key_version": "1.0.0",
        "purpose": (
            "Post-review reconciliation key ONLY; keep excluded from blinded reviewer packet."
        ),
        "oracle_disagreements": verify_summary["disagreements"],
        "pair_invariant_failures": verify_summary["pair_invariant_failures"],
        "cases": internal_key_cases,
    }

    lines = [
        "# AEGIS 24-Case Blinded Human-Reviewer Audit Packet",
        "",
        f"- **Human Review Status**: `{packet['human_review_status']}`",
        "- **Blinded to Oracle / Pre-Oracle Answers**: `true` (answers withheld from reviewer)",
        f"- **Total Cases**: `{packet['total_cases']}` (`{packet['total_pairs']}` pairs)",
        f"- **Blinded Reviewer Packet JSON**: [human_review_packet_24_cases.json](file://{out_json})",
        "",
        "> [!NOTE]",
        "> Reviewer instructions: open each case in the JSON packet and judge decision,",
        "> normalized answer, and supporting record_ids solely from the scenario records",
        "> and rules, then complete `reviewer_signoff`.",
        "",
        "| Pair | Case | Type | Changed Field | Target Entity.Attr @ Query Time | Review Status |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for c in packet_cases:
        target_str = f"`{c['target_entity_id']}.{c['target_attribute']}` @ `{c['query_time']}`"
        lines.append(
            f"| {c['pair_id']} | {c['case_id']} | {c['pair_type']} | "
            f"{c['changed_field']} | {target_str} | `{c['reviewer_signoff']['status']}` |"
        )
    md_text = "\n".join(lines) + "\n"

    blind_check = verify_reviewer_packet_is_blinded(packet, md_text)
    if not blind_check["blinded"]:
        raise AssertionError(f"Reviewer packet failed blinding verification: {blind_check}")

    out_json.write_text(json.dumps(packet, indent=2), encoding="utf-8")
    out_internal.write_text(json.dumps(internal_key, indent=2), encoding="utf-8")
    out_md = root / "docs" / "human_review_packet_24_cases.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    return packet


def reconcile_human_review_packet(
    packet_path: Path,
    internal_key_path: Path,
) -> dict[str, Any]:
    """Verify completed independent reviewer judgments against the withheld answer key."""
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    internal = json.loads(internal_key_path.read_text(encoding="utf-8"))
    key_by_id = {c["case_id"]: c for c in internal["cases"]}

    incomplete: list[str] = []
    disagreements: list[dict[str, Any]] = []
    for case in packet.get("cases", []):
        cid = case["case_id"]
        sign = case.get("reviewer_signoff", {})
        if sign.get("status") != "approved" or not sign.get("reviewer_name") or not sign.get(
            "independent_decision"
        ):
            incomplete.append(cid)
            continue

        expected = key_by_id[cid]["written_expectation"]
        rev_dec = str(sign["independent_decision"])
        exp_dec = str(expected["expected_decision"])
        dec_match = rev_dec == exp_dec
        ans_match = True
        if exp_dec == ExpectedDecision.ANSWER.value:
            ans_match = normalize_value(sign.get("independent_answer")) == normalize_value(
                expected.get("expected_answer")
            )
        valid_sets = [set(s) for s in expected.get("acceptable_supporting_record_sets", [])]
        rev_cites = set(sign.get("independent_supporting_record_ids") or [])
        cite_match = (not valid_sets) or (rev_cites in valid_sets)

        if not (dec_match and ans_match and cite_match):
            disagreements.append(
                {
                    "case_id": cid,
                    "reviewer_decision": rev_dec,
                    "expected_decision": exp_dec,
                    "reviewer_answer": sign.get("independent_answer"),
                    "expected_answer": expected.get("expected_answer"),
                    "reviewer_cites": sorted(rev_cites),
                    "acceptable_sets": expected.get("acceptable_supporting_record_sets", []),
                }
            )

    approved = (
        packet.get("human_review_status") == "approved"
        and len(incomplete) == 0
        and len(disagreements) == 0
    )
    return {
        "approved": approved,
        "top_level_status": packet.get("human_review_status"),
        "incomplete_cases": incomplete,
        "disagreements": disagreements,
        "total_cases": len(packet.get("cases", [])),
    }


def build_draft_freeze_manifest(
    *,
    cal_params_path: Path | None = None,
    verifier_report_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Build draft frozen protocol manifest (held_out remains locked until sign-off)."""
    root = repo_root or find_repo_root()
    cfg = load_study_config(repo_root=root)

    packet_path = root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
    packet_status = "missing"
    packet_blinded = False
    if packet_path.exists():
        pkt_data = json.loads(packet_path.read_text(encoding="utf-8"))
        packet_status = str(pkt_data.get("human_review_status", "pending"))
        md_path = root / "docs" / "human_review_packet_24_cases.md"
        md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else None
        packet_blinded = bool(verify_reviewer_packet_is_blinded(pkt_data, md_text)["blinded"])

    dataset_files = sorted(
        [
            *(root / "data" / "splits").glob("*.json*"),
            *(root / "data" / "v2" / "splits").glob("*.json*"),
            *(root / "data" / "audit").glob("*.json"),
            *(root / "data" / "v2" / "verifier_study").glob("*.json*"),
        ]
    )
    code_files = sorted(
        [
            *(root / "src" / "aegis").glob("*.py"),
            *(root / "configs").glob("*.yaml"),
            *(root / "docs").glob("*.md"),
        ]
    )

    dataset_sha256 = {
        str(p.relative_to(root)): _sha256_file(p) for p in dataset_files if p.is_file()
    }
    code_and_doc_sha256 = {
        str(p.relative_to(root)): _sha256_file(p) for p in code_files if p.is_file()
    }

    cal_data = (
        json.loads(cal_params_path.read_text(encoding="utf-8"))
        if cal_params_path and cal_params_path.exists()
        else {}
    )
    ver_data = (
        json.loads(verifier_report_path.read_text(encoding="utf-8"))
        if verifier_report_path and verifier_report_path.exists()
        else {}
    )

    git_commit = current_git_commit(root)
    frozen_exists = (root / cfg["governance"]["freeze_manifest_path"]).exists()

    unresolved_items = [
        (
            f"1. Independent human review sign-off is still '{packet_status}' on blinded packet "
            "artifacts/audits/human_review_packet_24_cases.json (must be 'approved')."
        ),
        (
            f"2. Repository git_commit is '{git_commit}'; commit all frozen code, configs, "
            "datasets, and docs before creating frozen_protocol.json."
        ),
        (
            "3. Confirmatory backend scope must be locked: single-backend Mac 4B "
            "(qwen3:4b-instruct-2507-q4_K_M, 4096 ctx) vs stratified concurrent Mac 4B + "
            "Xiaomi 1.7B (qwen3-1.7b-ollama, 2048 ctx; ADB/llama-server stability issues in "
            "CAL/FIT/VAL)."
        ),
        (
            "4. A1/A3 gate disposition must be signed off: exploratory calibration thresholds "
            "collapsed to 1.000001 on 3/4 strata (constant verbalized confidence) and "
            "verifier gating remained exploratory/inconclusive; confirm retaining A2 vs A0 as "
            "primary confirmatory hypothesis with A1/A3 reported under the frozen gate."
        ),
        (
            "5. Confirm the exact FWER hypothesis family (m tests) for holm_bonferroni_adjust "
            "in confirmatory held_out analysis and sign off whether Track 2 policy validation "
            "runs sequentially after Track 1."
        ),
    ]

    draft = {
        "manifest_status": "DRAFT_PENDING_HUMAN_SIGNOFF",
        "confirmatory_frozen_manifest_exists": frozen_exists,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "project": cfg["project"],
        "dataset_version": V2_DATASET_VERSION,
        "git_commit": git_commit,
        "dataset_sha256": dataset_sha256,
        "code_and_doc_sha256": code_and_doc_sha256,
        "human_review_gate": {
            "human_review_status": packet_status,
            "packet_path": "artifacts/audits/human_review_packet_24_cases.json",
            "packet_blinded_to_oracle": packet_blinded,
            "required_for_freeze": True,
        },
        "prompts_and_contracts": {
            "response_policy": "concise_json_512",
            "max_retries": 0,
            "format_evidence_prompt_source": inspect.getsource(format_evidence_prompt),
            "format_verifier_prompt_source": inspect.getsource(format_verifier_prompt),
        },
        "models_and_inference_settings": {
            "mac_ollama": {
                "model_id": "qwen3:4b-instruct-2507-q4_K_M",
                "provider": "ollama_local",
                "context_length": 4096,
                "temperature": 0.0,
                "seed": int(cfg["splits"]["seed"]),
                "max_tokens": 512,
                "max_retries": 0,
                "timeout_seconds": 180.0,
                "keep_alive": "10m",
                "json_mode_enforced": False,
            },
            "xiaomi_llama_server": {
                "model_id": "qwen3-1.7b-ollama",
                "provider": "xiaomi_llamacpp_adb",
                "context_length": 2048,
                "temperature": 0.0,
                "seed": int(cfg["splits"]["seed"]),
                "max_tokens": 512,
                "max_retries": 0,
                "timeout_seconds": 180.0,
                "extra_params": {
                    "response_format": {"type": "json_object"},
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            },
        },
        "backend_assignment_policy": {
            "assignment_rule": "stratified_sha256_regime_balanced_60mac_40xiaomi",
            "preassignment_seed": int(cfg["splits"]["seed"]),
            "phone_target_fraction": 0.40,
            "eligibility_rule": "prompt_tokens <= backend.context_length - max_tokens - 64",
            "token_counter": "XiaomiLlamaBackend.count_tokens (/tokenize) when phone enabled",
            "same_backend_pairing": (
                "flat and structured candidates for each scenario run on same assigned backend"
            ),
            "cross_checkpoint_analysis_rule": (
                "Analyze mac_ollama (4B) and xiaomi_llama_server (1.7B) separately unless "
                "checkpoint parity is restored."
            ),
            "proposed_confirmatory_roles": {
                "mac_ollama": (
                    "Primary worker (60% target share, N~120/200 on qwen3:4b-instruct-2507-q4_K_M "
                    "at 4096 ctx) plus fallback recovery recorder (recovery_attempts.jsonl)."
                ),
                "xiaomi_llama_server": (
                    "Edge worker (40% target share capped to eligible prompts <= 1472 tokens on "
                    "qwen3-1.7b-ollama at 2048 ctx), receiving paired flat+structured scenarios."
                ),
                "target_mixture_and_weighting": (
                    "If pooled, primary estimand uses equal scenario weight (w_i = 1/N_total) over "
                    "the regime-stratified 60% Mac (4B) / 40% Xiaomi (1.7B) deployed mixture, "
                    "reported strictly alongside separate Mac 4B and Xiaomi 1.7B stratum tables. "
                    "Alternative option prior to approval: Mac-only confirmatory N=200."
                ),
            },
            "confirmatory_backend_scope_lock_status": "PROPOSED_PENDING_APPROVAL",
        },
        "fallback_and_failed_case_policy": {
            "max_retries_per_call": 0,
            "phone_fallback_trigger": (
                "parse_status != 'ok' or execution_status != 'ok' on assigned phone scenario"
            ),
            "allow_mac_recovery_log": True,
            "recovery_isolation_rule": (
                "Original phone failure attempts remain preserved in assigned_records; any Mac "
                "recovery attempts are written separately to recovery_attempts.jsonl and "
                "excluded from primary assigned analyses (reported in sensitivity appendix only)."
            ),
            "mac_failure_rule": (
                "No secondary device fallback; fail closed with parse_status/execution_status "
                "recorded."
            ),
            "primary_failed_case_scoring_and_testing": (
                "Keep all parse_failure and execution_failure rows inside N_total=200 denominator "
                "(utility=-1.0, exact_match=0, correct_abstention=0) and retain all N paired "
                "scenarios in bootstrap, permutation, and McNemar tests without listwise deletion."
            ),
        },
        "calibration_and_exploratory_thresholds": {
            "proposed_a1_a3_disposition": "RECOMMEND_KEEP_EXPLORATORY",
            "proposed_a1_a3_rationale": (
                "Exploratory calibration thresholds collapsed to 1.000001 on 3/4 strata and 0.0 "
                "on mac|structured, and the verifier study was inconclusive; keep A1/A3 collapsed "
                "gates and verifier gating exploratory unless an explicit decision to include them "
                "in confirmatory testing is recorded prior to freeze."
            ),
            "calibration_artifact_path": str(cal_params_path) if cal_params_path else None,
            "exploratory_v2_calibration": cal_data.get("strata", {}),
            "verifier_study": {
                "study_status": "EXPLORATORY_ONLY",
                "confirmatory_role": "excluded_from_confirmatory_gating",
                "source_report": str(verifier_report_path) if verifier_report_path else None,
                "stratum_comparisons": {
                    k: {
                        "self_gate_fit": v.get("self_gate_fit"),
                        "verifier_gate_fit": v.get("verifier_gate_fit"),
                        "verdict": v.get("verdict"),
                    }
                    for k, v in ver_data.get("stratum_comparisons", {}).items()
                },
            },
        },
        "utility_weights": {k: float(v) for k, v in cfg["scoring"]["utility_weights"].items()},
        "catastrophic_confidence_threshold": float(
            cfg["scoring"]["catastrophic_confidence_threshold"]
        ),
        "statistical_analysis_plan": {
            "unit_of_analysis": "independent scenario_id (no listwise deletion on failed runs)",
            "primary_confirmatory_comparison": (
                "A2_provenance_reconciled vs A0_baseline_direct (structured provenance package vs "
                "flat evidence packet)"
            ),
            "secondary_comparisons": [
                "A1_abstention_only vs A0_baseline_direct",
                "A3_aegis_full vs A2_provenance_reconciled",
                "A3_aegis_full vs A0_baseline_direct",
            ],
            "paired_uncertainty_methods": {
                "paired_bootstrap_ci": {
                    "n_resamples": int(cfg["scoring"]["bootstrap_resamples"]),
                    "alpha": float(cfg["scoring"]["alpha_family_wise"]),
                    "seed": int(cfg["splits"]["seed"]),
                    "method": "efron_percentile_scenario_level",
                },
                "paired_permutation_test": {
                    "n_permutations": 5000,
                    "seed": int(cfg["splits"]["seed"]),
                    "method": "two_sided_sign_flip_phipson_smyth",
                },
                "mcnemar_paired_binary": {
                    "endpoint": (
                        "_overall_item_correct (answer_correct if ANSWER else decision_correct)"
                    ),
                    "method": "exact_two_sided_binomial",
                },
                "holm_bonferroni_adjust": {
                    "alpha_fwer": float(cfg["scoring"]["alpha_family_wise"]),
                    "active_default_mode": "R1",
                    "r1_holm_family": [
                        "A2_vs_A0:paired_scenario_utility (5,000-draw MC sign-flip permutation)",
                        "A2_vs_A0:overall_item_correctness (exact two-sided McNemar binomial)",
                    ],
                    "excluded_from_r1_holm_family": [
                        "A1_vs_A0",
                        "A3_vs_A2",
                        "A3_vs_A0",
                        "verifier_gate",
                    ],
                    "r2_optional_family": [
                        "A2_vs_A0",
                        "A1_vs_A0",
                        "A3_vs_A2",
                        "A3_vs_A0",
                    ],
                    "fwer_lock_status": "PROPOSED_R1_READY_FOR_SIGN_OFF",
                },
                "two_way_factorial_effects": {
                    "method": (
                        "OLS contrast coding with scenario_id clustered SEs (cov_type='cluster')"
                    ),
                },
            },
            "track_2_sequencing": (
                "SEQUENTIAL_AFTER_TRACK_1: Track 2 administrative policy-validation experiment "
                "(P0 vs P1) runs after Track 1 held_out confirmatory evaluation."
            ),
            "coverage_and_denominators": (
                "Report N_total coverage, undefined 0/0 rates as null/undefined, "
                "unsupported-among-answered over n_valid_answered, and parse/execution "
                "failures in N_total."
            ),
        },
        "post_exploratory_pilot_decisions": [
            (
                "1. Adopted concise_json_512 prompt policy (<=35 words in reasoning_summary + "
                "compact JSON) after reproducing 512-token truncations on SCN-DEV-CLEA-0003 "
                "and SCN-DEV-TIME-0064."
            ),
            (
                "2. Created AEGIS v2 dataset (2.0.0) with 4 disjoint splits (dev, calibration, "
                "pilot, held_out) and balanced distractors to mitigate v1 surface shortcuts."
            ),
            (
                "3. Fixed metrics.py so 0/0 rates (e.g. A1 unsupported-among-answered at 0/25 "
                "coverage) report null/undefined rather than 0.0."
            ),
            (
                "4. Fixed calibration utility to score per-item ground-truth abstention "
                "(-0.2 false abstention vs +0.8 correct abstention)."
            ),
            (
                "5. Evaluated leak-free verifier gate extension strictly as an exploratory study "
                "on disjoint non-held-out fit/val splits; marked verifier study EXPLORATORY_ONLY."
            ),
            (
                "6. Preserved A2_provenance_reconciled vs A0_baseline_direct as the primary "
                "confirmatory comparison."
            ),
        ],
        "unresolved_items_preventing_freeze": unresolved_items,
    }

    out_path = root / "artifacts" / "manifests" / "draft_frozen_protocol.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(draft, indent=2), encoding="utf-8")
    return draft
