"""Command-line entrypoints for AEGIS dataset, audit, pilot, and local workers."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from aegis.audit import (
    generate_v2_audit_report,
    run_shortcut_cue_diagnostic,
    verify_24_case_audit,
    write_24_case_audit_fixtures,
)
from aegis.backends import (
    MacOllamaBackend,
    XiaomiLlamaBackend,
    verify_mac_ollama_context_fit,
)
from aegis.calibrated_pilot import (
    fit_and_save_v2_calibration,
    run_calibrated_v2_pilot,
)
from aegis.config import find_repo_root
from aegis.confirmatory import (
    dry_run_freeze_and_confirmatory,
    freeze_confirmatory_protocol,
    rehearse_confirmatory_handoff,
    run_confirmatory_v2_evaluation,
    write_confirmatory_report_bundle,
)
from aegis.cost import estimate_run_cost
from aegis.dataset_gen import (
    generate_benchmark_splits,
    load_split_jsonl,
    verify_split_isolation,
)
from aegis.dataset_v2 import generate_v2_splits, verify_v2_disjointness
from aegis.dataset_v3 import generate_v3_splits
from aegis.experiment import (
    compare_backend_worker_runs,
    run_factorial_pilot_dry_run,
    run_local_backend_benchmark,
    run_shared_local_pilot,
    select_stratified_dev_pilot,
)
from aegis.freeze_package import (
    assemble_human_review_audit_packet,
    build_draft_freeze_manifest,
    reconcile_human_review_packet,
    verify_reviewer_packet_is_blinded,
)
from aegis.inspect_eval import run_offline_evaluation_batch
from aegis.metrics import summarize_evaluation_records
from aegis.schemas import ArchitectureId, SplitName
from aegis.verifier_study import (
    generate_verifier_study_splits,
    run_verifier_fit_and_validation,
    verify_all_v2_disjointness,
    write_verifier_preregistration,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="AEGIS Research Framework CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("generate-data", help="Generate dev, calibration, and held_out JSONL splits")
    sub.add_parser("verify-splits", help="Verify split isolation across generated JSONL files")
    sub.add_parser("smoke-check", help="Run zero-cost offline Inspect AI smoke evaluation on dev")

    audit_p = sub.add_parser("run-audit", help="Build and verify the 24-case matched-pair audit")
    audit_p.add_argument("--refresh-fixtures", action="store_true")

    dash_p = sub.add_parser(
        "dashboard",
        help="Launch the log-driven FastAPI operational assurance dashboard",
    )
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8765)

    sub.add_parser(
        "generate-v3",
        help="Generate shortcut-balanced v3 dev/calibration/pilot splits (never touches held_out)",
    )
    sc_p = sub.add_parser(
        "shortcut-diagnostic",
        help="Run development-only regime-lookup and visible shortcut diagnostics (dev -> cal)",
    )
    sc_p.add_argument(
        "--dataset-version",
        choices=["v2", "v3"],
        default="v3",
        help="Dataset split version to audit (default: v3; falls back to v2 if v3 absent).",
    )

    ctx_p = sub.add_parser(
        "check-context-fit",
        help="Verify longest benchmark prompts fit inside Mac Ollama 4,096-token context",
    )
    ctx_p.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    ctx_p.add_argument("--ctx", type=int, default=4096)
    ctx_p.add_argument("--max-tokens", type=int, default=512)
    ctx_p.add_argument("--measure-cold-load", action="store_true")

    pilot_p = sub.add_parser(
        "dev-pilot",
        help="Run 25-scenario (5/regime) 2x2 factorial development pilot (50 gens -> 100 records)",
    )
    pilot_p.add_argument(
        "--mode",
        choices=["dry-run", "local", "live"],
        default="dry-run",
        help="Use 'dry-run' for mock fixture, 'local' for Mac/Xiaomi local backends.",
    )
    pilot_p.add_argument(
        "--backend",
        choices=["mock", "mac_ollama", "xiaomi_llama", "shared"],
        default="mock",
    )
    pilot_p.add_argument("--model", default="mock/deterministic")
    pilot_p.add_argument("--ctx", type=int, default=4096)
    pilot_p.add_argument("--per-regime", type=int, default=5)
    pilot_p.add_argument("--adb-serial", default="3b224aff")
    pilot_p.add_argument("--measure-cold-load", action="store_true")
    pilot_p.add_argument(
        "--run-id", default=None, help="Unique run ID (auto-timestamped if omitted)"
    )

    cmp_p = sub.add_parser(
        "compare-workers",
        help="Compare completed scenarios/min and output validity between two worker run dirs",
    )
    cmp_p.add_argument("--run-a", required=True)
    cmp_p.add_argument("--run-b", required=True)

    sub.add_parser("generate-v2", help="Generate v2 disjoint dev, calibration, pilot, held_out")
    sub.add_parser(
        "run-v2-audit", help="Run v2 audit suite and save artifacts/audits/v2_audit_report.json"
    )

    v2_ctx_p = sub.add_parser(
        "check-v2-context-fit",
        help="Verify v2 longest dev/cal/pilot prompts fit both Mac (4096) and Xiaomi (2048)",
    )
    v2_ctx_p.add_argument("--adb-serial", default="3b224aff")
    v2_ctx_p.add_argument("--max-tokens", type=int, default=512)

    v2_cal_p = sub.add_parser(
        "fit-v2-calibration",
        help="Run concurrent Mac+Xiaomi calibration split and fit per-stratum gates",
    )
    v2_cal_p.add_argument("--cal-run-id", default=None)
    v2_cal_p.add_argument("--adb-serial", default="3b224aff")
    v2_cal_p.add_argument("--phone-fraction", type=float, default=0.40)

    v2_pil_p = sub.add_parser(
        "run-v2-pilot",
        help="Run calibrated preassigned concurrent Mac+Xiaomi v2 pilot",
    )
    v2_pil_p.add_argument("--cal-params", required=True, help="Path to calibration_params.json")
    v2_pil_p.add_argument("--pilot-run-id", default=None)
    v2_pil_p.add_argument("--adb-serial", default="3b224aff")
    v2_pil_p.add_argument("--phone-fraction", type=float, default=0.40)

    sub.add_parser(
        "verify-v2-splits",
        help="Verify disjointness across all v2 splits and verifier fit/val splits",
    )
    sub.add_parser(
        "prepare-verifier-study",
        help="Generate fresh disjoint verifier fit/val splits and write pre-registration criteria",
    )
    ver_p = sub.add_parser(
        "run-verifier-study",
        help="Run concurrent Mac+Xiaomi verifier study on fresh fit and val splits",
    )
    ver_p.add_argument("--fit-run-id", default=None)
    ver_p.add_argument("--saved-fit-dir", default=None)
    ver_p.add_argument("--val-run-id", default=None)
    ver_p.add_argument("--adb-serial", default="3b224aff")
    ver_p.add_argument("--phone-fraction", type=float, default=0.40)

    frz_p = sub.add_parser(
        "build-freeze-package",
        help="Assemble 24-case human-review audit packet and draft frozen protocol manifest",
    )
    frz_p.add_argument(
        "--cal-params",
        default="artifacts/calibration/v2_cal_concurrent_20261209/calibration_params.json",
    )
    frz_p.add_argument(
        "--verifier-report",
        default="artifacts/verifier/verifier_validation_report.json",
    )

    sub.add_parser(
        "verify-reviewer-packet",
        help="Verify blinded 24-case reviewer packet excludes all oracle and expectation answers",
    )
    sub.add_parser(
        "reconcile-reviewer-packet",
        help="Reconcile a completed blinded 24-case reviewer packet against the answer key",
    )
    dry_conf_p = sub.add_parser(
        "dry-run-confirmatory",
        help="Dry-run freeze + confirmatory 2x2 runner against synthetic fixtures in sandbox",
    )
    dry_conf_p.add_argument("--dry-run-id", default=None)

    reh_p = sub.add_parser(
        "rehearse-confirmatory-handoff",
        help="Rehearse freeze, verification, tamper rejection, R1 scoring, & reporting on fixtures",
    )
    reh_p.add_argument("--rehearsal-id", default=None)

    fp_p = sub.add_parser(
        "freeze-protocol",
        help="Create artifacts/manifests/frozen_protocol.json after approved sign-off & clean git",
    )
    fp_p.add_argument("--protocol-mode", choices=["R1", "R2"], default="R1")
    fp_p.add_argument(
        "--cal-params",
        default="artifacts/calibration/v2_cal_concurrent_20261209/calibration_params.json",
    )

    rc_p = sub.add_parser(
        "run-confirmatory",
        help="Run single-pass frozen confirmatory Track 1 evaluation on v2 held_out",
    )
    rc_p.add_argument("--run-id", required=True)
    rc_p.add_argument("--protocol-mode", choices=["R1", "R2"], default="R1")
    rc_p.add_argument(
        "--cal-params",
        default="artifacts/calibration/v2_cal_concurrent_20261209/calibration_params.json",
    )
    rc_p.add_argument("--adb-serial", default="3b224aff")
    rc_p.add_argument("--phone-fraction", type=float, default=0.40)

    rep_p = sub.add_parser(
        "generate-confirmatory-report",
        help="Generate confirmatory JSON report, manuscript table, & poster figure from saved run",
    )
    rep_p.add_argument("--run-dir", required=True)
    rep_p.add_argument("--scenarios-path", required=True)
    rep_p.add_argument("--output-dir", default=None)
    rep_p.add_argument("--is-fixture-test-data", action="store_true")

    cost_p = sub.add_parser("estimate-cost", help="Estimate tokens and USD cost before hosted runs")
    cost_p.add_argument("--split", choices=["dev", "calibration", "held_out"], default="dev")
    cost_p.add_argument("--model", required=True, help="Model ID from configs/cost_model.yaml")

    args = parser.parse_args()
    root = find_repo_root()

    if args.command == "generate-data":
        splits = generate_benchmark_splits(output_dir=root / "data" / "splits")
        report = verify_split_isolation(splits)
        print(json.dumps(report, indent=2))

    elif args.command == "verify-splits":
        splits_dir = root / "data" / "splits"
        v1_splits = [SplitName.DEV, SplitName.CALIBRATION, SplitName.HELD_OUT]
        loaded = {s: load_split_jsonl(splits_dir / f"{s.value}.jsonl") for s in v1_splits}
        print(json.dumps(verify_split_isolation(loaded), indent=2))

    elif args.command == "run-audit":
        audit_dir = root / "data" / "audit"
        if args.refresh_fixtures or not (audit_dir / "audit_24_cases.json").exists():
            write_24_case_audit_fixtures(audit_dir)
        report = verify_24_case_audit(audit_dir)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)

    elif args.command == "dashboard":
        import uvicorn

        from aegis.dashboard.app import create_app

        uvicorn.run(create_app(root), host=args.host, port=args.port)

    elif args.command == "generate-v3":
        summary = generate_v3_splits(root / "data" / "v3" / "splits")
        print(json.dumps(summary, indent=2))

    elif args.command == "shortcut-diagnostic":
        v3_dev = root / "data" / "v3" / "splits" / "dev.jsonl"
        if args.dataset_version == "v3" and v3_dev.exists():
            dev_scns = load_split_jsonl(v3_dev)
            cal_scns = load_split_jsonl(root / "data" / "v3" / "splits" / "calibration.jsonl")
        else:
            dev_scns = load_split_jsonl(root / "data" / "v2" / "splits" / "dev.jsonl")
            cal_scns = load_split_jsonl(root / "data" / "v2" / "splits" / "calibration.jsonl")
        report = run_shortcut_cue_diagnostic(dev_scns, cal_scns)
        print(json.dumps(report, indent=2))

    elif args.command == "check-context-fit":
        all_scns = []
        for s in SplitName:
            all_scns.extend(load_split_jsonl(root / "data" / "splits" / f"{s.value}.jsonl"))
        backend = MacOllamaBackend(model_id=args.model, context_length=args.ctx)
        if args.measure_cold_load:
            backend.unload()
        report = verify_mac_ollama_context_fit(
            scenarios=all_scns, backend=backend, response_reserve_tokens=args.max_tokens
        )
        print(json.dumps(report, indent=2))

    elif args.command == "dev-pilot":
        if args.mode == "live":
            raise SystemExit(
                "Refusing live hosted inference in dev-pilot until calibration artifacts, "
                "cost estimate, and explicit human authorization are confirmed."
            )
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        if args.mode == "dry-run" or args.backend == "mock":
            run_id = args.run_id or f"dev_pilot_dry_{ts}"
            dev_all = load_split_jsonl(root / "data" / "splits" / "dev.jsonl")
            selected = select_stratified_dev_pilot(dev_all, per_regime=args.per_regime)
            summary = run_factorial_pilot_dry_run(
                run_id=run_id,
                model_id=args.model,
                scenarios=selected,
                output_root=root,
            )
            print(json.dumps(summary, indent=2))
        elif args.backend in {"mac_ollama", "shared"}:
            model_name = (
                "qwen3:4b-instruct-2507-q4_K_M"
                if args.model == "mock/deterministic"
                else args.model
            )
            backend = MacOllamaBackend(model_id=model_name, context_length=args.ctx)
            if args.measure_cold_load:
                backend.unload()
            if args.backend == "shared":
                phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
                summary = run_shared_local_pilot(
                    backend, phone, phone.count_tokens,
                    run_id=args.run_id or f"dev_pilot_shared_{ts}",
                    per_regime=args.per_regime,
                    output_root=root,
                )
            else:
                summary = run_local_backend_benchmark(
                    backend=backend,
                    run_id=args.run_id or f"dev_pilot_mac_ollama_{ts}",
                    per_regime=args.per_regime,
                    output_root=root,
                )
            print(json.dumps(summary, indent=2))
        elif args.backend == "xiaomi_llama":
            backend = XiaomiLlamaBackend(adb_serial=args.adb_serial)
            run_id = args.run_id or f"dev_pilot_xiaomi_{ts}"
            summary = run_local_backend_benchmark(
                backend=backend,
                run_id=run_id,
                per_regime=args.per_regime,
                output_root=root,
            )
            print(json.dumps(summary, indent=2))

    elif args.command == "compare-workers":
        report = compare_backend_worker_runs(Path(args.run_a), Path(args.run_b))
        print(json.dumps(report, indent=2))

    elif args.command == "generate-v2":
        v2_dir = root / "data" / "v2" / "splits"
        generate_v2_splits(output_dir=v2_dir)
        print(json.dumps(verify_v2_disjointness(v2_dir), indent=2))

    elif args.command == "run-v2-audit":
        report = generate_v2_audit_report(root=root)
        print(json.dumps(report, indent=2))

    elif args.command == "check-v2-context-fit":
        v2_dir = root / "data" / "v2" / "splits"
        dev_cal_pilot = []
        for sp in [SplitName.DEV, SplitName.CALIBRATION, SplitName.PILOT]:
            dev_cal_pilot.extend(load_split_jsonl(v2_dir / f"{sp.value}.jsonl"))
        mac = MacOllamaBackend(model_id="qwen3:4b-instruct-2507-q4_K_M", context_length=4096)
        phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
        mac_fit = verify_mac_ollama_context_fit(
            dev_cal_pilot, mac, response_reserve_tokens=args.max_tokens
        )
        from aegis.provenance import format_evidence_prompt
        from aegis.schemas import EvidenceCondition

        longest_flat = max(
            dev_cal_pilot, key=lambda sc: len(format_evidence_prompt(sc, EvidenceCondition.FLAT))
        )
        longest_struct = max(
            dev_cal_pilot,
            key=lambda sc: len(format_evidence_prompt(sc, EvidenceCondition.STRUCTURED)),
        )
        phone_probes = {}
        for lbl, scn, cond in [
            ("longest_flat", longest_flat, EvidenceCondition.FLAT),
            ("longest_structured", longest_struct, EvidenceCondition.STRUCTURED),
        ]:
            p = format_evidence_prompt(scn, cond)
            toks = phone.count_tokens(p)
            phone_probes[lbl] = {
                "scenario_id": scn.scenario_id,
                "prompt_tokens": toks,
                "context_length": phone.context_length,
                "headroom_after_prompt": phone.context_length - toks,
                "fits_with_512_reserve": (phone.context_length - toks) >= args.max_tokens + 64,
            }
        print(
            json.dumps(
                {"mac": mac_fit, "xiaomi": {"model_id": phone.model_id, "probes": phone_probes}},
                indent=2,
            )
        )

    elif args.command == "fit-v2-calibration":
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        cal_run_id = args.cal_run_id or f"v2_cal_concurrent_{ts}"
        mac = MacOllamaBackend(model_id="qwen3:4b-instruct-2507-q4_K_M", context_length=4096)
        phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
        art = fit_and_save_v2_calibration(
            mac=mac,
            phone=phone,
            count_phone_tokens=phone.count_tokens,
            cal_run_id=cal_run_id,
            output_root=root,
            phone_target_fraction=args.phone_fraction,
        )
        print(json.dumps(art, indent=2))

    elif args.command == "run-v2-pilot":
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        pilot_run_id = args.pilot_run_id or f"v2_pilot_calibrated_{ts}"
        mac = MacOllamaBackend(model_id="qwen3:4b-instruct-2507-q4_K_M", context_length=4096)
        phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
        rep = run_calibrated_v2_pilot(
            mac=mac,
            phone=phone,
            count_phone_tokens=phone.count_tokens,
            calibration_params_path=Path(args.cal_params),
            pilot_run_id=pilot_run_id,
            output_root=root,
            phone_target_fraction=args.phone_fraction,
        )
        print(json.dumps(rep, indent=2))

    elif args.command == "verify-v2-splits":
        print(json.dumps(verify_all_v2_disjointness(root), indent=2))

    elif args.command == "prepare-verifier-study":
        man = generate_verifier_study_splits(repo_root=root)
        preg = write_verifier_preregistration(root)
        disj = verify_all_v2_disjointness(root)
        print(
            json.dumps(
                {
                    "verifier_splits_manifest": man,
                    "pre_registration_path": str(preg),
                    "all_disjoint": disj["all_disjoint"],
                    "all_groups_counts": disj["all_groups_counts"],
                },
                indent=2,
            )
        )

    elif args.command == "run-verifier-study":
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        fit_id = args.fit_run_id or f"v2_verifier_fit_{ts}"
        val_id = args.val_run_id or f"v2_verifier_val_{ts}"
        mac = MacOllamaBackend(model_id="qwen3:4b-instruct-2507-q4_K_M", context_length=4096)
        phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
        rep = run_verifier_fit_and_validation(
            mac=mac,
            phone=phone,
            count_phone_tokens=phone.count_tokens,
            fit_run_id=fit_id,
            val_run_id=val_id,
            output_root=root,
            phone_target_fraction=args.phone_fraction,
            saved_fit_dir=Path(args.saved_fit_dir) if args.saved_fit_dir else None,
        )
        print(json.dumps(rep, indent=2))

    elif args.command == "build-freeze-package":
        pkt = assemble_human_review_audit_packet(root)
        dr = build_draft_freeze_manifest(
            cal_params_path=root / args.cal_params,
            verifier_report_path=root / args.verifier_report,
            repo_root=root,
        )
        print(
            json.dumps(
                {
                    "human_review_status": pkt["human_review_status"],
                    "packet_cases": pkt["total_cases"],
                    "draft_manifest_status": dr["manifest_status"],
                    "confirmatory_frozen_manifest_exists": dr[
                        "confirmatory_frozen_manifest_exists"
                    ],
                },
                indent=2,
            )
        )

    elif args.command == "verify-reviewer-packet":
        pkt_path = root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
        md_path = root / "docs" / "human_review_packet_24_cases.md"
        pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
        md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else None
        res = verify_reviewer_packet_is_blinded(pkt, md_text)
        res["human_review_status"] = pkt.get("human_review_status")
        res["total_cases"] = pkt.get("total_cases")
        print(json.dumps(res, indent=2))
        if not res["blinded"]:
            raise SystemExit(1)

    elif args.command == "reconcile-reviewer-packet":
        pkt_path = root / "artifacts" / "audits" / "human_review_packet_24_cases.json"
        key_path = root / "artifacts" / "audits" / "audit_24_internal_answer_key.json"
        res = reconcile_human_review_packet(pkt_path, key_path)
        print(json.dumps(res, indent=2))
        if not res["approved"]:
            raise SystemExit(1)

    elif args.command == "dry-run-confirmatory":
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        did = args.dry_run_id or f"confirmatory_fixture_dry_{ts}"
        out = dry_run_freeze_and_confirmatory(dry_run_id=did, repo_root=root)
        print(json.dumps(out, indent=2))

    elif args.command == "rehearse-confirmatory-handoff":
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        rid = args.rehearsal_id or f"handoff_rehearsal_{ts}"
        out = rehearse_confirmatory_handoff(rehearsal_id=rid, repo_root=root)
        print(json.dumps(out, indent=2))

    elif args.command == "freeze-protocol":
        man = freeze_confirmatory_protocol(
            cal_params_path=root / args.cal_params,
            protocol_mode=args.protocol_mode,
            repo_root=root,
            require_clean_git=True,
        )
        print(man.model_dump_json(indent=2))

    elif args.command == "run-confirmatory":
        disj = verify_all_v2_disjointness(root)
        if not disj["all_disjoint"]:
            raise SystemExit("Refusing confirmatory run: v2 split disjointness check failed.")
        mac = MacOllamaBackend(model_id="qwen3:4b-instruct-2507-q4_K_M", context_length=4096)
        phone = XiaomiLlamaBackend(adb_serial=args.adb_serial)
        rep = run_confirmatory_v2_evaluation(
            mac=mac,
            phone=phone,
            count_phone_tokens=phone.count_tokens,
            calibration_params_path=root / args.cal_params,
            confirmatory_run_id=args.run_id,
            protocol_mode=args.protocol_mode,
            output_root=root,
            phone_target_fraction=args.phone_fraction,
        )
        bundle = write_confirmatory_report_bundle(
            run_dir=Path(rep["raw_run_dir"]),
            scenarios_path=root / "data" / "v2" / "splits" / "held_out.jsonl",
            report_data=rep,
            output_dir=root / "artifacts" / "confirmatory" / args.run_id,
            is_fixture_test_data=False,
        )
        print(json.dumps({"confirmatory_run": rep, "report_bundle": bundle}, indent=2))

    elif args.command == "generate-confirmatory-report":
        out_bundle = write_confirmatory_report_bundle(
            run_dir=Path(args.run_dir),
            scenarios_path=Path(args.scenarios_path),
            output_dir=Path(args.output_dir) if args.output_dir else None,
            is_fixture_test_data=True if args.is_fixture_test_data else None,
        )
        print(json.dumps(out_bundle, indent=2))

    elif args.command == "smoke-check":
        dev_path = root / "data" / "splits" / "dev.jsonl"
        if not dev_path.exists():
            generate_benchmark_splits(output_dir=root / "data" / "splits")
        dev_scenarios = load_split_jsonl(dev_path)
        by_regime: dict[str, list] = {}
        for scn in dev_scenarios:
            by_regime.setdefault(scn.degradation_regime.value, []).append(scn)
        smoke_subset = [scn for group in by_regime.values() for scn in group[:2]]
        scn_map = {s.scenario_id: s for s in smoke_subset}
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        summaries = {}
        for arch in ArchitectureId:
            _, records = run_offline_evaluation_batch(
                scenarios=smoke_subset,
                architecture_id=arch,
                run_id=f"smoke_{arch.value}_{ts}",
                output_root=root,
                use_inspect_runner=True,
            )
            summaries[arch.value] = summarize_evaluation_records(records, scn_map)
        print(json.dumps(summaries, indent=2))

    elif args.command == "estimate-cost":
        split_path = root / "data" / "splits" / f"{args.split}.jsonl"
        if not split_path.exists():
            generate_benchmark_splits(output_dir=root / "data" / "splits")
        scenarios = load_split_jsonl(split_path)
        est = estimate_run_cost(scenarios=scenarios, model_id=args.model)
        print(json.dumps(est.__dict__, indent=2))


if __name__ == "__main__":
    main()
