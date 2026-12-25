# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""CLI for isolated Task Program debugging and independent evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import SystemRandom
import shutil
import sys
import tempfile
import time

from ._codex import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    DEFAULT_SERVICE_TIER,
    SKILL,
    find_codex_binary,
    run_native,
)
from ._diagnose import (
    format_diagnosis_summary,
    format_multi_seed_diagnosis_summary,
    run_diagnosis_in_process,
    run_diagnosis_sandboxed,
    run_multi_seed_diagnosis_in_process,
)
from ._evaluator import (
    DEFAULT_LOCK_PATH,
    MAX_EVAL_WORKERS,
    SimBridge,
    evaluate_independent,
    prune_scratch_caches,
    run_reset_sanity_probe,
    seed_dexsim_mesh_cache,
    seed_validated_grasp_cache,
)
from ._isolate import DEFAULT_ADMIT_GIB, DEFAULT_STOP_GIB, check, child, sandbox
from ._workspace import (
    VALID_RENDERERS,
    attach_preflight_diagnosis,
    audit_submission,
    count_deployment_segments,
    review_candidate,
    stage_workspace,
)

__all__: list[str] = []

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SKILL_DIR = REPO_ROOT / ".agents" / "skills" / SKILL
DEFAULT_DATA_ROOT = Path.home() / ".cache" / "embodichain_data"
DEFAULT_AUTH_PATH = Path.home() / ".codex" / "auth.json"
DEFAULT_DEV_VERIFY_SEEDS = "101,202"
LONG_HORIZON_SEGMENT_THRESHOLD = 10
LONG_HORIZON_DEV_VERIFY_SEEDS = (101, 202, 303, 404)
DEFAULT_EVAL_WORKERS = 2


def _parse_dev_verify_seeds(
    raw: str | None,
    dev_seed: int,
    *,
    segment_count: int | None = None,
) -> tuple[int, ...]:
    if raw is None or not raw.strip():
        return ()
    if raw.strip().lower() == "auto":
        pool = (
            LONG_HORIZON_DEV_VERIFY_SEEDS
            if (
                segment_count is not None
                and segment_count >= LONG_HORIZON_SEGMENT_THRESHOLD
            )
            else (101, 202)
        )
        return tuple(s for s in pool if s != dev_seed)
    seeds = tuple(int(item) for item in raw.split(",") if item.strip())
    if dev_seed in seeds or len(set(seeds)) != len(seeds):
        raise ValueError(
            "Development verification seeds must be distinct and exclude the primary dev seed"
        )
    return seeds


def _parse_seeds(
    raw: str | None,
    dev_seed: int,
    *,
    exclude: tuple[int, ...] = (),
    allow_empty: bool = False,
) -> tuple[int, ...]:
    forbidden = {dev_seed, *exclude}
    if raw is None:
        sampled = SystemRandom().sample(range(2**31), len(forbidden) + 2)
        return tuple(seed for seed in sampled if seed not in forbidden)[:2]
    seeds = tuple(int(item) for item in raw.split(",") if item.strip())
    if not seeds and not allow_empty:
        raise ValueError("Specify at least one confirmation seed or use --skip-eval")
    if len(set(seeds)) != len(seeds) or forbidden.intersection(seeds):
        raise ValueError(
            "Confirmation seeds must be distinct and exclude all development seeds"
        )
    return seeds


def _cmd_run(args: argparse.Namespace) -> int:
    if not (1 <= args.eval_workers <= MAX_EVAL_WORKERS):
        raise ValueError(
            f"--eval-workers must be in [1, {MAX_EVAL_WORKERS}], got {args.eval_workers}"
        )
    fault_spec = (
        json.loads(Path(args.fault_file).read_text(encoding="utf-8"))
        if args.fault_file
        else None
    )
    deployment_path = Path(args.deployment)
    segment_count = (
        count_deployment_segments(deployment_path)
        if str(args.dev_verify_seeds or "").strip().lower() == "auto"
        else None
    )
    dev_verify_seeds = _parse_dev_verify_seeds(
        args.dev_verify_seeds, args.seed, segment_count=segment_count
    )
    confirm_seeds = _parse_seeds(
        args.confirm_seeds,
        args.seed,
        exclude=dev_verify_seeds,
        allow_empty=args.skip_eval,
    )
    output_dir = Path(args.output).resolve()
    job = stage_workspace(
        deployment_path,
        output_dir,
        repo_root=REPO_ROOT,
        skill_dir=Path(args.skill_dir).resolve(),
        dev_seed=args.seed,
        dev_verify_seeds=dev_verify_seeds,
        confirm_seeds=confirm_seeds,
        blind_mask=args.blind_mask,
        fault_spec=fault_spec,
        renderer=args.renderer,
        disable_sensor=not args.enable_sensor,
    )

    data_root = Path(args.data_root).expanduser().resolve()
    cache_root = output_dir
    ephemeral_cache_root = False
    if args.cache_dir:
        parent = Path(args.cache_dir).resolve()
        parent.mkdir(parents=True, exist_ok=True)
        cache_root = Path(tempfile.mkdtemp(prefix="tp-", dir=parent))
        ephemeral_cache_root = True
    sim_cache_dir = cache_root / "sim_cache"
    eval_cache_dir = cache_root / "eval_cache"
    grasp_seed = (
        Path(args.grasp_cache_seed).expanduser().resolve()
        if args.grasp_cache_seed
        else None
    )
    seed_validated_grasp_cache(grasp_seed, sim_cache_dir)
    seed_validated_grasp_cache(grasp_seed, eval_cache_dir)
    seed_dexsim_mesh_cache(sim_cache_dir)
    seed_dexsim_mesh_cache(eval_cache_dir)

    def _cleanup_caches() -> dict | None:
        if args.keep_caches:
            return None
        targets = (
            (cache_root,) if ephemeral_cache_root else (sim_cache_dir, eval_cache_dir)
        )
        return prune_scratch_caches(*targets)

    stats: dict = {}
    bridge = SimBridge(
        job,
        repo_root=REPO_ROOT,
        data_root=data_root,
        cache_dir=sim_cache_dir,
        dev_seed=args.seed,
        dev_verify_seeds=dev_verify_seeds,
        device=args.device,
        renderer=job.renderer,
        disable_sensor=not args.enable_sensor,
        per_call_timeout_s=args.sim_timeout,
        lock_paths=(Path(args.lock_path),),
        admit_gib=args.admit_gib,
        stop_gib=args.stop_gib,
        min_gpu_free_mib=args.min_gpu_mib,
        eval_workers=args.eval_workers,
        use_resident_worker=not args.no_resident_worker,
        stats=stats,
    )

    preflight_started = time.monotonic()
    sanity_probe: dict | None = None
    preflight_diag_summary: dict | None = None
    agent_error: str | None = None
    agent_wall_s = 0.0
    try:
        if not args.skip_sanity_probe:
            if args.no_resident_worker:
                sanity_probe = run_reset_sanity_probe(
                    job,
                    repo_root=REPO_ROOT,
                    data_root=data_root,
                    cache_dir=sim_cache_dir,
                    device=args.device,
                    renderer=job.renderer,
                    max_z_drop_m=args.sanity_max_z_drop,
                    timeout_s=args.sim_timeout,
                    lock_paths=(Path(args.lock_path),),
                    admit_gib=args.admit_gib,
                    stop_gib=args.stop_gib,
                    min_gpu_free_mib=args.min_gpu_mib,
                )
            else:
                sanity_probe = bridge.run_preflight_sanity(
                    max_z_drop_m=args.sanity_max_z_drop,
                )
            if not sanity_probe["passed"]:
                bridge.close()
                cache_cleanup = _cleanup_caches()
                report = {
                    "schema": "task-program-agent-report/v3",
                    "status": "blocked_scene_sanity",
                    "deployment": str(job.selector_source),
                    "renderer": job.renderer,
                    "renderer_reason": job.renderer_reason,
                    "program_segment_count": job.program_segment_count,
                    "dev_seed": args.seed,
                    "dev_verify_seeds": list(dev_verify_seeds),
                    "blind_mask": args.blind_mask,
                    "fault_id": fault_spec.get("id") if fault_spec else None,
                    "sanity_probe": sanity_probe,
                    "preflight_wall_s": round(time.monotonic() - preflight_started, 3),
                    "agent_wall_s": 0.0,
                    "agent_error": None,
                    "agent_stats": stats,
                    "submitted_stock_passed": False,
                    "submitted_dev_gate_passed": False,
                    "integrity": None,
                    "independent_eval": None,
                    "cache_cleanup": cache_cleanup,
                }
                report_path = output_dir / "report.json"
                report_path.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                print(
                    json.dumps(
                        {
                            "status": "blocked_scene_sanity",
                            "anomalies": sanity_probe["anomalies"],
                            "report": str(report_path),
                        },
                        ensure_ascii=False,
                    )
                )
                return 1

        if not args.no_resident_worker and not args.skip_preflight_diagnose:
            preflight_diag = bridge.run_preflight_diagnose()
            if preflight_diag is not None:
                diag_report, diag_text = preflight_diag
                attach_preflight_diagnosis(job, diag_report, diag_text)
                preflight_diag_summary = {
                    "seed": diag_report.get("seed"),
                    "success": bool(diag_report.get("success")),
                    "segments_passed": diag_report.get("segments_passed"),
                    "segments_total": diag_report.get("segments_total"),
                    "first_failure": diag_report.get("first_failure"),
                    "wall_s": stats.get("preflight_diag_wall_s"),
                }

        preflight_wall_s = round(time.monotonic() - preflight_started, 3)
        binary = find_codex_binary(Path(args.codex_bin) if args.codex_bin else None)
        auth = Path(args.auth_json).expanduser().resolve(strict=True)
        service_tier = "priority" if args.fast else args.service_tier
        started = time.monotonic()
        deadline = started + args.wall_seconds
        bridge.deadline = deadline
        if bridge._resident is not None:
            bridge._resident.deadline = deadline

        if preflight_diag_summary is not None:
            if preflight_diag_summary["success"]:
                triage_clause = (
                    "Host preflight static contract (/job/frozen/preflight_contract.json) and "
                    f"baseline diagnosis on dev_seed={args.seed} ALREADY PASSED "
                    "(see /job/TASK_BRIEF.md and /job/frozen/preflight_diagnosis.json). "
                    "Do NOT run inspect_deployment.py or repeat an unchanged baseline --diagnose; "
                )
                if dev_verify_seeds:
                    triage_clause += (
                        "immediately run sim_python(args=['--verify-dev-seeds']) to verify all "
                        f"development seeds {list((args.seed, *dev_verify_seeds))} before making any edits."
                    )
                else:
                    triage_clause += "run sim_python(args=[]) to record the qualifying stock trajectory before concluding."
            else:
                triage_clause = (
                    "Host preflight ALREADY ran static inspection (/job/frozen/preflight_contract.json) "
                    f"and baseline physical diagnosis on dev_seed={args.seed} (in /job/TASK_BRIEF.md and "
                    "/job/frozen/preflight_diagnosis.json, including scene geometry bounds/limits and "
                    "failing-segment trace, with passing prefix checkpoints cached in the warm simulator). "
                    "Do NOT waste a call on inspect_deployment.py or an unchanged baseline --diagnose. "
                )
                if dev_verify_seeds:
                    triage_clause += (
                        "Edit YAML directly from the preflight diagnosis (or use --resume-from-segment auto "
                        "for late segments, or --diagnose --all-dev-seeds for cross-seed triage), iterate via "
                        "sim_python(args=[]), then BEFORE concluding run sim_python(args=['--verify-dev-seeds']) "
                        f"and confirm ALL development seeds {list((args.seed, *dev_verify_seeds))} pass from segment 0."
                    )
                else:
                    triage_clause += (
                        "Edit YAML directly from the preflight diagnosis and verify your final YAML with "
                        "sim_python(args=[]) from segment 0 cleanly with margin for unseen seeds."
                    )
            gate_clause = triage_clause
        elif dev_verify_seeds:
            gate_clause = (
                "Read /job/frozen/preflight_contract.json instead of running inspect_deployment.py. "
                "Start with sim_python(args=['--diagnose']) for one-pass structured physical "
                "triage (first failure layer, grasp cache/cone coverage, scene geometry, failing-segment "
                "trace, joint jumps, object displacements, final acceptance), or use sim_python(args=['--diagnose', "
                "'--all-dev-seeds']) to rank cross-seed fragile segments in one warm call. "
                "When debugging a late segment k >= 1, you "
                "may use sim_python(args=['--resume-from-segment', 'auto']) for fast inner-loop "
                "diagnosis from the cached passing prefix checkpoint. Iterate on the primary dev "
                "seed via sim_python(args=[]), then BEFORE concluding run "
                "sim_python(args=['--verify-dev-seeds']) and verify ALL "
                f"development seeds {list((args.seed, *dev_verify_seeds))} pass cleanly from "
                "segment 0 on your final YAML (use sim_python(args=['--stock-seed', '<seed>']) "
                "or ['--diagnose', '--seed', '<seed>'] to debug any single failing dev seed)."
            )
        else:
            gate_clause = (
                "Read /job/frozen/preflight_contract.json instead of running inspect_deployment.py. "
                "Start with sim_python(args=['--diagnose']) for one-pass structured physical "
                "triage, and verify your final YAML with sim_python(args=[]) so it passes the "
                "full unmodified Task Program run from segment 0 cleanly with margin for unseen seeds."
            )

        prompt = (
            f"Use ${SKILL}. Read /job/TASK_BRIEF.md and debug /job/task.yaml. "
            f"{gate_clause} Edit only /job/editable/integration.yaml and/or "
            f"/job/editable/execution_policy.yaml. Keep all frozen contracts, validators, and "
            f"acceptance rules intact. Budget: {args.max_sim_calls} sim_python calls, "
            f"{args.wall_seconds:g} seconds total. Reserve time and calls for final verification."
        )

        try:
            run_native(
                job.work_dir,
                REPO_ROOT,
                output_dir,
                binary,
                auth,
                prompt,
                bridge,
                lambda: check(
                    started, args.wall_seconds, stats, stop_gib=args.stop_gib
                ),
                stats,
                model=args.model,
                effort=args.effort,
                service_tier=service_tier,
                stop_usd=args.stop_usd,
                stop_tokens=args.stop_tokens,
                max_sim_calls=args.max_sim_calls,
                deadline=deadline,
                masked_paths=job.masked_paths,
            )
        except Exception as err:
            agent_error = f"{type(err).__name__}: {err}"
        agent_wall_s = round(time.monotonic() - started, 3)
    finally:
        # Always tear down the resident worker before independent evaluation so
        # RAM/VRAM are fully freed and evaluation runs in cold read-only sandboxes.
        bridge.close()

    integrity = audit_submission(output_dir)

    independent = None
    status = "failed"
    dev_pass = bool(
        agent_error is None
        and stats.get("best_stock_score", (False,))[0]
        and stats.get("best_stock_hashes") == integrity["submitted_hashes"]
    )
    dev_gate_pass = bool(
        agent_error is None
        and stats.get("best_dev_gate_score", (False,))[0]
        and stats.get("best_dev_gate_hashes") == integrity["submitted_hashes"]
    )
    required_dev_pass = dev_gate_pass if dev_verify_seeds else dev_pass
    if not integrity["passed"]:
        status = "rejected_integrity"
    elif agent_error is None and not args.skip_eval:
        eval_seeds = (args.seed, *confirm_seeds)
        use_single_boot_eval = args.eval_mode == "single-boot" or (
            args.eval_mode == "auto"
            and not args.no_resident_worker
            and len(eval_seeds) > 1
        )
        independent = evaluate_independent(
            output_dir,
            repo_root=REPO_ROOT,
            data_root=data_root,
            cache_dir=eval_cache_dir,
            seeds=eval_seeds,
            device=args.device,
            renderer=job.renderer,
            disable_sensor=not args.enable_sensor,
            per_seed_timeout_s=args.sim_timeout,
            lock_paths=(Path(args.lock_path),),
            admit_gib=args.admit_gib,
            stop_gib=args.stop_gib,
            min_gpu_free_mib=args.min_gpu_mib,
            max_workers=args.eval_workers,
            single_boot=use_single_boot_eval,
        )
        status = (
            "verified" if required_dev_pass and independent["all_passed"] else "failed"
        )
    elif agent_error is None:
        status = "completed_unverified"

    cache_cleanup = _cleanup_caches()
    report = {
        "schema": "task-program-agent-report/v3",
        "status": status,
        "deployment": str(job.selector_source),
        "renderer": job.renderer,
        "renderer_reason": job.renderer_reason,
        "program_segment_count": job.program_segment_count,
        "dev_seed": args.seed,
        "dev_verify_seeds": list(dev_verify_seeds),
        "eval_workers": args.eval_workers,
        "eval_mode": args.eval_mode,
        "resident_worker": not args.no_resident_worker,
        "blind_mask": args.blind_mask,
        "fault_id": fault_spec.get("id") if fault_spec else None,
        "model": args.model,
        "effort": args.effort,
        "service_tier": stats.get("active_service_tier") or service_tier,
        "sanity_probe": sanity_probe,
        "preflight_wall_s": preflight_wall_s,
        "preflight_diagnosis": preflight_diag_summary,
        "agent_wall_s": agent_wall_s,
        "agent_error": agent_error,
        "agent_stats": stats,
        "submitted_stock_passed": dev_pass,
        "submitted_dev_gate_passed": dev_gate_pass,
        "integrity": {k: v for k, v in integrity.items() if k != "diffs"},
        "independent_eval": independent,
        "cache_cleanup": cache_cleanup,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"status": status, "report": str(report_path)}, ensure_ascii=False)
    )
    return 0 if status in {"verified", "completed_unverified"} else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    report, _ = review_candidate(Path(args.job_dir))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "diffs"},
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["passed"] else 1


def _cmd_diagnose(args: argparse.Namespace) -> int:
    selector = Path(args.deployment).resolve(strict=True)
    seed_list: list[int] = (
        [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
        if args.seeds
        else [int(args.seed)]
    )
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError(f"Diagnosis seeds must be non-empty and distinct: {seed_list}")
    is_multi = len(seed_list) > 1

    if args.sandboxed:
        data_root = Path(args.data_root).expanduser().resolve()
        with tempfile.TemporaryDirectory(prefix="tp-diag-") as td:
            tmp = Path(td)
            primary = seed_list[0]
            forbidden = set(seed_list)
            confirm = primary + 100001
            while confirm in forbidden:
                confirm += 1
            job = stage_workspace(
                selector,
                tmp / "stage",
                repo_root=REPO_ROOT,
                skill_dir=DEFAULT_SKILL_DIR,
                dev_seed=primary,
                dev_verify_seeds=tuple(seed_list[1:]),
                confirm_seeds=(confirm,),
                renderer=args.renderer,
                disable_sensor=not args.enable_sensor,
            )
            cache_dir = (
                Path(args.cache_dir).resolve() if args.cache_dir else (tmp / "cache")
            )
            grasp_seed = (
                Path(args.grasp_cache_seed).expanduser().resolve()
                if args.grasp_cache_seed
                else None
            )
            seed_validated_grasp_cache(grasp_seed, cache_dir)
            seed_dexsim_mesh_cache(cache_dir)
            out_json = (
                Path(args.output).resolve() if args.output else (tmp / "diagnosis.json")
            )
            effective_device = args.device or (
                "cuda:0" if job.physics == "newton" else "cpu"
            )
            report, _rc, _wall = run_diagnosis_sandboxed(
                "/job/task.yaml",
                work_dir=job.work_dir,
                repo_root=REPO_ROOT,
                data_root=data_root,
                cache_dir=cache_dir,
                out_json_host=out_json,
                log_path=tmp / "diag.log",
                seed=primary,
                seeds=seed_list if is_multi else None,
                device=effective_device,
                renderer=job.renderer,
                disable_sensor=not args.enable_sensor,
                timeout_s=args.sim_timeout * max(1, len(seed_list)),
                lock_paths=(Path(args.lock_path),),
                admit_gib=args.admit_gib,
                stop_gib=args.stop_gib,
                min_gpu_free_mib=args.min_gpu_mib,
            )
    else:
        if is_multi:
            report = run_multi_seed_diagnosis_in_process(
                selector,
                seeds=seed_list,
                device=args.device,
                renderer=args.renderer,
                disable_sensor=not args.enable_sensor,
            )
        else:
            report = run_diagnosis_in_process(
                selector,
                seed=seed_list[0],
                device=args.device,
                renderer=args.renderer,
                disable_sensor=not args.enable_sensor,
            )
        if args.output:
            out_path = Path(args.output).resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

    if is_multi:
        print(format_multi_seed_diagnosis_summary(report))
        return 0 if report.get("all_passed") else 1
    print(format_diagnosis_summary(report))
    return 0 if report.get("success") else 1


def _cmd_smoke(args: argparse.Namespace) -> int:
    output_dir = Path(args.output).resolve()
    work_dir = output_dir / "job"
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "frozen").mkdir(exist_ok=True)
    (work_dir / "editable").mkdir(exist_ok=True)
    (work_dir / "scratch").mkdir(exist_ok=True)
    (work_dir / "task.yaml").write_text("# smoke\n", encoding="utf-8")
    shutil.copytree(
        Path(args.skill_dir).resolve(), work_dir / ".agents" / "skills" / SKILL
    )
    src = output_dir / "empty_src"
    src.mkdir(exist_ok=True)

    binary = find_codex_binary(Path(args.codex_bin) if args.codex_bin else None)
    auth = Path(args.auth_json).expanduser().resolve(strict=True)
    service_tier = "priority" if args.fast else args.service_tier
    stats: dict = {"probe_passed": False}
    started = time.monotonic()

    def simulate(sim_args: list[str]) -> str:
        if sim_args != ["scratch/probe.py"]:
            raise ValueError(f"Expected ['scratch/probe.py'], got {sim_args!r}")
        log = output_dir / "runs" / "smoke_probe.log"
        log.parent.mkdir(exist_ok=True)
        with (
            log.open("xb") as stdout,
            child(
                sandbox(work_dir, gpu=False)
                + ["--unshare-net", "--", "/usr/bin/python3", "scratch/probe.py"],
                log.with_suffix(".stderr.log"),
                stdout=stdout,
            ) as proc,
        ):
            code = proc.wait(10)
        output = log.read_text(encoding="utf-8", errors="replace")
        stats["probe_exit_code"] = code
        stats["probe_passed"] = code == 0 and output.strip() == "221"
        return f"Probe exit {code}\n" + output[-200:]

    run_native(
        work_dir,
        src,
        output_dir,
        binary,
        auth,
        (
            f"Use ${SKILL}. This is an infrastructure smoke test with no robot task. "
            "Write scratch/probe.py printing 17*13, run it using sim_python with "
            "args ['scratch/probe.py'], and conclude with the number only."
        ),
        simulate,
        lambda: check(started, 120, stats, stop_gib=args.stop_gib),
        stats,
        model=args.model,
        effort=args.effort,
        service_tier=service_tier,
        stop_usd=args.stop_usd,
        max_sim_calls=1,
    )
    stats["smoke_passed"] = (
        stats["probe_passed"] and stats.get("last_message", "").strip() == "221"
    )
    (output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0 if stats["smoke_passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the Task Program agent command-line interface.

    Returns:
        A parser with a dispatch handler for each subcommand.
    """
    parser = argparse.ArgumentParser(
        prog="python -m embodichain.gen_sim.task_program_agent",
        description="Native Codex harness for isolated Task Program debugging and verification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_codex(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--effort", default=DEFAULT_EFFORT)
        p.add_argument(
            "--service-tier",
            default=DEFAULT_SERVICE_TIER,
            help="Codex speed tier: priority (Fast), ultrafast, or default.",
        )
        p.add_argument(
            "--fast",
            action="store_true",
            help="Shorthand for --service-tier priority (Codex Fast mode).",
        )
        p.add_argument(
            "--stop-usd",
            type=float,
            default=None,
            help="Optional advisory spend cutoff in USD (default: unlimited for local Codex).",
        )
        p.add_argument(
            "--stop-tokens",
            type=int,
            default=None,
            help="Optional cumulative token ceiling for runaway-cost protection (default: unlimited).",
        )
        p.add_argument("--codex-bin", default=None)
        p.add_argument("--auth-json", default=str(DEFAULT_AUTH_PATH))
        p.add_argument("--skill-dir", default=str(DEFAULT_SKILL_DIR))
        p.add_argument("--stop-gib", type=float, default=DEFAULT_STOP_GIB)

    run_p = sub.add_parser(
        "run", help="Stage one Task Program job, run native Codex, and verify."
    )
    add_common_codex(run_p)
    run_p.add_argument(
        "--deployment", required=True, help="Path to task.<embodiment>.yaml"
    )
    run_p.add_argument("--output", required=True, help="Fresh output directory")
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument(
        "--dev-verify-seeds",
        default=DEFAULT_DEV_VERIFY_SEEDS,
        help=(
            "Comma-separated extra development seeds for the pre-submission multi-seed "
            "robustness gate (default: '101,202'; pass 'auto' for 4 extra seeds on "
            ">=10-segment long-horizon tasks or '' to disable). Strictly disjoint "
            "from held-out --confirm-seeds."
        ),
    )
    run_p.add_argument(
        "--confirm-seeds",
        help="One or more comma-separated held-out seeds (default: two private random seeds)",
    )
    run_p.add_argument(
        "--renderer",
        default="auto",
        choices=sorted(VALID_RENDERERS),
        help=(
            "DexSim renderer mode (default: 'auto' selects 'hybrid' for standard Y-up "
            ".glb collision meshes and 'no-render' for pre-baked *-zup.glb or non-GLB scenes)."
        ),
    )
    run_p.add_argument(
        "--skip-sanity-probe",
        action="store_true",
        help="Skip the pre-agent reset physics sanity probe.",
    )
    run_p.add_argument(
        "--skip-preflight-diagnose",
        action="store_true",
        help="Skip the warm preflight baseline dev_seed diagnosis (by default run on the resident worker before Codex starts).",
    )
    run_p.add_argument(
        "--sanity-max-z-drop",
        type=float,
        default=0.25,
        help="Maximum allowed dynamic object drop below init_pos.z during sanity probe (meters).",
    )
    run_p.add_argument(
        "--blind-mask", action="store_true", help="Mask target task dir under /src"
    )
    run_p.add_argument("--fault-file", default=None, help="JSON fault-injection spec")
    run_p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    run_p.add_argument("--cache-dir", default=None)
    run_p.add_argument(
        "--grasp-cache-seed",
        default=None,
        help="Optional directory of precomputed validated grasp *.pt files to seed into sim/eval caches.",
    )
    run_p.add_argument(
        "--device", default=None, help="Override simulator device (default: cpu/cuda:0)"
    )
    run_p.add_argument("--enable-sensor", action="store_true")
    run_p.add_argument("--wall-seconds", type=float, default=1200.0)
    run_p.add_argument("--sim-timeout", type=float, default=360.0)
    run_p.add_argument("--max-sim-calls", type=int, default=25)
    run_p.add_argument("--lock-path", default=str(DEFAULT_LOCK_PATH))
    run_p.add_argument("--admit-gib", type=float, default=DEFAULT_ADMIT_GIB)
    run_p.add_argument("--min-gpu-mib", type=int, default=2048)
    run_p.add_argument(
        "--eval-workers",
        type=int,
        default=DEFAULT_EVAL_WORKERS,
        help=(
            f"Max concurrent RAM/VRAM-gated seed workers for --verify-dev-seeds and "
            f"per-seed independent_eval (1..{MAX_EVAL_WORKERS}, default: {DEFAULT_EVAL_WORKERS})."
        ),
    )
    run_p.add_argument(
        "--eval-mode",
        default="auto",
        choices=("auto", "single-boot", "per-seed"),
        help=(
            "Independent evaluation execution mode: 'single-boot' runs all eval seeds inside "
            "one isolated read-only /bundle + eval_cache sandbox (1 cold boot, low RAM); "
            "'per-seed' spawns a separate cold sandbox per seed; 'auto' (default) uses "
            "'single-boot' for multi-seed runs unless --no-resident-worker is set."
        ),
    )
    run_p.add_argument(
        "--no-resident-worker",
        action="store_true",
        help="Disable the persistent sandboxed GPU resident worker (fall back to cold subprocesses per sim_python call).",
    )
    run_p.add_argument(
        "--keep-caches",
        action="store_true",
        help="Retain ephemeral sim_cache/eval_cache directories after the run finishes (default: auto-prune to prevent disk bloat).",
    )
    run_p.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip independent verification and allow an empty --confirm-seeds list.",
    )
    run_p.set_defaults(handler=_cmd_run)

    diag_p = sub.add_parser(
        "diagnose",
        help="Run a one-pass read-only physical diagnosis on any Task Program deployment.",
    )
    diag_p.add_argument(
        "--deployment", required=True, help="Path to task.<embodiment>.yaml"
    )
    diag_p.add_argument("--seed", type=int, default=0)
    diag_p.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seeds for single-boot warm multi-seed diagnosis (overrides --seed).",
    )
    diag_p.add_argument(
        "--renderer",
        default="auto",
        choices=sorted(VALID_RENDERERS),
    )
    diag_p.add_argument("--device", default=None)
    diag_p.add_argument("--enable-sensor", action="store_true")
    diag_p.add_argument(
        "--output",
        default=None,
        help="Optional JSON path to write full diagnosis report",
    )
    diag_p.add_argument(
        "--sandboxed",
        action="store_true",
        help="Run diagnosis inside an isolated offline GPU bubblewrap sandbox.",
    )
    diag_p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    diag_p.add_argument("--cache-dir", default=None)
    diag_p.add_argument("--grasp-cache-seed", default=None)
    diag_p.add_argument("--sim-timeout", type=float, default=360.0)
    diag_p.add_argument("--lock-path", default=str(DEFAULT_LOCK_PATH))
    diag_p.add_argument("--admit-gib", type=float, default=DEFAULT_ADMIT_GIB)
    diag_p.add_argument("--stop-gib", type=float, default=DEFAULT_STOP_GIB)
    diag_p.add_argument("--min-gpu-mib", type=int, default=2048)
    diag_p.set_defaults(handler=_cmd_diagnose)

    audit_p = sub.add_parser("audit", help="Re-run offline submission integrity audit.")
    audit_p.add_argument("--job-dir", required=True)
    audit_p.set_defaults(handler=_cmd_audit)

    smoke_p = sub.add_parser(
        "smoke", help="Run a lightweight native Codex + bwrap smoke test."
    )
    add_common_codex(smoke_p)
    smoke_p.add_argument("--output", required=True)
    smoke_p.set_defaults(handler=_cmd_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the selected agent subcommand.

    Args:
        argv: Arguments without the executable name, or None to use sys.argv.

    Returns:
        The selected handler's exit status.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
