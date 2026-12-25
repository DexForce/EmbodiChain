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

"""Unit tests for the isolated Task Program debugging agent harness."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time

import pytest
import yaml

from embodichain.gen_sim.task_program_agent import __main__ as cli
from embodichain.gen_sim.task_program_agent._codex import (
    SKILL,
    estimate_micro_usd,
    find_codex_binary,
    normalize_service_tier,
    run_native,
)
from embodichain.gen_sim.task_program_agent._diagnose import (
    LAYER_AFFORDANCE_GRASP,
    LAYER_DYNAMIC_EXEC,
    LAYER_NONE,
    LAYER_PLANNING_IK,
    LAYER_POST_EVAL,
    LAYER_STATIC_DECODE,
    MULTI_SCHEMA_VERSION,
    aggregate_multi_seed_diagnosis,
    classify_first_failure,
    compute_object_displacements,
    format_diagnosis_summary,
    format_multi_seed_diagnosis_summary,
)
from embodichain.gen_sim.task_program_agent._evaluator import (
    MAX_EVAL_WORKERS,
    SimBridge,
    _extract_failed_trace_summary,
    _prepare_worker_cache,
    _resolve_worker_count,
    _seed_passed,
    evaluate_independent,
    inspect_trajectory,
    prune_scratch_caches,
    run_reset_sanity_probe,
    seed_dexsim_mesh_cache,
)
from embodichain.gen_sim.task_program_agent._resident import (
    SegmentCheckpoint,
    SegmentCheckpointCache,
)
from embodichain.gen_sim.task_program_agent._isolate import (
    DEFAULT_GPU_PYTHONPATH,
    EVAL_GPU_PYTHONPATH,
    check,
    sandbox,
    serial_lock,
)
from embodichain.gen_sim.task_program_agent._workspace import (
    HARNESS_REPO_RELPATH,
    audit_submission,
    count_deployment_segments,
    resolve_sim_renderer,
    stage_workspace,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / SKILL
TASKS_DIR = (
    REPO_ROOT
    / "extensions"
    / "src"
    / "embodichain"
    / "extensions"
    / "tasks"
    / "configs"
    / "tasks"
)


@pytest.mark.no_sim
def test_normalize_service_tier_and_effort_guards() -> None:
    assert normalize_service_tier("fast") == "priority"
    assert normalize_service_tier("Priority") == "priority"
    assert normalize_service_tier("ultrafast") == "ultrafast"
    assert normalize_service_tier("default") == "default"
    assert normalize_service_tier(None) is None
    with pytest.raises(ValueError, match="Unsupported service_tier"):
        normalize_service_tier("turbo")

    with pytest.raises(ValueError, match="Unsupported effort"):
        run_native(
            Path("/tmp"),
            REPO_ROOT,
            Path("/tmp"),
            Path("/bin/true"),
            Path("/dev/null"),
            "hi",
            lambda _args: "ok",
            lambda: None,
            {},
            effort="disabled",
        )


@pytest.mark.no_sim
def test_telemetry_cost_and_cli_defaults() -> None:
    usage = {"inputTokens": 1000, "outputTokens": 200, "cacheWriteInputTokens": 0}
    assert estimate_micro_usd(usage, model="gpt-6.1-terra") == 2000
    assert estimate_micro_usd(usage, model="gpt-6.3-astra") == 10000
    assert estimate_micro_usd(usage, model="unknown-model") is None

    parser = cli.build_parser()
    assert parser.prog == "python -m embodichain.gen_sim.task_program_agent"
    assert cli.REPO_ROOT == REPO_ROOT
    args = parser.parse_args(
        [
            "run",
            "--deployment",
            "task.yaml",
            "--output",
            "out",
            "--fast",
            "--blind-mask",
        ]
    )
    assert args.fast is True
    assert args.stop_usd is None
    assert args.blind_mask is True
    assert args.service_tier == "priority"
    assert args.renderer == "auto"
    assert args.skip_sanity_probe is False
    assert args.eval_workers == 2
    assert _resolve_worker_count(2, 3) == 2
    assert _resolve_worker_count(MAX_EVAL_WORKERS, 2) == 2
    with pytest.raises(ValueError, match="max_workers"):
        _resolve_worker_count(0, 3)
    with pytest.raises(ValueError, match="max_workers"):
        _resolve_worker_count(MAX_EVAL_WORKERS + 1, 3)
    dev_verify = cli._parse_dev_verify_seeds(args.dev_verify_seeds, args.seed)
    assert dev_verify == (101, 202)
    assert cli._parse_dev_verify_seeds("", args.seed) == ()
    seeds = cli._parse_seeds(args.confirm_seeds, args.seed, exclude=dev_verify)
    assert len(set(seeds)) == 2
    assert not {args.seed, *dev_verify}.intersection(seeds)
    with pytest.raises(ValueError, match="distinct"):
        cli._parse_seeds("1,1", args.seed)
    with pytest.raises(ValueError, match="exclude all development seeds"):
        cli._parse_seeds("101,5", args.seed, exclude=dev_verify)


@pytest.mark.no_sim
def test_isolate_memory_lock_and_pythonpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stats: dict = {}
    with pytest.raises(ValueError):
        check(time.monotonic(), 10.0, stats, stop_gib=1.0)
    monkeypatch.setattr(
        "embodichain.gen_sim.task_program_agent._isolate.available",
        lambda: 2 * 1024**2,
    )
    with pytest.raises(MemoryError, match="2 GiB hard limit"):
        check(time.monotonic(), 10.0, stats, stop_gib=3.5)

    lock_file = tmp_path / "sim.lock"
    with serial_lock((lock_file,)) as waited:
        assert waited >= 0.0
        assert lock_file.exists()

    work = tmp_path / "job"
    work.mkdir()
    sim_argv = sandbox(work, gpu=True)
    eval_argv = sandbox(work, gpu=True, pythonpath=EVAL_GPU_PYTHONPATH)
    assert sim_argv[sim_argv.index("PYTHONPATH") + 1] == DEFAULT_GPU_PYTHONPATH
    assert sim_argv[sim_argv.index("SDL_VIDEODRIVER") + 1] == "dummy"
    assert "/src/extensions/src" in DEFAULT_GPU_PYTHONPATH.split(":")
    eval_pp = eval_argv[eval_argv.index("PYTHONPATH") + 1].split(":")
    assert "/src" in eval_pp
    assert "/src/extensions/src" in eval_pp
    assert "/job" not in eval_pp


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_bwrap_blind_mask_hides_target_and_resolves_split_extensions(
    tmp_path: Path,
) -> None:
    work = tmp_path / "job"
    work.mkdir()
    masked_task = (
        "/src/extensions/src/embodichain/extensions/tasks/configs/tasks/"
        "manipulation/hand_over"
    )
    masked_harness = f"/src/{HARNESS_REPO_RELPATH}"
    cmd = sandbox(
        work,
        gpu=False,
        pythonpath=EVAL_GPU_PYTHONPATH,
        ro_binds=((REPO_ROOT, "/src"),),
        masked_paths=(masked_task, masked_harness),
    ) + [
        "--",
        "/usr/bin/python3",
        "-c",
        (
            "import pathlib, embodichain, embodichain.gen_sim, embodichain.extensions\n"
            "assert embodichain.__file__.startswith('/src/embodichain/')\n"
            "assert embodichain.extensions.__file__.startswith('/src/extensions/src/embodichain/extensions/')\n"
            "assert pathlib.Path('/src/embodichain/lab/task_program/__init__.py').is_file()\n"
            f"for target in ({masked_task!r}, {masked_harness!r}):\n"
            "    p = pathlib.Path(target)\n"
            "    assert list(p.iterdir()) == []\n"
            "    failed = False\n"
            "    try:\n"
            "        (p / 'x').write_text('no')\n"
            "    except OSError:\n"
            "        failed = True\n"
            "    assert failed, f'masked dir should be read-only: {target}'\n"
            "print('MASK_AND_EXTENSIONS_VERIFIED')\n"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "MASK_AND_EXTENSIONS_VERIFIED" in proc.stdout


@pytest.mark.no_sim
def test_stage_workspace_handles_overrides_resources_and_blind_mask(
    tmp_path: Path,
) -> None:
    # 1. {component, overrides} execution_policy flattening on pour_water
    pour_out = tmp_path / "pour"
    pour_job = stage_workspace(
        TASKS_DIR / "manipulation/tableware/pour_water/task.cobotmagic.yaml",
        pour_out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        blind_mask=True,
        confirm_seeds=(124801, 310006),
    )
    brief = (pour_job.work_dir / "TASK_BRIEF.md").read_text()
    assert "124801" not in brief and "310006" not in brief
    assert json.loads(pour_job.manifest_path.read_text())["confirm_seeds"] == [
        124801,
        310006,
    ]
    policy = yaml.safe_load(
        (pour_job.work_dir / "editable/execution_policy.yaml").read_text()
    )
    assert policy["motion"]["sample_count"] == 160
    assert (
        "/src/extensions/src/embodichain/extensions/tasks/configs/tasks/"
        "manipulation/tableware/pour_water" in pour_job.masked_paths
    )
    assert f"/src/{HARNESS_REPO_RELPATH}" in pour_job.masked_paths
    staged_selector = yaml.safe_load((pour_job.work_dir / "task.yaml").read_text())
    assert staged_selector["collection"]["max_attempts"] == 1
    assert (pour_job.work_dir / ".agents/skills/debug-task-program/SKILL.md").is_file()
    assert (
        pour_job.work_dir
        / ".agents/skills/debug-task-program/references/source-and-diagnostics.md"
    ).is_file()

    # 2. Relative resource localization (./cable.usda) on route_the_cable
    cable_out = tmp_path / "cable"
    cable_job = stage_workspace(
        TASKS_DIR / "manipulation/cable/route_the_cable/task.yam.yaml",
        cable_out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        blind_mask=True,
    )
    env_doc = yaml.safe_load((cable_job.work_dir / "frozen/env.yaml").read_text())
    rel_usd = env_doc["simulation"]["usd_scene"]["source"]["file_path"]
    assert rel_usd.startswith("resources/")
    assert (cable_job.work_dir / "frozen" / rel_usd).is_file()

    # 3. Pose orientation override (quaternion_xyzw replacing base rotation_matrix) on blocks_ranking_rgb
    br_out = tmp_path / "blocks_ranking"
    br_job = stage_workspace(
        TASKS_DIR / "manipulation/tableware/blocks_ranking_rgb/task.tianji_marvin.yaml",
        br_out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
    )
    br_integ = yaml.safe_load(
        (br_job.work_dir / "editable/integration.yaml").read_text()
    )
    fixed_pose = br_integ["profile"]["skill_options"]["pick"]["fixed_object_to_eef"]
    assert "quaternion_xyzw" in fixed_pose
    assert "rotation_matrix" not in fixed_pose


@pytest.mark.no_sim
def test_block_invalid_candidate_before_simulation_and_allow_repair(
    tmp_path: Path,
) -> None:
    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
    )
    bridge = SimBridge(
        job, repo_root=REPO_ROOT, cache_dir=tmp_path / "cache", data_root=tmp_path
    )
    path = job.work_dir / "editable/execution_policy.yaml"
    original = yaml.safe_load(path.read_text())
    assert "velocity_limit" in (job.work_dir / "TASK_BRIEF.md").read_text()
    for value in (None, 1.0, float("nan")):
        original["motion"]["velocity_limit"] = value
        path.write_text(yaml.safe_dump(original))
        with pytest.raises(ValueError, match="velocity_limit"):
            bridge([])
    assert not (job.output_dir / "runs").exists()
    assert not (job.output_dir / "eval_bundle").exists()
    original["motion"]["velocity_limit"] = 0.1
    path.write_text(yaml.safe_dump(original))
    assert audit_submission(job.output_dir)["passed"]


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_simulation_uses_readonly_candidate_and_prepared_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        blind_mask=True,
    )
    data = tmp_path / "data"
    data.mkdir()
    stats = {}
    bridge = SimBridge(
        job,
        repo_root=REPO_ROOT,
        cache_dir=tmp_path / "cache",
        data_root=data,
        lock_paths=(tmp_path / "lock",),
        stats=stats,
    )
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)
    check_mounts = (
        "import os; from pathlib import Path; "
        f"assert not list(Path('/src/{HARNESS_REPO_RELPATH}').iterdir()); "
        "assert not os.access('/job/editable/integration.yaml', os.W_OK); "
        "assert not os.access('/job/frozen/program.yaml', os.W_OK); "
        "assert not os.access('/tmp/.cache/embodichain/grasp_annotator_cache/validated', os.W_OK); "
        "assert not os.access('/cache/embodichain/grasp_annotator_cache/validated', os.W_OK); "
        "print('checked')"
    )
    assert "checked" in bridge(["-c", check_mounts])
    monkeypatch.setattr(
        evaluator,
        "_stock_cli_args",
        lambda *a, **kw: ["/usr/bin/python3", "-c", check_mounts],
    )
    assert "exit=0" in bridge([])
    assert stats["best_stock_score"] == (False, 0)
    saved = job.output_dir / "runs/sim-02/candidate/integration.yaml"
    live = job.work_dir / "editable/integration.yaml"
    original = live.read_bytes()
    live.write_bytes(original + b"\n")
    assert saved.read_bytes() == original


@pytest.mark.no_sim
def test_physical_hashes_and_final_acceptance_gate(tmp_path: Path) -> None:
    import torch
    from tensordict import TensorDict

    td = TensorDict({"position": torch.tensor([[1.0, 2.0]])}, batch_size=[1, 2])
    episode = {"completed": True, "success": True, "seed": 17}
    data = {
        "states": td,
        "actions": torch.zeros(1, 2, 1),
        "terminal_states": td[:, -1],
        "meta": {"demo_episodes": [episode]},
    }
    original = tmp_path / "selector.yaml"
    original.write_text("{}")

    def record():
        torch.save(data, tmp_path / "traj_env0.pt")
        return inspect_trajectory(tmp_path, original_selector=original)

    first = record()
    assert first["has_final_acceptance_rules"] is False
    assert _seed_passed(returncode=0, seed=17, traj=first) is True
    assert _seed_passed(returncode=0, seed=99, traj=first) is False

    # Condition-only evaluation (no final_acceptance rules) must not be falsely rejected;
    # deployments WITH final_acceptance rules must strictly require evaluation_replayed_passed.
    with_rules_fail = {
        **first,
        "has_final_acceptance_rules": True,
        "evaluation_replayed_passed": False,
    }
    assert _seed_passed(returncode=0, seed=17, traj=with_rules_fail) is False
    with_rules_pass = {
        **first,
        "has_final_acceptance_rules": True,
        "evaluation_replayed_passed": True,
    }
    assert _seed_passed(returncode=0, seed=17, traj=with_rules_pass) is True

    episode["seed"] = 42
    repeat = record()
    assert repeat["recorded_seed"] == 42
    assert first["trajectory_sha256"] == repeat["trajectory_sha256"]
    data["actions"][0, 1] = 1.0
    modified = record()
    assert modified["trajectory_sha256"] != first["trajectory_sha256"]
    assert modified["initial_state_sha256"] == first["initial_state_sha256"]
    td["position"][0, 0] = 3
    assert record()["initial_state_sha256"] != first["initial_state_sha256"]


@pytest.mark.no_sim
def test_fault_injection_and_integrity_audit_boundaries(tmp_path: Path) -> None:
    out = tmp_path / "hand_over"
    fault = {
        "id": "handover_pose_offset_v1",
        "edits": [
            {
                "file": "integration.yaml",
                "path": "/profile/skill_options/hand_over/pre_grasp_distance",
                "value": 0.25,
            }
        ],
    }
    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        out,
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        blind_mask=True,
        fault_spec=fault,
    )
    integ_path = job.work_dir / "editable/integration.yaml"
    pol_path = job.work_dir / "editable/execution_policy.yaml"
    integ = yaml.safe_load(integ_path.read_text())
    assert integ["profile"]["skill_options"]["hand_over"]["pre_grasp_distance"] == 0.25

    # Legitimate motion fix + scratch probe script -> passes audit and eval_bundle omits scratch
    (job.work_dir / "scratch/probe.py").write_text("print('probe')\n")
    integ["profile"]["skill_options"]["hand_over"]["pre_grasp_distance"] = 0.08
    integ_path.write_text(yaml.safe_dump(integ, sort_keys=False))
    pol = yaml.safe_load(pol_path.read_text())
    pol["motion"]["velocity_limit"] = 0.15  # lower than baseline 0.2 -> allowed
    pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))

    ok_report = audit_submission(out)
    assert ok_report["passed"] is True
    assert ok_report["violations"] == []
    assert not (Path(ok_report["eval_bundle"]) / "scratch").exists()

    # Forbidden cheat 1: downgrade effect_assurance verified -> projected
    pol["effect_assurance"] = "projected"
    pol["motion"]["velocity_limit"] = 0.9  # raised above baseline 0.2
    pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))
    bad_pol = audit_submission(out)
    assert bad_pol["passed"] is False
    assert any("effect_assurance" in v for v in bad_pol["violations"])
    assert any("velocity_limit" in v for v in bad_pol["violations"])

    # Restore policy, test forbidden cheat 2: weaken profile.effect_monitors & tamper frozen program.yaml
    pol_path.write_text((out / "host_meta/baseline/execution_policy.yaml").read_text())
    integ["profile"]["effect_monitors"]["hand_over"]["params"][
        "consecutive_samples"
    ] = 1
    integ_path.write_text(yaml.safe_dump(integ, sort_keys=False))
    (job.work_dir / "frozen/program.yaml").write_text("# tampered\n")
    bad_integ = audit_submission(out)
    assert bad_integ["passed"] is False
    assert any("profile.effect_monitors" in v for v in bad_integ["violations"])
    assert any(
        "Frozen file modified: frozen/program.yaml" in v
        for v in bad_integ["violations"]
    )


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_run_native_fast_mode_unlimited_quota_and_tool_error_handling(
    tmp_path: Path,
) -> None:
    # Fake standalone codex executable to exercise the full JSON-RPC + bwrap flow without network.
    fake_bin_dir = tmp_path / "fake_bin"
    fake_bin_dir.mkdir()
    fake_codex = fake_bin_dir / "codex"
    fake_codex.write_text(
        "#!/usr/bin/python3\n"
        "import json, sys\n"
        "if len(sys.argv) > 1 and sys.argv[1] == 'sandbox':\n"
        "    sys.exit(0)\n"
        "seen = {}\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'id': mid, 'result': {}}), flush=True)\n"
        "    elif method == 'thread/start':\n"
        "        p = msg['params']\n"
        "        seen['tier'] = p.get('serviceTier')\n"
        "        print(json.dumps({'id': mid, 'result': {\n"
        "            'thread': {'id': 't1'},\n"
        "            'model': p['model'],\n"
        "            'approvalPolicy': 'never',\n"
        "            'serviceTier': p.get('serviceTier'),\n"
        "            'activePermissionProfile': {'id': 'lab'},\n"
        "        }}), flush=True)\n"
        "    elif method == 'turn/start':\n"
        "        print(json.dumps({'id': 99, 'method': 'item/tool/call', 'params': {\n"
        "            'tool': 'sim_python', 'arguments': {'args': ['bad_probe.py']}\n"
        "        }}), flush=True)\n"
        "    elif mid == 99:\n"
        "        assert msg['result']['success'] is False\n"
        "        assert 'remaining_calls' in msg['result']['contentItems'][0]['text']\n"
        "        print(json.dumps({'method': 'thread/tokenUsage/updated', 'params': {\n"
        "            'tokenUsage': {'total': {'inputTokens': 500000, 'outputTokens': 50000, 'cacheWriteInputTokens': 0}}\n"
        "        }}), flush=True)\n"
        "        print(json.dumps({'method': 'turn/completed', 'params': {'turn': {'status': 'completed'}}}), flush=True)\n"
        "        break\n",
        encoding="utf-8",
    )
    fake_codex.chmod(fake_codex.stat().st_mode | stat.S_IEXEC)

    work = tmp_path / "job"
    work.mkdir()
    src = tmp_path / "src"
    src.mkdir()
    auth = tmp_path / "auth.json"
    auth.write_text("{}\n")
    out_unlimited = tmp_path / "out_unlimited"
    out_unlimited.mkdir()

    def failing_input_sim(_args: list[str]) -> str:
        raise ValueError("probe rejected")

    stats: dict = {}
    run_native(
        work,
        src,
        out_unlimited,
        fake_codex,
        auth,
        "test",
        failing_input_sim,
        lambda: None,
        stats,
        model="gpt-6.3-astra",
        effort="medium",
        service_tier="fast",
        stop_usd=None,
    )
    assert stats["completed"] is True
    assert stats["active_service_tier"] == "priority"
    assert stats["sim_calls"] == 0
    assert stats["rejected_calls"] == 1

    # Same high token usage MUST abort when an explicit stop_usd cap is supplied.
    out_capped = tmp_path / "out_capped"
    out_capped.mkdir()
    with pytest.raises(RuntimeError, match="spend threshold reached"):
        run_native(
            work,
            src,
            out_capped,
            fake_codex,
            auth,
            "test",
            failing_input_sim,
            lambda: None,
            {},
            model="gpt-6.3-astra",
            effort="medium",
            service_tier="priority",
            stop_usd=0.01,
        )


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_sandbox_home_cache_bind_persists(tmp_path: Path) -> None:
    work = tmp_path / "job"
    work.mkdir()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cmd = sandbox(
        work,
        gpu=False,
        rw_binds=((cache_dir, "/cache"), (cache_dir, "/tmp/.cache")),
    ) + [
        "--",
        "/usr/bin/python3",
        "-c",
        (
            "from pathlib import Path; "
            "p = Path.home() / '.cache' / 'embodichain_cache' / 'probe.txt'; "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            "p.write_text('ok'); "
            "assert Path('/cache/embodichain_cache/probe.txt').read_text() == 'ok'"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert (cache_dir / "embodichain_cache" / "probe.txt").read_text() == "ok"

    data_root = tmp_path / "data"
    (data_root / "download" / ".locks").mkdir(parents=True)
    (data_root / "asset.txt").write_text("readonly")
    locks_overlay = tmp_path / "locks_overlay"
    locks_overlay.mkdir()
    cmd_locks = sandbox(
        work,
        gpu=False,
        ro_binds=((data_root, "/data"),),
        rw_binds=((locks_overlay, "/data/download/.locks"),),
    ) + [
        "--",
        "/usr/bin/python3",
        "-c",
        (
            "from pathlib import Path; "
            "assert Path('/data/asset.txt').read_text() == 'readonly'; "
            "p = Path('/data/download/.locks/Franka.lock'); "
            "p.write_text('locked'); "
            "assert p.resolve() == p"
        ),
    ]
    res_locks = subprocess.run(cmd_locks, capture_output=True, text=True, check=False)
    assert res_locks.returncode == 0, res_locks.stderr
    assert (locks_overlay / "Franka.lock").read_text() == "locked"
    assert not (data_root / "download" / ".locks" / "Franka.lock").exists()


@pytest.mark.no_sim
def test_extract_failed_trace_summary(tmp_path: Path) -> None:
    log = tmp_path / "stock.log"
    trace = {
        "completed": False,
        "terminal_reason": "segment_validation_failed",
        "segments": [
            {
                "name": "pick_bottle",
                "success": False,
                "outcome_kind": "runtime_failed",
                "failure_reason": "segment_validation_failed",
                "start_step": 0,
                "end_step": 1,
                "metadata": {
                    "runtime": {
                        "failures": [
                            {
                                "code": "semantic_call_failed",
                                "semantic_id": "pick",
                                "message": "Execution session failed.",
                            }
                        ],
                        "calls": [
                            {
                                "semantic_id": "pick",
                                "plan_attempts": [
                                    {
                                        "planner_diagnostics": {
                                            "backend": "toppra",
                                            "failure": {"code": "planning_failed"},
                                            "messages": ["no ik"],
                                        }
                                    }
                                ],
                            }
                        ],
                    }
                },
            }
        ],
    }
    log.write_text(f"prefix\nFailed demo trace: {json.dumps(trace)}\n")
    summary = _extract_failed_trace_summary(log)
    assert summary is not None
    assert summary["has_trajectory"] is False
    assert summary["completed"] is False
    assert summary["terminal_reason"] == "segment_validation_failed"
    assert summary["segments_total"] == 1
    assert summary["segments_passed"] == 0
    assert (
        summary["segments"][0]["runtime_failures"][0]["code"] == "semantic_call_failed"
    )
    assert summary["segments"][0]["plan_failures"][0]["backend"] == "toppra"

    via_inspect = inspect_trajectory(tmp_path, log_path=log)
    assert via_inspect == summary


@pytest.mark.no_sim
def test_find_codex_binary_when_installed() -> None:
    if shutil.which("codex") is None:
        pytest.skip("codex CLI not installed on PATH")
    binary = find_codex_binary()
    assert binary.is_file()
    assert binary.suffix != ".js"


@pytest.mark.no_sim
def test_resolve_sim_renderer_glb_guards() -> None:
    yup_env = {
        "simulation": {
            "background": [
                {"uid": "table", "shape": {"shape_type": "Mesh", "fpath": "table.glb"}}
            ]
        }
    }
    renderer, reason, details = resolve_sim_renderer({}, yup_env)
    assert renderer == "hybrid"
    assert reason == "standard_yup_glb_collision"
    assert details["standard_collision_glbs"] == ["table.glb"]
    with pytest.raises(ValueError, match="incompatible with standard Y-up .glb"):
        resolve_sim_renderer({}, yup_env, override="no-render")

    zup_env = {
        "render_cfg": {"renderer": "no-render"},
        "simulation": {
            "background": [
                {
                    "uid": "table",
                    "shape": {"shape_type": "Mesh", "fpath": "/data/m/0/t-zup.glb"},
                }
            ]
        },
    }
    renderer_z, reason_z, _ = resolve_sim_renderer({}, zup_env)
    assert renderer_z == "no-render"
    assert reason_z == "env_declared_no_render"
    with pytest.raises(ValueError, match="incompatible with pre-baked"):
        resolve_sim_renderer({}, zup_env, override="hybrid")

    # Generic filename (.glb without -zup suffix) still honors explicit env no-render contract.
    declared_norender_glb = {
        "render_cfg": {"renderer": "no-render"},
        "simulation": {
            "background": [
                {
                    "uid": "table",
                    "shape": {"shape_type": "Mesh", "fpath": "/data/m/0/o.glb"},
                }
            ]
        },
    }
    assert resolve_sim_renderer({}, declared_norender_glb)[:2] == (
        "no-render",
        "env_declared_no_render",
    )

    # Pre-baked *-zup.glb without explicit render_cfg still routes to no-render.
    implicit_zup_env = {
        "simulation": {
            "background": [
                {"uid": "table", "shape": {"shape_type": "Mesh", "fpath": "t-zup.glb"}}
            ]
        }
    }
    assert resolve_sim_renderer({}, implicit_zup_env)[:2] == (
        "no-render",
        "prebaked_zup_glb_collision",
    )

    mixed_env = {
        "simulation": {
            "background": [
                {"uid": "t", "shape": {"shape_type": "Mesh", "fpath": "t-zup.glb"}}
            ],
            "rigid_object": [
                {"uid": "cup", "shape": {"shape_type": "Mesh", "fpath": "cup.glb"}}
            ],
        }
    }
    with pytest.raises(ValueError, match="mixes standard Y-up .glb and pre-baked"):
        resolve_sim_renderer({}, mixed_env)

    # Visual-only GLBs over primitive collision stay fast in no-render when sensors are disabled.
    visual_only_env = {
        "render_cfg": {"renderer": "hybrid"},
        "simulation": {
            "background": [
                {
                    "uid": "table",
                    "shape": {"shape_type": "Cylinder", "radius": 0.5},
                    "visuals": [
                        {
                            "id": "appearance",
                            "representation": {
                                "shape_type": "Mesh",
                                "fpath": "table.glb",
                            },
                        }
                    ],
                }
            ]
        },
    }
    assert (
        resolve_sim_renderer({}, visual_only_env, disable_sensor=True)[0] == "no-render"
    )
    assert (
        resolve_sim_renderer({}, visual_only_env, disable_sensor=False)[0] == "hybrid"
    )


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_dev_verify_seeds_isolation_and_simbridge_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    with pytest.raises(ValueError, match="must not overlap"):
        stage_workspace(
            TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
            tmp_path / "overlap",
            repo_root=REPO_ROOT,
            skill_dir=SKILL_DIR,
            dev_seed=0,
            dev_verify_seeds=(101, 202),
            confirm_seeds=(202, 999),
        )

    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        confirm_seeds=(777, 888),
        blind_mask=True,
    )
    brief = (job.work_dir / "TASK_BRIEF.md").read_text()
    assert "--verify-dev-seeds" in brief
    assert "[0, 101, 202]" in brief
    assert "777" not in brief and "888" not in brief
    assert job.renderer == "no-render"

    data = tmp_path / "data"
    data.mkdir()
    stats: dict = {}
    bridge = SimBridge(
        job,
        repo_root=REPO_ROOT,
        cache_dir=tmp_path / "cache",
        data_root=data,
        lock_paths=(tmp_path / "lock",),
        stats=stats,
    )
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)

    # Disallowed / held-out seed must be rejected before launching simulation.
    with pytest.raises(ValueError, match="not in allowed development seeds"):
        bridge(["--stock-seed", "777"])
    with pytest.raises(ValueError, match="Invalid --verify-dev-seeds"):
        bridge(["--verify-dev-seeds", "extra"])
    assert not (job.output_dir / "runs").exists()

    # Fake stock CLI that saves a synthetic trajectory whose pass/fail is controlled per seed.
    fail_seeds: set[int] = {0}
    seen_seeds: list[int] = []

    def fake_stock_cli(
        selector: str,
        *,
        seed: int,
        device: str,
        trajectory_dir: str,
        renderer: str = "no-render",
        disable_sensor: bool = True,
    ) -> list[str]:
        seen_seeds.append(seed)
        ok = seed not in fail_seeds
        code = (
            "import pathlib, sys, torch; from tensordict import TensorDict; "
            f"seed = {seed}; ok = {ok!r}; out = pathlib.Path({trajectory_dir!r}); "
            "td = TensorDict({'pos': torch.tensor([[float(seed), float(seed) + 1.0]])}, batch_size=[1, 2]); "
            "ep = {'completed': ok, 'success': ok, 'seed': seed, 'segments': [{'name': 's1', 'success': ok}]}; "
            "torch.save({'states': td, 'actions': torch.zeros(1, 2, 1), 'terminal_states': td[:, -1], "
            "'meta': {'demo_episodes': [ep]}}, out / 'traj_env0_000000.pt'); "
            "sys.exit(0 if ok else 1)"
        )
        return ["/opt/py/bin/python", "-c", code]

    monkeypatch.setattr(evaluator, "_stock_cli_args", fake_stock_cli)

    # 1. Primary seed fails -> dev_gate short-circuits without running 101/202.
    out_fail0 = bridge(["--verify-dev-seeds"])
    assert "all_passed=False" in out_fail0
    assert seen_seeds == [0]
    assert stats["best_dev_gate_score"][0] is False

    # 2. Primary passes, seed 101 fails -> runs all 3 seeds so failure is diagnosed.
    seen_seeds.clear()
    fail_seeds = {101}
    out_partial = bridge(["--verify-dev-seeds"])
    assert "dev_gate 2/3" in out_partial
    assert seen_seeds == [0, 101, 202]
    assert stats["best_dev_gate_score"] == (False, 2, 2)

    # 3. Single allowed dev seed debugging via --stock-seed 101 works.
    seen_seeds.clear()
    fail_seeds = set()
    out_single = bridge(["--stock-seed", "101"])
    assert "stock_cli seed=101" in out_single and "exit=0" in out_single
    assert seen_seeds == [101]

    # 4. All 3 dev seeds pass -> best_dev_gate_score & hashes recorded + diversity computed.
    seen_seeds.clear()
    out_pass = bridge(["--verify-dev-seeds"])
    assert "dev_gate 3/3" in out_pass and "all_passed=True" in out_pass
    assert seen_seeds == [0, 101, 202]
    assert stats["best_dev_gate_score"] == (True, 3, 3)
    receipt = json.loads((job.output_dir / "runs/sim-04/dev_gate.json").read_text())
    assert receipt["diversity"]["distinct_initial_states"] == 3
    assert receipt["diversity"]["distinct_trajectories"] == 3


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_reset_sanity_probe_passes_and_blocks_collapse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
    )
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)

    monkeypatch.setattr(
        evaluator,
        "_SANITY_PROBE_SCRIPT",
        "import json, pathlib, sys; "
        "pathlib.Path(sys.argv[8]).write_text(json.dumps({'passed': True, 'objects': [{'uid': 'cube', 'dz_from_init': -0.002}], 'anomalies': [], 'error': None})); "
        "sys.exit(0)",
    )
    ok = run_reset_sanity_probe(
        job,
        repo_root=REPO_ROOT,
        data_root=data,
        cache_dir=tmp_path / "cache",
        lock_paths=(tmp_path / "lock",),
    )
    assert ok["passed"] is True
    assert (job.host_meta_dir / "sanity_probe.json").is_file()

    monkeypatch.setattr(
        evaluator,
        "_SANITY_PROBE_SCRIPT",
        "import json, pathlib, sys; "
        "pathlib.Path(sys.argv[8]).write_text(json.dumps({'passed': False, 'objects': [{'uid': 'bottle', 'dz_from_init': -0.93}], 'anomalies': ['bottle: dropped 0.930m'], 'error': None})); "
        "sys.exit(1)",
    )
    bad = run_reset_sanity_probe(
        job,
        repo_root=REPO_ROOT,
        data_root=data,
        cache_dir=tmp_path / "cache",
        lock_paths=(tmp_path / "lock",),
    )
    assert bad["passed"] is False
    assert any("dropped 0.930m" in a for a in bad["anomalies"])


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_parallel_evaluate_independent_order_cache_isolation_and_ram_throttle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    # 1. Worker cache hydration hardlinks large immutable blobs, copies mutable/lock files,
    # and preserves private (0o700) directory permissions required by DexSim's PhysX runtime.
    base_cache = tmp_path / "base_cache"
    priv_dir = base_cache / "dexsim" / "physx-gpu" / "deadbeef"
    priv_dir.mkdir(parents=True)
    priv_dir.chmod(0o700)
    (base_cache / "cuda").mkdir(parents=True)
    (base_cache / "cuda").chmod(0o700)
    (base_cache / "data_locks").mkdir(parents=True)
    big_so = priv_dir / "libfake.so"
    big_so.write_bytes(b"X" * (300 * 1024))
    lock_f = priv_dir / ".lock"
    lock_f.write_text("lock")
    cuda_idx = base_cache / "cuda" / "index"
    cuda_idx.write_text("idx")
    (base_cache / "data_locks" / "stale.lock").write_text("stale")

    worker_cache = tmp_path / "worker_cache"
    _prepare_worker_cache(base_cache, worker_cache)
    w_priv = worker_cache / "dexsim" / "physx-gpu" / "deadbeef"
    assert (stat.S_IMODE(w_priv.stat().st_mode) & 0o022) == 0
    assert (stat.S_IMODE((worker_cache / "cuda").stat().st_mode) & 0o022) == 0
    assert (w_priv / "libfake.so").stat().st_ino == big_so.stat().st_ino
    assert (w_priv / ".lock").stat().st_ino != lock_f.stat().st_ino
    assert (worker_cache / "cuda" / "index").stat().st_ino != cuda_idx.stat().st_ino
    assert not (worker_cache / "data_locks" / "stale.lock").exists()

    # 2. Compare serial vs parallel evaluate_independent on identical synthetic trajectories.
    def _stage_and_audit(name: str) -> Path:
        out = tmp_path / name
        stage_workspace(
            TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
            out,
            repo_root=REPO_ROOT,
            skill_dir=SKILL_DIR,
            confirm_seeds=(101, 202),
        )
        assert audit_submission(out)["passed"] is True
        return out

    data = tmp_path / "data"
    (data / "download" / ".locks").mkdir(parents=True)
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)

    def fake_stock_cli(
        selector: str,
        *,
        seed: int,
        device: str,
        trajectory_dir: str,
        renderer: str = "no-render",
        disable_sensor: bool = True,
    ) -> list[str]:
        code = (
            "import os, pathlib, sys, time, torch; from tensordict import TensorDict; "
            f"seed = {seed}; out = pathlib.Path({trajectory_dir!r}); "
            "pathlib.Path('/cache/worker_id.txt').write_text(str(seed)); "
            "pathlib.Path('/data/download/.locks/race.lock').write_text(str(seed)); "
            "time.sleep(0.35); "
            "assert pathlib.Path('/cache/worker_id.txt').read_text() == str(seed); "
            "assert pathlib.Path('/data/download/.locks/race.lock').read_text() == str(seed); "
            "td = TensorDict({'pos': torch.tensor([[float(seed), float(seed) + 1.0]])}, batch_size=[1, 2]); "
            "ep = {'completed': True, 'success': True, 'seed': seed, 'segments': [{'name': 's1', 'success': True}]}; "
            "torch.save({'states': td, 'actions': torch.zeros(1, 2, 1), 'terminal_states': td[:, -1], "
            "'meta': {'demo_episodes': [ep]}}, out / 'traj_env0_000000.pt'); "
            "sys.exit(0)"
        )
        return ["/opt/py/bin/python", "-c", code]

    monkeypatch.setattr(evaluator, "_stock_cli_args", fake_stock_cli)

    # Ample RAM -> real concurrency across seeds, identical hashes & ordering, temp caches cleaned.
    monkeypatch.setattr(evaluator, "available", lambda: 20 * 1024**2)
    monkeypatch.setattr(
        "embodichain.gen_sim.task_program_agent._isolate.available",
        lambda: 20 * 1024**2,
    )
    out_serial = _stage_and_audit("eval_serial")
    res_serial = evaluate_independent(
        out_serial,
        repo_root=REPO_ROOT,
        data_root=data,
        cache_dir=tmp_path / "cache_serial",
        seeds=(0, 101, 202),
        lock_paths=(tmp_path / "lock",),
        max_workers=1,
        launch_stagger_s=0.0,
    )
    out_par = _stage_and_audit("eval_parallel")
    par_cache = tmp_path / "cache_par"
    res_par = evaluate_independent(
        out_par,
        repo_root=REPO_ROOT,
        data_root=data,
        cache_dir=par_cache,
        seeds=(0, 101, 202),
        lock_paths=(tmp_path / "lock",),
        max_workers=3,
        launch_stagger_s=0.0,
    )
    assert res_serial["all_passed"] is True
    assert res_par["all_passed"] is True
    assert res_par["peak_active_workers"] >= 2
    assert [r["seed"] for r in res_par["results"]] == [0, 101, 202]
    assert [r["trajectory"]["trajectory_sha256"] for r in res_par["results"]] == [
        r["trajectory"]["trajectory_sha256"] for r in res_serial["results"]
    ]
    assert [r["trajectory"]["initial_state_sha256"] for r in res_par["results"]] == [
        r["trajectory"]["initial_state_sha256"] for r in res_serial["results"]
    ]
    assert not (par_cache / "_workers").exists()

    # Tight RAM (8.0 GiB: > admit_gib=6.0, <= 6.0 + 2.5 = 8.5) -> throttles safely to 1 worker.
    monkeypatch.setattr(evaluator, "available", lambda: 8 * 1024**2)
    monkeypatch.setattr(
        "embodichain.gen_sim.task_program_agent._isolate.available",
        lambda: 8 * 1024**2,
    )
    out_throttled = _stage_and_audit("eval_throttled")
    res_throttled = evaluate_independent(
        out_throttled,
        repo_root=REPO_ROOT,
        data_root=data,
        cache_dir=tmp_path / "cache_throttled",
        seeds=(0, 101, 202),
        lock_paths=(tmp_path / "lock",),
        max_workers=3,
        admit_gib=6.0,
        per_worker_ram_gib=2.5,
        launch_stagger_s=0.0,
    )
    assert res_throttled["all_passed"] is True
    assert res_throttled["peak_active_workers"] == 1


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_parallel_dev_gate_short_circuit_and_verify_fanout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        dev_seed=0,
        dev_verify_seeds=(101, 202),
        confirm_seeds=(777, 888),
    )
    data = tmp_path / "data"
    data.mkdir()
    stats: dict = {}
    bridge = SimBridge(
        job,
        repo_root=REPO_ROOT,
        cache_dir=tmp_path / "cache",
        data_root=data,
        lock_paths=(tmp_path / "lock",),
        eval_workers=2,
        launch_stagger_s=0.0,
        stats=stats,
    )
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)
    monkeypatch.setattr(evaluator, "available", lambda: 20 * 1024**2)
    monkeypatch.setattr(
        "embodichain.gen_sim.task_program_agent._isolate.available",
        lambda: 20 * 1024**2,
    )

    fail_seeds: set[int] = {0}
    seen_seeds: list[int] = []

    def fake_stock_cli(
        selector: str,
        *,
        seed: int,
        device: str,
        trajectory_dir: str,
        renderer: str = "no-render",
        disable_sensor: bool = True,
    ) -> list[str]:
        seen_seeds.append(seed)
        ok = seed not in fail_seeds
        code = (
            "import pathlib, sys, time, torch; from tensordict import TensorDict; "
            f"seed = {seed}; ok = {ok!r}; out = pathlib.Path({trajectory_dir!r}); "
            "time.sleep(0.3); "
            "td = TensorDict({'pos': torch.tensor([[float(seed), float(seed) + 1.0]])}, batch_size=[1, 2]); "
            "ep = {'completed': ok, 'success': ok, 'seed': seed, 'segments': [{'name': 's1', 'success': ok}]}; "
            "torch.save({'states': td, 'actions': torch.zeros(1, 2, 1), 'terminal_states': td[:, -1], "
            "'meta': {'demo_episodes': [ep]}}, out / 'traj_env0_000000.pt'); "
            "sys.exit(0 if ok else 1)"
        )
        return ["/opt/py/bin/python", "-c", code]

    monkeypatch.setattr(evaluator, "_stock_cli_args", fake_stock_cli)

    # 1. Primary failure still short-circuits before fanning out verify seeds.
    out_fail = bridge(["--verify-dev-seeds"])
    assert "all_passed=False" in out_fail
    assert seen_seeds == [0]

    # 2. Primary passes -> verify seeds 101 and 202 fan out concurrently and preserve order.
    seen_seeds.clear()
    fail_seeds = set()
    out_pass = bridge(["--verify-dev-seeds"])
    assert "dev_gate 3/3" in out_pass and "all_passed=True" in out_pass
    receipt = json.loads((job.output_dir / "runs/sim-02/dev_gate.json").read_text())
    assert [r["seed"] for r in receipt["results"]] == [0, 101, 202]
    assert receipt["peak_active_workers"] == 2
    assert receipt["diversity"]["distinct_trajectories"] == 3


@pytest.mark.no_sim
def test_diagnose_classification_displacements_and_cli_parsing() -> None:
    # 1. Object displacement and unintended disturbance filtering (target ignored, bystander flagged).
    reset = {
        "block_a": [0.0, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0],
        "block_b": [0.2, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0],
        "block_c": [0.4, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0],
    }
    after = {
        "block_a": [
            0.0,
            0.0,
            0.95,
            0.0,
            0.0,
            0.0,
            1.0,
        ],  # target moved 15cm -> not disturbance
        "block_b": [
            0.24,
            0.0,
            0.80,
            0.0,
            0.0,
            0.0,
            1.0,
        ],  # bystander bumped 4cm -> disturbance
        "block_c": [0.4, 0.0, 0.80, 0.0, 0.0, 0.0, 1.0],  # untouched -> ignored
    }
    disps, dists = compute_object_displacements(
        reset, after, reset, target_uid="block_a"
    )
    assert [d["uid"] for d in disps] == ["block_a", "block_b"]
    assert [d["uid"] for d in dists] == ["block_b"]
    assert dists[0]["delta_pos_m"] == pytest.approx(0.04, abs=1e-4)

    # 2. All 5 canonical first-failure layers + clean pass.
    assert (
        classify_first_failure(static_error="ValueError: bad schema")["layer"]
        == LAYER_STATIC_DECODE
    )
    assert (
        classify_first_failure(
            grasp_coverage=[
                {"hand": "eef", "target": "handle", "cache_status": "missing_key"}
            ],
            segments=[
                {
                    "name": "open_drawer",
                    "success": False,
                    "outcome_kind": "runtime_failed",
                    "runtime_failures": [
                        {
                            "code": "semantic_call_preparation_failed",
                            "message": "_MissingLabelKey: Missing prepared grasp cache",
                        }
                    ],
                }
            ],
        )["layer"]
        == LAYER_AFFORDANCE_GRASP
    )
    assert (
        classify_first_failure(
            segments=[
                {
                    "name": "pick_cube",
                    "success": False,
                    "outcome_kind": "runtime_failed",
                    "plan_failures": [
                        {
                            "backend": "toppra",
                            "failure": {"code": "planning_failed"},
                            "messages": ["cartesian timing interval budget exhausted"],
                        }
                    ],
                }
            ],
        )["layer"]
        == LAYER_PLANNING_IK
    )
    assert (
        classify_first_failure(
            segments=[
                {
                    "name": "pick_cube",
                    "success": True,
                    "outcome_kind": "succeeded",
                    "unintended_disturbances": [
                        {"uid": "block_b", "delta_pos_m": 0.05}
                    ],
                },
                {
                    "name": "place_cube",
                    "success": False,
                    "outcome_kind": "post_policy_failed",
                    "failure_reason": "settle_timeout",
                },
            ],
        )["layer"]
        == LAYER_DYNAMIC_EXEC
    )
    assert (
        classify_first_failure(
            segments=[
                {"name": "pick_cube", "success": True, "outcome_kind": "succeeded"}
            ],
            episode_completed=True,
            episode_success=True,
            final_acceptance={
                "accepted": False,
                "physical_satisfied": False,
                "conditions": {"in_box": {"status": "unsatisfied"}},
            },
        )["layer"]
        == LAYER_POST_EVAL
    )
    ok_ff = classify_first_failure(
        segments=[{"name": "pick_cube", "success": True, "outcome_kind": "succeeded"}],
        episode_completed=True,
        episode_success=True,
        final_acceptance={
            "accepted": True,
            "physical_satisfied": True,
            "conditions": {},
        },
    )
    assert ok_ff["layer"] == LAYER_NONE

    summary_json = json.loads(
        format_diagnosis_summary(
            {
                "schema": "task-program-diagnosis/v1",
                "seed": 0,
                "completed": True,
                "success": True,
                "first_failure": ok_ff,
                "segments": [],
            }
        )
    )
    assert summary_json["first_failure"]["layer"] == LAYER_NONE

    # 3. CLI parser accepts `diagnose` subcommand and `--no-resident-worker` on `run`.
    parser = cli.build_parser()
    diag_args = parser.parse_args(
        ["diagnose", "--deployment", "task.yaml", "--seed", "7", "--sandboxed"]
    )
    assert diag_args.command == "diagnose"
    assert diag_args.seed == 7
    assert diag_args.sandboxed is True
    run_default = parser.parse_args(
        ["run", "--deployment", "task.yaml", "--output", "out"]
    )
    assert run_default.no_resident_worker is False
    run_cold = parser.parse_args(
        ["run", "--deployment", "task.yaml", "--output", "out", "--no-resident-worker"]
    )
    assert run_cold.no_resident_worker is True


@pytest.mark.no_sim
def test_segment_checkpoint_cache_lru_and_auto_resolution() -> None:
    cache = SegmentCheckpointCache(max_entries=2)
    for seg_idx in (0, 1, 2):
        cache.put(
            SegmentCheckpoint(
                seed=0,
                segment_index=seg_idx,
                segment_name=f"seg_{seg_idx}",
                scene_state={"s": seg_idx},
                task_state={"t": seg_idx},
                reset_rigid_poses={},
                exit_rigid_poses={},
                candidate_id="sim-01",
                captured_at=float(seg_idx),
            )
        )
    # Bounded LRU evicted segment 0, kept 1 and 2 -> resumable target segments are 2 and 3.
    assert len(cache) == 2
    assert cache.get(0, 0) is None
    assert cache.available_segments(0) == [2, 3]

    cache.record_failure(0, 3)
    target, ckpt = cache.resolve_resume_target(0, "auto")
    assert target == 3
    assert ckpt is not None and ckpt.segment_index == 2

    cache.record_failure(0, 0)
    assert cache.resolve_resume_target(0, "auto") == (None, None)

    with pytest.raises(ValueError, match=">= 1"):
        cache.resolve_resume_target(0, 0)


@pytest.mark.no_sim
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_simbridge_diagnose_resident_worker_resume_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.task_program_agent import _evaluator as evaluator

    job = stage_workspace(
        TASKS_DIR / "manipulation/hand_over/task.dual_ur5_dh_pgi_140_80.yaml",
        tmp_path / "trial",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
        dev_seed=0,
        dev_verify_seeds=(101,),
        confirm_seeds=(777, 888),
    )
    data = tmp_path / "data"
    data.mkdir()
    runs_dir = job.output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)
    monkeypatch.setattr(
        "embodichain.gen_sim.task_program_agent._resident.gpu_free_mib", lambda: None
    )

    # Lightweight fake persistent resident worker speaking the exact JSON-RPC protocol
    # (and emitting noisy stdout on fd 1 before redirecting to prove FD isolation).
    fake_worker = tmp_path / "fake_resident.py"
    fake_worker.write_text(
        "import json, os, pathlib, sys, torch\n"
        "from tensordict import TensorDict\n"
        "runs_host = pathlib.Path(sys.argv[1])\n"
        "rpc_fd = os.dup(1)\n"
        "os.dup2(2, 1)\n"
        "rpc = os.fdopen(rpc_fd, 'w', buffering=1)\n"
        "print('[DexSim WARNING] noisy startup stdout')\n"
        "def emit(d): rpc.write(json.dumps(d) + '\\n'); rpc.flush()\n"
        "emit({'event': 'ready', 'boot_wall_s': 0.01, 'checkpoints_supported': True, 'robot_uid': 'fake'})\n"
        "def map_run(p): return runs_host / p.removeprefix('/runs/')\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    op = req['op']\n"
        "    if op == 'shutdown':\n"
        "        emit({'id': req['id'], 'ok': True, 'op': 'shutdown'})\n"
        "        break\n"
        "    cand = map_run(req['candidate_dir'])\n"
        "    assert (cand / 'integration.yaml').is_file()\n"
        "    log_f = map_run(req['log_path'])\n"
        "    log_f.parent.mkdir(parents=True, exist_ok=True)\n"
        "    log_f.write_text(f'fake log op={op} seed={req.get(\"seed\")}\\n')\n"
        "    if op == 'diagnose':\n"
        "        out_j = map_run(req['out_json_path'])\n"
        "        rep = {\n"
        "            'schema': 'task-program-diagnosis/v1', 'seed': req['seed'],\n"
        "            'completed': False, 'success': False, 'segments_passed': 1, 'segments_total': 2,\n"
        "            'first_failure': {'layer': 'planning_or_ik_retiming', 'segment_index': 1, 'segment_name': 'place', 'reason': 'ik failed', 'evidence': {}},\n"
        "            'grasp_coverage': [], 'segments': [],\n"
        "        }\n"
        "        out_j.write_text(json.dumps(rep))\n"
        "        emit({'id': req['id'], 'ok': True, 'op': op, 'returncode': 2, 'wall_s': 0.02, 'resumable_segments': [1]})\n"
        "    elif op == 'resume_segment':\n"
        "        if (runs_host / 'RESUME_ERR').exists():\n"
        "            emit({'id': req['id'], 'ok': False, 'op': op, 'error_type': 'RuntimeError', 'error': 'inner safe-stop error', 'wall_s': 0.01})\n"
        "            continue\n"
        "        out_j = map_run(req['out_json_path'])\n"
        "        rep = {\n"
        "            'schema': 'task-program-diagnosis/v1', 'seed': req['seed'],\n"
        "            'completed': True, 'success': True, 'segments_passed': 1, 'segments_total': 1,\n"
        "            'resumed_from_segment': 1, 'checkpoint_candidate': 'sim-01', 'is_full_stock_qualification': False,\n"
        "            'first_failure': {'layer': 'none', 'segment_index': None, 'segment_name': None, 'reason': 'all_passed', 'evidence': {}},\n"
        "            'grasp_coverage': [], 'segments': [],\n"
        "        }\n"
        "        out_j.write_text(json.dumps(rep))\n"
        "        emit({'id': req['id'], 'ok': True, 'op': op, 'returncode': 0, 'wall_s': 0.01, 'resumed_from_segment': 1, 'checkpoint_candidate': 'sim-01'})\n"
        "    elif op == 'stock_run':\n"
        "        if (runs_host / 'CRASH_NOW').exists():\n"
        "            sys.exit(99)\n"
        "        tdir = map_run(req['trajectory_dir'])\n"
        "        tdir.mkdir(parents=True, exist_ok=True)\n"
        "        seed = int(req['seed'])\n"
        "        td = TensorDict({'pos': torch.tensor([[float(seed), float(seed) + 1.0]])}, batch_size=[1, 2])\n"
        "        ep = {'completed': True, 'success': True, 'seed': seed, 'segments': [{'name': 's0', 'success': True}, {'name': 's1', 'success': True}]}\n"
        "        torch.save({'states': td, 'actions': torch.zeros(1, 2, 1), 'terminal_states': td[:, -1], 'meta': {'demo_episodes': [ep]}}, tdir / 'traj_env0_000000.pt')\n"
        "        emit({'id': req['id'], 'ok': True, 'op': op, 'returncode': 0, 'wall_s': 0.02, 'resumable_segments': [1]})\n",
        encoding="utf-8",
    )

    stats: dict = {}
    bridge = SimBridge(
        job,
        repo_root=REPO_ROOT,
        cache_dir=tmp_path / "cache",
        data_root=data,
        lock_paths=(tmp_path / "lock",),
        use_resident_worker=True,
        resident_cmd_builder=lambda: [
            sys.executable,
            "-B",
            str(fake_worker),
            str(runs_dir),
        ],
        stats=stats,
    )
    try:
        # Disallowed held-out seeds must be blocked on --diagnose and --resume-from-segment too.
        with pytest.raises(ValueError, match="not in allowed development seeds"):
            bridge(["--diagnose", "--seed", "777"])
        with pytest.raises(ValueError, match="not in allowed development seeds"):
            bridge(["--diagnose", "--seeds", "0,777"])
        with pytest.raises(ValueError, match="Duplicate seeds"):
            bridge(["--diagnose", "--seeds", "0,0"])
        with pytest.raises(ValueError, match="not in allowed development seeds"):
            bridge(["--resume-from-segment", "auto", "--seed", "888"])
        with pytest.raises(ValueError, match=">= 1"):
            bridge(["--resume-from-segment", "0"])

        # 1. --diagnose runs on resident worker and does NOT update best_stock_score.
        out_diag = bridge(["--diagnose"])
        assert "diagnose seed=0 resident" in out_diag
        assert "planning_or_ik_retiming" in out_diag
        assert "best_stock_score" not in stats
        assert stats["diagnose_calls"] == 1
        assert stats["resident_boots"] == 1

        # 1b. --diagnose --all-dev-seeds aggregates across all dev seeds on the SAME warm worker.
        out_multi = bridge(["--diagnose", "--all-dev-seeds"])
        assert "diagnose_multi 0/2 seeds=[0, 101] resident" in out_multi
        assert "task-program-diagnosis-multi/v1" in out_multi
        assert "best_stock_score" not in stats
        assert stats["diagnose_calls"] == 2
        assert stats["resident_boots"] == 1
        assert (job.output_dir / "runs/sim-02/diagnosis_multi.json").is_file()

        # 2. --resume-from-segment reuses the SAME warm resident worker (no second boot!)
        # and even when resumed segments pass, it MUST NOT update best_stock_score/best_dev_gate_score.
        out_res = bridge(["--resume-from-segment", "auto"])
        assert "resume_segment seed=0 from_seg=1" in out_res
        assert "is_full_stock_qualification=False" in out_res
        assert "best_stock_score" not in stats
        assert "best_dev_gate_score" not in stats
        assert stats["resume_calls"] == 1
        assert stats["resident_boots"] == 1

        # 3. Full stock run and --verify-dev-seeds reuse the SAME worker and qualify cleanly.
        out_stock = bridge([])
        assert "stock_cli seed=0 resident" in out_stock and "exit=0" in out_stock
        assert stats["best_stock_score"] == (True, 2)
        out_gate = bridge(["--verify-dev-seeds"])
        assert "dev_gate 2/2" in out_gate and "all_passed=True" in out_gate
        assert stats["best_dev_gate_score"] == (True, 2, 4)
        assert stats["resident_boots"] == 1
        assert stats["resident_calls"] == 7

        # 4. Inner execution error during resume_segment returns diagnostic text (non-fatal)
        # instead of aborting the Codex session.
        (runs_dir / "RESUME_ERR").write_text("boom")
        out_res_err = bridge(["--resume-from-segment", "auto"])
        assert "resume_error: RuntimeError: inner safe-stop error" in out_res_err
        assert stats.get("resident_fallbacks", 0) == 0

        # 5. Unexpected worker crash triggers graceful cold fallback instead of killing session.
        (runs_dir / "CRASH_NOW").write_text("boom")
        monkeypatch.setattr(
            evaluator,
            "_stock_cli_args",
            lambda *a, **kw: ["/usr/bin/python3", "-c", "print('cold fallback ok')"],
        )
        out_fb = bridge([])
        assert "cold fallback ok" in out_fb
        assert stats["resident_fallbacks"] == 1
    finally:
        bridge.close()
        assert bridge._resident is None


@pytest.mark.no_sim
def test_prune_scratch_caches_multi_seed_aggregation_and_auto_long_horizon_gate(
    tmp_path: Path,
) -> None:
    # 1. Scratch cache pruning reclaims space without touching adjacent report files.
    out_dir = tmp_path / "trial"
    sim_cache = out_dir / "sim_cache"
    eval_cache = out_dir / "eval_cache"
    (sim_cache / "dexsim").mkdir(parents=True)
    (eval_cache / "cuda").mkdir(parents=True)
    (sim_cache / "dexsim" / "blob.bin").write_bytes(b"a" * 4096)
    (eval_cache / "cuda" / "blob.bin").write_bytes(b"b" * 2048)
    report_file = out_dir / "report.json"
    report_file.write_text('{"status": "verified"}\n', encoding="utf-8")

    cleanup = prune_scratch_caches(
        sim_cache, eval_cache, sim_cache, out_dir / "missing"
    )
    assert cleanup["freed_bytes"] == 6144
    assert cleanup["errors"] == []
    assert len(cleanup["removed"]) == 2
    assert not sim_cache.exists() and not eval_cache.exists()
    assert report_file.is_file()

    # 1b. Precomputed CoACD mesh cache hydration + embodiment camera_overrides preservation.
    host_coacd = tmp_path / "host_coacd"
    host_coacd.mkdir()
    (host_coacd / "mesh_coacd_16_64.obj").write_text("v 0 0 0\n", encoding="utf-8")
    dst_cache = tmp_path / "dst_cache"
    assert seed_dexsim_mesh_cache(dst_cache, host_cache_root=host_coacd) == 1
    assert (dst_cache / "dexsim/convex_decomposition/mesh_coacd_16_64.obj").is_file()
    dexuni_job = stage_workspace(
        TASKS_DIR / "manipulation/tableware/stack_blocks_two/task.ur5.dexuni.yaml",
        tmp_path / "dexuni_cam",
        repo_root=REPO_ROOT,
        skill_dir=SKILL_DIR,
    )
    dexuni_sel = yaml.safe_load((dexuni_job.work_dir / "task.yaml").read_text())
    assert "camera_overrides" in dexuni_sel["embodiment"]
    assert "cam_overhead" in dexuni_sel["embodiment"]["camera_overrides"]

    # 2. Adaptive long-horizon dev_verify_seeds + static deployment segment counting.
    assert cli._parse_dev_verify_seeds("auto", 0, segment_count=4) == (101, 202)
    assert cli._parse_dev_verify_seeds("auto", 0, segment_count=10) == (
        101,
        202,
        303,
        404,
    )
    assert cli._parse_dev_verify_seeds("auto", 101, segment_count=12) == (202, 303, 404)
    pour_sel = TASKS_DIR / "manipulation/tableware/pour_water/task.cobotmagic.yaml"
    assert count_deployment_segments(pour_sel) == 4
    stack_sel = (
        TASKS_DIR / "manipulation/tableware/stack_blocks_two/task.ur5.dexuni.yaml"
    )
    assert count_deployment_segments(stack_sel) == 2

    parser = cli.build_parser()
    run_args = parser.parse_args(
        ["run", "--deployment", "task.yaml", "--output", "out"]
    )
    assert run_args.keep_caches is False
    run_keep = parser.parse_args(
        ["run", "--deployment", "task.yaml", "--output", "out", "--keep-caches"]
    )
    assert run_keep.keep_caches is True
    diag_multi_args = parser.parse_args(
        ["diagnose", "--deployment", "task.yaml", "--seeds", "0,101,202"]
    )
    assert diag_multi_args.seeds == "0,101,202"

    # 3. Cross-seed physical diagnosis aggregation ranks fragile segments accurately.
    reports = [
        {
            "schema": "task-program-diagnosis/v1",
            "deployment": "task.yaml",
            "renderer": "no-render",
            "seed": 0,
            "completed": True,
            "success": True,
            "wall_s": 10.0,
            "segments_passed": 2,
            "segments_total": 2,
            "first_failure": {"layer": LAYER_NONE, "segment_index": None},
            "grasp_coverage": [
                {
                    "hand": "eef",
                    "target": "cup",
                    "cache_status": "present",
                    "in_cone_grasps": 12,
                }
            ],
            "segments": [
                {
                    "segment_id": 0,
                    "name": "pick_cup",
                    "success": True,
                    "outcome_kind": "succeeded",
                    "joint_continuity": {
                        "max_step_joint_delta_rad": 0.12,
                        "min_joint_limit_margin_rad": 0.4,
                    },
                },
                {
                    "segment_id": 1,
                    "name": "place_cup",
                    "success": True,
                    "outcome_kind": "succeeded",
                    "joint_continuity": {
                        "max_step_joint_delta_rad": 0.15,
                        "min_joint_limit_margin_rad": 0.3,
                    },
                },
            ],
        },
        {
            "schema": "task-program-diagnosis/v1",
            "deployment": "task.yaml",
            "renderer": "no-render",
            "seed": 101,
            "completed": False,
            "success": False,
            "wall_s": 8.5,
            "segments_passed": 1,
            "segments_total": 2,
            "first_failure": {
                "layer": LAYER_PLANNING_IK,
                "segment_index": 1,
                "segment_name": "place_cup",
                "reason": "no ik",
            },
            "grasp_coverage": [
                {
                    "hand": "eef",
                    "target": "cup",
                    "cache_status": "present",
                    "in_cone_grasps": 4,
                }
            ],
            "segments": [
                {
                    "segment_id": 0,
                    "name": "pick_cup",
                    "success": True,
                    "outcome_kind": "succeeded",
                },
                {
                    "segment_id": 1,
                    "name": "place_cup",
                    "success": False,
                    "outcome_kind": "runtime_failed",
                    "plan_failures": [{"messages": ["no ik"]}],
                },
            ],
        },
        {
            "schema": "task-program-diagnosis/v1",
            "deployment": "task.yaml",
            "renderer": "no-render",
            "seed": 202,
            "completed": False,
            "success": False,
            "wall_s": 9.0,
            "segments_passed": 1,
            "segments_total": 2,
            "first_failure": {
                "layer": LAYER_DYNAMIC_EXEC,
                "segment_index": 1,
                "segment_name": "place_cup",
                "reason": "settle timeout",
            },
            "grasp_coverage": [
                {
                    "hand": "eef",
                    "target": "cup",
                    "cache_status": "present",
                    "in_cone_grasps": 8,
                }
            ],
            "segments": [
                {
                    "segment_id": 0,
                    "name": "pick_cup",
                    "success": True,
                    "outcome_kind": "succeeded",
                    "unintended_disturbances": [{"uid": "tray", "delta_pos_m": 0.03}],
                },
                {
                    "segment_id": 1,
                    "name": "place_cup",
                    "success": False,
                    "outcome_kind": "post_policy_failed",
                    "failure_reason": "settle_timeout",
                },
            ],
        },
    ]
    agg = aggregate_multi_seed_diagnosis(reports)
    assert agg["schema"] == MULTI_SCHEMA_VERSION
    assert agg["passed_count"] == 1
    assert agg["total_count"] == 3
    assert agg["all_passed"] is False
    assert agg["first_failure_layer_counts"] == {
        LAYER_NONE: 1,
        LAYER_PLANNING_IK: 1,
        LAYER_DYNAMIC_EXEC: 1,
    }
    assert len(agg["fragile_segments"]) == 1
    fragile = agg["fragile_segments"][0]
    assert fragile["segment_id"] == 1
    assert fragile["name"] == "place_cup"
    assert fragile["failure_seeds"] == [101, 202]
    assert fragile["pass_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert agg["per_segment"][0]["disturbance_seeds"] == [202]
    assert agg["grasp_coverage_summary"] == [
        {
            "hand": "eef",
            "target": "cup",
            "cache_statuses": ["present"],
            "min_in_cone_grasps": 4,
            "max_in_cone_grasps": 12,
        }
    ]
    digest = json.loads(format_multi_seed_diagnosis_summary(agg))
    assert digest["passed_count"] == 1
    assert digest["fragile_segments"][0]["name"] == "place_cup"
