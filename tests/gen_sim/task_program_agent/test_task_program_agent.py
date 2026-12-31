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

"""Behavioral contracts for the offline Task Program agent (no model or simulator)."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Barrier
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from tensordict import TensorDict

from embodichain.gen_sim.task_program_agent import (
    __main__ as cli,
    _codex as codex,
    _diagnose as diagnosis,
    _evaluator as evaluator,
    _isolate as isolate,
    _resident as resident,
    _workspace as workspace,
)

pytestmark = pytest.mark.no_sim
ROOT = Path(__file__).resolve().parents[3]
SKILL = ROOT / ".agents/skills/debug-task-program"
TASKS = ROOT / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation"
HANDOVER = TASKS / "hand_over/task.dual_ur5_dh_pgi_140_80.yaml"
HIDDEN = (124801, 310006)


def _stage(selector: Path, output: Path, **kwargs) -> workspace.StagedJob:
    return workspace.stage_workspace(
        selector, output, repo_root=ROOT, skill_dir=SKILL, **kwargs
    )


@pytest.fixture
def job(tmp_path: Path) -> workspace.StagedJob:
    return _stage(
        HANDOVER,
        tmp_path / "trial",
        dev_verify_seeds=(101, 202),
        confirm_seeds=HIDDEN,
        blind_mask=True,
    )


@pytest.fixture
def external_job(tmp_path: Path) -> workspace.StagedJob:
    # A generated selector lives under outputs, but the pristine answer does not.
    source = tmp_path / "library"
    source.mkdir()
    selector = tmp_path / "outputs/case/task.yaml"
    selector.parent.mkdir(parents=True)
    components = {
        "environment": {"physics": "default"},
        "embodiment": {},
        "program": {"program": [{"segment": "pick"}]},
        "integration": {"integration_id": "original"},
        "execution_policy": {"motion": {"velocity_limit": 0.2}},
    }
    for name, doc in components.items():
        (source / f"{name}.yaml").write_text(yaml.safe_dump(doc))
    selector.write_text(
        yaml.safe_dump(
            {
                "environment": {"component": str(source / "environment.yaml")},
                "embodiment": {"component": str(source / "embodiment.yaml")},
                "task_program": {
                    "program": "../../library/program.yaml",
                    "integration": {"component": str(source / "integration.yaml")},
                    "execution_policy": "../../library/execution_policy.yaml",
                },
            }
        )
    )
    return workspace.stage_workspace(
        selector,
        tmp_path / "outputs/trial",
        repo_root=tmp_path,
        skill_dir=SKILL,
        blind_mask=True,
    )


def test_blind_mask_covers_resolved_sources_without_nested_mounts(
    external_job: workspace.StagedJob,
) -> None:
    masks = set(map(Path, external_job.masked_paths))
    assert Path("/src/outputs") in masks
    for name in ("integration", "execution_policy", "program"):
        original = Path(f"/src/library/{name}.yaml")
        assert any(original.is_relative_to(mask) for mask in masks), original
    assert not any(masks.intersection(path.parents) for path in masks)
    assert Path("/src") not in masks


@pytest.mark.parametrize(
    ("uid", "link_local", "expected"),
    [("obj_020", False, 1), ("missing", False, None), ("missing", True, 0)],
)
def test_cone_in_target_frame(
    monkeypatch: pytest.MonkeyPatch, uid: str, link_local: bool, expected: int | None
) -> None:
    from embodichain.lab.gym.envs.task_program import _grasp_preparation

    # The cached TCP approaches along local +Z. A quarter turn about Y maps it to world +X.
    pose = torch.tensor(
        [
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ]
    )
    obj = SimpleNamespace(get_local_pose=lambda **_: pose)
    sim = SimpleNamespace(get_rigid_object={"obj_020": obj}.get)
    binding = SimpleNamespace(entity_id="hammer", simulation_uid=uid)
    adapter = SimpleNamespace(
        _registration=SimpleNamespace(
            scene_binding=SimpleNamespace(rigid_objects=[binding])
        ),
        assemble_runtime=lambda integration: object(),
    )
    cache = Mock()
    cache.with_commands.return_value = cache
    cache._label_job.return_value = ("key", None, None, None)
    cache._lookup.return_value = ({"grasp_pose": torch.eye(4)[None]}, None, None)
    src = SimpleNamespace(
        target="hammer",
        hand="eef",
        cache=cache,
        commands=torch.zeros(1, 2, 1),
        affordance=SimpleNamespace(
            mesh_vertices=None, mesh_triangles=None, validation_attrs={}
        ),
        pose_adjustment=None,
        approach=SimpleNamespace(
            link_local=link_local,
            tcp_tolerance_deg=10,
            directions=torch.tensor([[1.0, 0.0, 0.0]]),
        ),
    )
    monkeypatch.setattr(
        _grasp_preparation, "_program_grasp_inputs", lambda *a, **kw: [src]
    )
    env = SimpleNamespace(unwrapped=SimpleNamespace(sim=sim))
    (row,) = diagnosis.inspect_grasp_coverage(
        env, SimpleNamespace(integration=None), adapter
    )
    assert row["target"] == "hammer"
    if expected is None:
        assert row["cache_status"] == "error" and uid in row["error"]
        assert "in_cone_grasps" not in row
        return
    assert row["in_cone_grasps"] == expected
    assert row["min_angle_deg"] == (90 if link_local else 0)


# Portable contract checks run even on CI workers without user namespaces.
@pytest.fixture
def bwrap() -> None:
    if not shutil.which("bwrap"):
        pytest.skip("bubblewrap not installed")
    probe = subprocess.run(
        ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if probe.returncode and any(
        msg in probe.stderr.lower()
        for msg in (
            "operation not permitted",
            "no permissions",
            "user namespaces are not enabled",
        )
    ):
        pytest.skip(f"User namespaces unavailable: {probe.stderr.strip()}")
    assert probe.returncode == 0, probe.stderr


def test_external_answers_hidden_but_siblings_visible(
    external_job: workspace.StagedJob, tmp_path: Path, bwrap: None
) -> None:
    (tmp_path / "library/notes.txt").write_text("visible")
    cmd = isolate.sandbox(
        external_job.work_dir,
        gpu=False,
        ro_binds=((tmp_path, "/src"),),
        masked_paths=external_job.masked_paths,
    )
    check = """
from pathlib import Path
assert not list(Path('/src/outputs').iterdir())
for name in ('integration', 'execution_policy'):
    try:
        assert not Path(f'/src/library/{name}.yaml').read_bytes()
    except PermissionError:
        pass  # nodev mounts also make the null device unreadable.
assert Path('/src/library/notes.txt').read_text() == 'visible'
assert Path('/job/editable/integration.yaml').read_bytes()
"""
    subprocess.run(
        cmd + ["--", "/usr/bin/python3", "-c", check], check=True, timeout=10
    )


@pytest.fixture
def resources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    # Tiny subprocesses should not depend on the test runner's RAM or GPU load.
    monkeypatch.setattr(isolate, "available", lambda: 16 * 1024**2)
    monkeypatch.setattr(evaluator, "available", isolate.available)
    monkeypatch.setattr(evaluator, "gpu_free_mib", lambda: None)
    monkeypatch.setattr(resident, "gpu_free_mib", lambda: None)
    data = tmp_path / "data"
    (data / "download/.locks").mkdir(parents=True)
    return dict(
        repo_root=ROOT,
        data_root=data,
        cache_dir=tmp_path / "cache",
        lock_paths=(tmp_path / "gpu.lock",),
    )


def test_real_sandbox_isolates_answers_labels_and_data(
    job: workspace.StagedJob,
    resources: dict,
    bwrap: None,
) -> None:
    (resources["data_root"] / "asset.txt").write_text("original")
    probe = """
import os, sys
from pathlib import Path
import embodichain.extensions
assert embodichain.extensions.__file__.startswith('/src/extensions/src/')
assert not list(Path('/src/embodichain/gen_sim/task_program_agent').iterdir())
assert not list(Path(sys.argv[1]).iterdir())
assert Path('/data/asset.txt').read_text() == 'original'
(Path.home() / '.cache/probe.txt').write_text('shared')
assert Path('/cache/probe.txt').read_text() == 'shared'
for name in ('/job/frozen/program.yaml', '/job/editable/integration.yaml',
             '/data/asset.txt', '/tmp/.cache/embodichain/grasp_annotator_cache/validated',
             '/cache/embodichain/grasp_annotator_cache/validated', '/data', sys.argv[1]):
    assert Path(name).exists() and not os.access(name, os.W_OK), name
for name in ('/data/derived', '/data/assembled', '/data/download/.locks'):
    (Path(name) / 'artifact').write_text('private')
print('mounts ok')
"""
    target = f"/src/{HANDOVER.parent.relative_to(ROOT)}"
    with evaluator.SimBridge(job, **resources) as bridge:
        assert "mounts ok" in bridge(["-c", probe, target])
    assert (resources["cache_dir"] / "probe.txt").read_text() == "shared"
    assert not list(resources["data_root"].rglob("artifact"))
    assert len(list(resources["cache_dir"].rglob("artifact"))) == 3


def test_blind_workspace_keeps_private_seeds_and_localizes_resources(
    tmp_path: Path,
) -> None:
    selector = TASKS / "cable/route_the_cable/task.yam.yaml"
    staged = _stage(selector, tmp_path / "cable", blind_mask=True, confirm_seeds=HIDDEN)
    assert json.loads(staged.manifest_path.read_text())["confirm_seeds"] == list(HIDDEN)
    brief = (staged.work_dir / "TASK_BRIEF.md").read_text()
    assert not any(str(seed) in brief for seed in HIDDEN)
    assert (staged.work_dir / ".agents/skills/debug-task-program/SKILL.md").is_file()
    assert (
        staged.work_dir
        / ".agents/skills/debug-task-program/references/source-and-diagnostics.md"
    ).is_file()
    env = yaml.safe_load((staged.work_dir / "frozen/env.yaml").read_text())
    asset = env["simulation"]["usd_scene"]["source"]["file_path"]
    assert (staged.work_dir / "frozen" / asset).read_bytes() == (
        selector.parent / "cable.usda"
    ).read_bytes()


def test_gym_loads_local_collision_meshes_from_each_staged_bundle(
    tmp_path: Path,
) -> None:
    from embodichain.lab.gym.utils._component_composition import _resolve_gym_components

    task = TASKS / "tableware/pour_water"
    job = _stage(task / "task.cobotmagic.fluid.yaml", tmp_path / "fluid")
    audit = workspace.audit_submission(job.output_dir)
    assert audit["passed"]
    for root in (job.work_dir, Path(audit["eval_bundle"])):
        selector = yaml.safe_load((root / "task.yaml").read_text())
        config = _resolve_gym_components(selector, base_dir=root).config
        objects = {obj["uid"]: obj for obj in config["rigid_object"]}
        for name in ("cup", "bottle"):
            obj = objects[name]
            path = Path(obj["particle_collision_shape"]["fpath"])
            assert path.parent == root / "frozen/resources"
            assert (
                path.read_bytes() == (task / "boundaries" / f"{name}.obj").read_bytes()
            )
            assert obj["visual_shape"]["fpath"] == f"PourWaterAssets/{name}.glb"


@pytest.mark.parametrize("selection", ["scene", "direct", "variants"])
def test_staging_freezes_selected_scene_for_both_gym_loaders(
    tmp_path: Path, selection: str
) -> None:
    from embodichain.lab.gym.utils.composition import resolve_gym_components

    task = yaml.safe_load(HANDOVER.read_text())
    # Keep named embodiment and policy references; only the task-local files move.
    for key in ("program", "integration"):
        task["task_program"][key] = str(HANDOVER.parent / task["task_program"][key])
    task.pop("environment")
    env = yaml.safe_load((HANDOVER.parent / "env.yaml").read_text())
    owner = tmp_path / "library"
    owner.mkdir()
    component = owner / "selected.yaml"
    mesh = owner / "object.glb"
    mesh.write_bytes(b"scene-local")
    env["simulation"]["rigid_object"][0]["shape"]["fpath"] = "./object.glb"
    ref = "./library/selected.yaml"
    if selection == "scene":
        scene = {
            "scene_id": env.pop("environment_id"),
            "simulation": env.pop("simulation"),
        }
        component.write_text(yaml.safe_dump(scene))
        task.update(env, scene={"component": ref})
    else:
        component.write_text(yaml.safe_dump(env))
        variants = {"default": ref, "newton": "./unused.yaml"}
        if selection == "variants":
            variants["default"] = {"component": ref}
            task["environment"] = {"variants": variants}
        else:
            task["environment"] = variants
    source = tmp_path / "task.yaml"
    source.write_text(yaml.safe_dump(task))
    original = resolve_gym_components(task, base_dir=tmp_path).config
    job = _stage(source, tmp_path / "trial")
    assert job.physics == original["physics"] == "default"
    assert job.renderer == "hybrid"
    assert diagnosis._diagnosis_settings(source, "auto", True, None) == (
        job.renderer,
        job.renderer_reason,
        "cpu",
    )
    assert str(component) in json.loads(job.manifest_path.read_text())["source_hashes"]
    audit = workspace.audit_submission(job.output_dir)
    assert audit["passed"]
    for root in (job.work_dir, Path(audit["eval_bundle"])):
        staged = yaml.safe_load((root / "task.yaml").read_text())
        config = resolve_gym_components(staged, base_dir=root).config
        local = Path(config["rigid_object"][0]["shape"]["fpath"])
        assert local.is_relative_to(root) and local.read_bytes() == mesh.read_bytes()


@pytest.mark.parametrize(
    "environment",
    [
        {"newton": "env.yaml"},
        {"component": "env.yaml", "default": "env.yaml"},
        {"variants": {"default": "env.yaml"}, "default": "env.yaml"},
        {"default": {"component": "env.yaml", "overrides": {}}},
    ],
)
def test_staging_does_not_silently_choose_an_invalid_environment(
    tmp_path: Path, environment: dict
) -> None:
    selector = tmp_path / "task.yaml"
    selector.write_text(
        yaml.safe_dump({"environment": environment, "task_program": {}})
    )
    with pytest.raises(ValueError, match="environment"):
        _stage(selector, tmp_path / "trial")


def test_staged_inline_integration_matches_original_program(tmp_path: Path) -> None:
    from embodichain.cli.task_program import _inspect_deployment

    source = TASKS / "repeated_pick_place/task.so101_follower.yaml"
    original = _inspect_deployment(source, explain=True)
    job = _stage(source, tmp_path / "trial")
    audit = workspace.audit_submission(job.output_dir)
    assert audit["passed"]
    for root in (job.work_dir, Path(audit["eval_bundle"])):
        result = _inspect_deployment(root / "task.yaml", explain=True)
        assert result["program_fingerprint"] == original["program_fingerprint"]
        assert result["scene_binding"] == original["scene_binding"]


def test_staging_resolves_component_overrides(tmp_path: Path) -> None:
    pour = _stage(
        TASKS / "tableware/pour_water/task.cobotmagic.yaml", tmp_path / "pour"
    )
    policy = yaml.safe_load(
        (pour.work_dir / "editable/execution_policy.yaml").read_text()
    )
    assert policy["motion"]["sample_count"] == 160
    assert pour.program_segment_count == 4
    assert (
        yaml.safe_load((pour.work_dir / "task.yaml").read_text())["collection"][
            "max_attempts"
        ]
        == 1
    )

    blocks = _stage(
        TASKS / "tableware/blocks_ranking_rgb/task.tianji_marvin.yaml",
        tmp_path / "blocks",
    )
    cfg = yaml.safe_load((blocks.work_dir / "editable/integration.yaml").read_text())
    pose = cfg["profile"]["skill_options"]["pick"]["fixed_object_to_eef"]
    assert "quaternion_xyzw" in pose and "rotation_matrix" not in pose


def test_staging_preserves_camera_overrides_and_shorthand_segments(
    tmp_path: Path,
) -> None:
    selector = TASKS / "tableware/stack_blocks_two/task.ur5.dexuni.yaml"
    staged = _stage(selector, tmp_path / "newton")
    actual = yaml.safe_load((staged.work_dir / "task.yaml").read_text())
    camera = yaml.safe_load(selector.read_text())["embodiment"]["camera_overrides"]
    assert actual["embodiment"]["camera_overrides"] == camera
    assert workspace.count_deployment_segments(selector) == 2


def test_audited_bundle_contains_the_repair_not_the_fault_or_scratch(
    tmp_path: Path,
) -> None:
    fault = {
        "id": "offset",
        "edits": [
            {
                "file": "integration.yaml",
                "path": "/profile/skill_options/hand_over/pre_grasp_distance",
                "value": 0.25,
            }
        ],
    }
    trial = _stage(HANDOVER, tmp_path / "trial", fault_spec=fault)
    editable = trial.work_dir / "editable"
    path = editable / "integration.yaml"
    cfg = yaml.safe_load(path.read_text())
    options = cfg["profile"]["skill_options"]["hand_over"]
    assert options["pre_grasp_distance"] == 0.25
    options["pre_grasp_distance"] = 0.08
    path.write_text(yaml.safe_dump(cfg))
    (trial.work_dir / "scratch/experiment.py").touch()
    result = workspace.audit_submission(trial.output_dir)
    assert result["passed"] and result["changed_files"] == ["editable/integration.yaml"]
    bundle = Path(result["eval_bundle"])
    assert (bundle / "editable/integration.yaml").read_bytes() == path.read_bytes()
    assert not (bundle / "scratch").exists()


@pytest.mark.parametrize("invalid", [None, 0.9, float("nan"), True])
def test_limit_violation_rejected_before_run_and_correctable(
    job: workspace.StagedJob,
    resources: dict,
    invalid: object,
) -> None:
    path = job.work_dir / "editable/execution_policy.yaml"
    cfg = yaml.safe_load(path.read_text())
    cap = cfg["motion"]["velocity_limit"]
    cfg["motion"]["velocity_limit"] = invalid
    path.write_text(yaml.safe_dump(cfg))
    with evaluator.SimBridge(job, **resources) as bridge:
        with pytest.raises(ValueError, match="velocity_limit"):
            bridge([])
    assert not (job.output_dir / "runs").exists()
    assert not workspace.audit_submission(job.output_dir)["passed"]
    assert not (job.output_dir / "eval_bundle").exists()
    cfg["motion"]["velocity_limit"] = cap / 2
    path.write_text(yaml.safe_dump(cfg))
    assert workspace.audit_submission(job.output_dir)["passed"]


@pytest.mark.parametrize("change", ["program", "assurance", "monitor"])
def test_audit_rejects_weakened_acceptance(
    job: workspace.StagedJob, change: str
) -> None:
    if change == "program":
        (job.work_dir / "frozen/program.yaml").write_text("program: []")
    elif change == "assurance":
        path = job.work_dir / "editable/execution_policy.yaml"
        policy = yaml.safe_load(path.read_text())
        policy["effect_assurance"] = "projected"
        path.write_text(yaml.safe_dump(policy))
    else:
        path = job.work_dir / "editable/integration.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["profile"]["effect_monitors"]["hand_over"]["params"][
            "consecutive_samples"
        ] = 1
        path.write_text(yaml.safe_dump(cfg))
    report = workspace.audit_submission(job.output_dir)
    assert not report["passed"] and report["eval_bundle"] is None


@pytest.mark.parametrize(
    ("mesh", "declared", "expected"),
    [
        ("object.glb", None, "hybrid"),
        ("object.glb", "no-render", "no-render"),
        ("object-zup.glb", None, "no-render"),
    ],
)
def test_collision_mesh_axis_convention(
    mesh: str, declared: str | None, expected: str
) -> None:
    env = {
        "simulation": {"background": [{"shape": {"shape_type": "Mesh", "fpath": mesh}}]}
    }
    if declared:
        env["render_cfg"] = {"renderer": declared}
    assert workspace.resolve_sim_renderer({}, env)[0] == expected
    if not declared:
        incompatible = "hybrid" if expected == "no-render" else "no-render"
        with pytest.raises(ValueError, match="incompatible"):
            workspace.resolve_sim_renderer({}, env, override=incompatible)


def test_glb_visual_is_not_a_collision_mesh() -> None:
    mesh = {"shape_type": "Mesh", "fpath": "table.glb"}
    table = {"shape": {"shape_type": "Cylinder"}, "visuals": [{"representation": mesh}]}
    env = {"render_cfg": {"renderer": "hybrid"}, "simulation": {"background": [table]}}
    assert (
        workspace.resolve_sim_renderer({}, env, disable_sensor=True)[0] == "no-render"
    )
    assert workspace.resolve_sim_renderer({}, env, disable_sensor=False)[0] == "hybrid"
    table["shape"] = mesh
    env["simulation"]["rigid_object"] = [{"shape": dict(mesh, fpath="cup-zup.glb")}]
    with pytest.raises(ValueError, match="mixes"):
        workspace.resolve_sim_renderer({}, env)


def test_automatic_seed_selection_and_confirm_exclusion() -> None:
    assert cli._parse_dev_verify_seeds("auto", 0, segment_count=9) == (101, 202)
    assert cli._parse_dev_verify_seeds("auto", 0, segment_count=10) == (
        101,
        202,
        303,
        404,
    )
    assert cli._parse_dev_verify_seeds("auto", 101, segment_count=12) == (202, 303, 404)
    assert cli._parse_dev_verify_seeds("", 0) == ()
    with pytest.raises(ValueError, match="distinct"):
        cli._parse_dev_verify_seeds("9,9", 0)
    with pytest.raises(ValueError, match="exclude"):
        cli._parse_seeds("101,999", 0, exclude=(101, 202))
    hidden = cli._parse_seeds(None, 0, exclude=(101, 202))
    assert len(set(hidden)) == 2 and set(hidden).isdisjoint({0, 101, 202})


@pytest.mark.parametrize("raw", ["", "  ", ", ,"])
def test_run_rejects_empty_confirmation_before_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    monkeypatch.setattr(cli, "stage_workspace", lambda *a, **kw: pytest.fail("staged"))
    with pytest.raises(ValueError, match="confirmation seed"):
        cli.main(
            [
                "run",
                "--deployment",
                str(HANDOVER),
                "--output",
                str(tmp_path),
                "--confirm-seeds",
                raw,
            ]
        )


def test_staging_rejects_overlapping_seeds_even_without_cli(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="overlap"):
        _stage(
            HANDOVER, tmp_path / "trial", dev_verify_seeds=(101,), confirm_seeds=(101,)
        )


@pytest.mark.parametrize(
    "args",
    [
        ["--stock-seed", str(HIDDEN[0])],
        ["--diagnose", "--seed", str(HIDDEN[1])],
        ["--diagnose", "--seeds", f"0,{HIDDEN[0]}"],
        ["--diagnose", "--seeds", "0,0"],
        ["--resume-from-segment", "auto", "--seed", str(HIDDEN[1])],
        ["--resume-from-segment", "0"],
        ["--verify-dev-seeds", "extra"],
    ],
)
def test_invalid_requests_create_no_candidate(
    job: workspace.StagedJob,
    resources: dict,
    args: list[str],
) -> None:
    with evaluator.SimBridge(job, **resources) as bridge:
        with pytest.raises(ValueError):
            bridge(args)
    assert not (job.output_dir / "runs").exists()


def _record(
    directory: Path, seed: int, *, start: float = 0.0, action: float = 0.0
) -> None:
    states = TensorDict({"position": torch.tensor([[start, 1.0]])}, batch_size=[1, 2])
    episode = dict(
        seed=seed,
        completed=True,
        success=True,
        segments=[{"name": "pick", "success": True}],
    )
    torch.save(
        {
            "states": states,
            "actions": torch.tensor([[[0.0], [action]]]),
            "terminal_states": states[:, -1],
            "meta": {"demo_episodes": [episode]},
        },
        directory / "traj_env0.pt",
    )


def test_seed_is_provenance_not_physical_diversity(tmp_path: Path) -> None:
    def inspect(seed: int, **changes: float) -> dict:
        _record(tmp_path, seed, **changes)
        return evaluator.inspect_trajectory(tmp_path, original_selector=HANDOVER)

    base = inspect(7)
    repeated = inspect(9)
    moved = inspect(9, action=2.0)
    assert repeated["recorded_seed"] == 9
    assert base["trajectory_sha256"] == repeated["trajectory_sha256"]
    assert moved["trajectory_sha256"] != repeated["trajectory_sha256"]
    assert moved["initial_state_sha256"] == base["initial_state_sha256"]
    assert inspect(7, start=3.0)["initial_state_sha256"] != base["initial_state_sha256"]


@pytest.mark.parametrize(
    ("replay", "passed"),
    [
        (None, True),
        (
            {"status": "unavailable", "accepted": True, "physical_satisfied": True},
            False,
        ),
        (
            {"status": "recomputed", "accepted": True, "physical_satisfied": False},
            False,
        ),
        ({"status": "recomputed", "accepted": True, "physical_satisfied": True}, True),
    ],
)
def test_stock_success_does_not_override_frozen_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay: dict | None,
    passed: bool,
) -> None:
    _record(tmp_path, 17)
    monkeypatch.setattr(evaluator, "_replay_frozen_evaluation", lambda *args: replay)
    traj = evaluator.inspect_trajectory(tmp_path, original_selector=HANDOVER)
    assert evaluator._seed_passed(returncode=0, seed=17, traj=traj) is passed
    assert not evaluator._seed_passed(returncode=0, seed=99, traj=traj)
    assert not evaluator._seed_passed(returncode=1, seed=17, traj=traj)


@pytest.mark.parametrize(
    "eligible,finished", [([True], True), ([False], False), ([], False)]
)
def test_final_rejection_counts_execution_but_never_qualifies(
    tmp_path: Path, eligible: list[bool], finished: bool
) -> None:
    trace = {
        "completed": False,
        "terminal_reason": "task_incomplete",
        "execution_eligible": eligible,
        "segments": [{"name": "place", "success": True}],
    }
    log = tmp_path / "stock.log"
    log.write_text("Failed demo trace: " + json.dumps(trace))
    result = evaluator.inspect_trajectory(tmp_path, log_path=log)
    assert result["execution_completed"] is finished
    assert not result["completed"] and not result["success"]
    assert not evaluator._seed_passed(returncode=0, seed=0, traj=result)


def test_failed_trace_retains_first_planning_error(tmp_path: Path) -> None:
    attempt = {
        "planner_diagnostics": {"backend": "toppra", "messages": ["unreachable"]}
    }
    runtime = {
        "failures": [{"code": "semantic_call_failed", "semantic_id": "pick"}],
        "calls": [{"semantic_id": "pick", "plan_attempts": [attempt]}],
    }
    trace = {
        "terminal_reason": "segment_validation_failed",
        "segments": [
            {"name": "pick", "success": False, "metadata": {"runtime": runtime}}
        ],
    }
    log = tmp_path / "stock.log"
    log.write_text(f"setup\nFailed demo trace: {json.dumps(trace)}\n")
    result = evaluator.inspect_trajectory(tmp_path, log_path=log)
    assert not result["has_trajectory"] and not result["success"]
    (segment,) = result["segments"]
    assert segment["runtime_failures"][0]["code"] == "semantic_call_failed"
    assert segment["plan_failures"][0]["messages"] == ["unreachable"]


@pytest.fixture
def stock(monkeypatch: pytest.MonkeyPatch, resources: dict) -> SimpleNamespace:
    """Replace only the subprocess boundary, retaining real staging, scheduler and receipts."""
    state = SimpleNamespace(fail=set(), launched=[], barrier=None, sanity=True)

    @contextmanager
    def child(cmd: list[str], log: Path, **kwargs):
        log.touch()
        if "/sanity_out" in cmd:
            (log.parent / "result.json").write_text(
                json.dumps(
                    {
                        "passed": state.sanity,
                        "anomalies": [] if state.sanity else ["dropped object"],
                    }
                )
            )
            rc = 0
        else:
            seed = int(cmd[cmd.index("--seed") + 1])
            selector = cmd[cmd.index("--gym-config") + 1]
            if selector == "/bundle/task.yaml":
                paths = cmd[cmd.index("PYTHONPATH") + 1].split(":")
                assert "/job" not in paths
                assert {"/src", "/src/extensions/src"}.issubset(paths)
                assert cmd[cmd.index("/bundle") - 2] == "--ro-bind"
            cache = Path(cmd[cmd.index("/cache") - 1])
            state.launched.append((selector, seed, cache))
            if state.barrier is not None and seed != 0:
                state.barrier.wait(timeout=5)
            rc = int(seed in state.fail)
            if not rc:
                _record(log.parent, seed, start=float(seed))
        yield SimpleNamespace(returncode=rc, poll=lambda: rc)

    monkeypatch.setattr(evaluator, "child", child)
    return state


def test_stock_benchmark_counts_each_verdict_not_best_or_exit_code(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with evaluator.SimBridge(job, **resources) as bridge:
        bridge([])
        assert bridge.stats["last_stock_passed"] is True
        monkeypatch.setattr(
            evaluator,
            "_replay_frozen_evaluation",
            lambda *args: {
                "status": "recomputed",
                "accepted": False,
                "physical_satisfied": False,
            },
        )
        assert "exit=0" in bridge([])
        assert bridge.stats["last_stock_passed"] is False


@pytest.mark.parametrize(
    ("failed", "expected"), [(0, [0]), (101, [0, 101, 202]), (None, [0, 101, 202])]
)
def test_dev_gate_requires_primary_and_every_extra_seed(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    failed: int | None,
    expected: list[int],
) -> None:
    if failed is not None:
        stock.fail.add(failed)
    stock.barrier = Barrier(2)
    with evaluator.SimBridge(
        job, **resources, eval_workers=2, launch_stagger_s=0
    ) as bridge:
        bridge(["--verify-dev-seeds"])
    gate = json.loads((job.output_dir / "runs/sim-01/dev_gate.json").read_text())
    assert gate["seeds_run"] == expected
    assert gate["all_passed"] is (failed is None)
    assert [r["seed"] for r in gate["results"] if not r["passed"]] == (
        [] if failed is None else [failed]
    )
    assert bridge.stats["best_dev_gate_score"][0] is (failed is None)
    assert stock.launched[0][1] == 0
    assert sorted(seed for _, seed, _ in stock.launched) == expected


@pytest.mark.parametrize(
    ("workers", "ram", "peak"), [(1, 16, 1), (2, 16, 2), (2, 8, 1)]
)
def test_independent_seeds_are_ordered_and_ram_bounded(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    ram: int,
    peak: int,
) -> None:
    assert workspace.audit_submission(job.output_dir)["passed"]
    # 8 GiB admits one worker but not the 6 + 2.5 GiB needed for the next.
    monkeypatch.setattr(evaluator, "available", lambda: ram * 1024**2)
    if peak == 2:
        stock.barrier = Barrier(2)
    stock.fail.add(HIDDEN[0])
    result = evaluator.evaluate_independent(
        job.output_dir,
        **resources,
        seeds=HIDDEN,
        max_workers=workers,
        launch_stagger_s=0,
        admit_gib=6.0,
        per_worker_ram_gib=2.5,
    )
    assert not result["all_passed"] and result["passed_count"] == 1
    assert result["peak_active_workers"] == peak
    assert [(x["seed"], x["passed"]) for x in result["results"]] == [
        (HIDDEN[0], False),
        (HIDDEN[1], True),
    ]
    assert all(selector == "/bundle/task.yaml" for selector, _, _ in stock.launched)
    if workers > 1:
        assert len({cache for _, _, cache in stock.launched}) == 2
        assert all(not cache.exists() for _, _, cache in stock.launched)


@pytest.mark.parametrize("workers", [0, evaluator.MAX_EVAL_WORKERS + 1])
def test_invalid_worker_limit_is_rejected(workers: int) -> None:
    with pytest.raises(ValueError, match="max_workers"):
        evaluator._resolve_worker_count(workers, 3)


@pytest.mark.parametrize(
    ("case", "status"),
    [
        ("passed", "verified"),
        ("hidden-failure", "failed"),
        ("changed-after-gate", "failed"),
        ("no-gate", "failed"),
        ("skip-eval", "completed_unverified"),
        ("skip-empty", "completed_unverified"),
        ("broken-scene", "blocked_scene_sanity"),
        ("tampered", "rejected_integrity"),
    ],
)
def test_cli_qualifies_only_the_submitted_candidate(
    tmp_path: Path,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    status: str,
) -> None:
    output = tmp_path / "trial"
    auth = tmp_path / "dummy.json"
    auth.write_text("{}")
    monkeypatch.setattr(cli, "seed_dexsim_mesh_cache", lambda cache: 0)
    stock.sanity = case != "broken-scene"
    if case == "hidden-failure":
        stock.fail.add(HIDDEN[1])

    def agent(
        work, source, logs, binary, auth, prompt, simulate, tick, stats, **kwargs
    ):
        assert all(str(seed) not in prompt for seed in HIDDEN)
        simulate([] if case == "no-gate" else ["--verify-dev-seeds"])
        if case == "changed-after-gate":
            candidate = work / "editable/integration.yaml"
            candidate.write_text(
                candidate.read_text() + "\n# edited after verification\n"
            )
        if case == "tampered":
            (work / "frozen/program.yaml").write_text("program: []")

    runner = Mock(side_effect=agent)
    monkeypatch.setattr(cli, "run_native", runner)
    skip_eval = case in {"skip-eval", "skip-empty"}
    confirmations = () if case == "skip-empty" else HIDDEN
    args = [
        "run",
        "--deployment",
        str(HANDOVER),
        "--output",
        str(output),
        "--codex-bin",
        sys.executable,
        "--auth-json",
        str(auth),
        "--data-root",
        str(resources["data_root"]),
        "--lock-path",
        str(tmp_path / "lock"),
        "--confirm-seeds",
        ",".join(map(str, confirmations)),
        "--no-resident-worker",
        "--eval-workers",
        "1",
    ]
    if skip_eval:
        args.extend(["--skip-eval", "--keep-caches"])
    code = cli.main(args)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == status
    assert (code == 0) == (status in ("verified", "completed_unverified"))
    assert (output / "sim_cache").exists() == skip_eval
    if skip_eval:
        manifest = json.loads((output / "host_meta/manifest.json").read_text())
        assert manifest["confirm_seeds"] == list(confirmations)
        assert report["submitted_dev_gate_passed"]
        assert report["independent_eval"] is None
        return
    if case == "broken-scene":
        runner.assert_not_called()
        assert report["sanity_probe"]["anomalies"] == ["dropped object"]
    if case in {"broken-scene", "tampered"}:
        assert report["independent_eval"] is None
    else:
        assert report["independent_eval"]["seeds"] == [0, *HIDDEN]
        assert report["submitted_dev_gate_passed"] == (
            case not in {"changed-after-gate", "no-gate"}
        )
    if case == "changed-after-gate":
        path = "editable/integration.yaml"
        assert (output / "eval_bundle" / path).read_bytes() == (
            output / "job" / path
        ).read_bytes()
        snapshot = output / "runs/sim-01/candidate/integration.yaml"
        assert snapshot.read_bytes() != (output / "eval_bundle" / path).read_bytes()


def test_resource_limits_and_serial_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = (tmp_path / "sim.lock",)
    with isolate.serial_lock(lock):
        with pytest.raises(TimeoutError):
            with isolate.serial_lock(lock, timeout_seconds=0):
                pytest.fail("both clients acquired the GPU lock")
    with isolate.serial_lock(lock, timeout_seconds=0):
        monkeypatch.setattr(isolate, "available", lambda: 2 * 1024**2)
        with pytest.raises(ValueError, match="stop_gib"):
            isolate.check(time.monotonic(), 10, {}, stop_gib=1)
        with pytest.raises(MemoryError):
            isolate.check(time.monotonic(), 10, {})
        monkeypatch.setattr(isolate, "available", lambda: 16 * 1024**2)
        with pytest.raises(TimeoutError):
            isolate.check(time.monotonic() - 5, 1, {})


def test_worker_cache_shares_blobs_not_mutable_indices(tmp_path: Path) -> None:
    base = tmp_path / "base"
    private = base / "cuda"
    private.mkdir(mode=0o700, parents=True)
    (base / "data_locks").mkdir()
    (base / "data_locks/stale.lock").touch()
    for name in ("kernel.so", "index", "compile.lock"):
        (private / name).write_bytes(b"x" * (512 * 1024))
    worker = tmp_path / "worker"
    evaluator._prepare_worker_cache(base, worker)
    assert (worker / "cuda/kernel.so").samefile(private / "kernel.so")
    assert not (worker / "cuda").stat().st_mode & 0o077
    assert not (worker / "data_locks/stale.lock").exists()
    for name in ("index", "compile.lock"):
        assert not (worker / "cuda" / name).samefile(private / name)


def test_pruning_removes_only_job_copies(tmp_path: Path) -> None:
    host = tmp_path / "host"
    host.mkdir()
    (host / "mesh.obj").write_bytes(b"mesh")
    (host / "candidate.pt").write_bytes(b"label")
    cache = tmp_path / "sim_cache"
    assert evaluator.seed_dexsim_mesh_cache(cache, host_cache_root=host) == 1
    assert evaluator.seed_validated_grasp_cache(host, cache) == 1
    assert (cache / "dexsim/convex_decomposition/mesh.obj").samefile(host / "mesh.obj")
    assert not next(cache.rglob("candidate.pt")).samefile(host / "candidate.pt")
    report = tmp_path / "report.json"
    report.touch()
    result = evaluator.prune_scratch_caches(cache, cache, tmp_path / "absent")
    assert not result["errors"] and result["removed"] == [str(cache)]
    assert result["freed_bytes"] == len(b"meshlabel")
    assert not cache.exists() and report.is_file()
    assert (host / "mesh.obj").read_bytes() == b"mesh"


def test_checkpoint_reuse_is_seed_local_and_lru() -> None:
    cache = resident.SegmentCheckpointCache(max_entries=2)

    def checkpoint(seed: int, segment: int) -> resident.SegmentCheckpoint:
        return resident.SegmentCheckpoint(
            seed=seed,
            segment_index=segment,
            segment_name="pick",
            scene_state={},
            task_state={},
            reset_rigid_poses={},
            exit_rigid_poses={},
            candidate_id="one",
            captured_at=0.0,
        )

    first = checkpoint(0, 0)
    cache.put(first)
    cache.put(checkpoint(101, 0))
    cache.record_failure(0, 1)
    assert cache.resolve_resume_target(0, "auto") == (1, first)
    cache.put(checkpoint(0, 1))
    assert cache.available_segments(0) == [1, 2]
    assert cache.available_segments(101) == []
    cache.record_failure(0, 0)
    assert cache.resolve_resume_target(0, "auto") == (None, None)
    with pytest.raises(ValueError):
        cache.resolve_resume_target(0, 0)


# Exercise the real worker transport and process lifecycle without importing a simulator.
_WORKER = """
import json, sys, shutil
from pathlib import Path
root = Path(sys.argv[1])
def host(path):
    return root / Path(path).relative_to('/runs')
print(json.dumps({'event':'ready'}), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    op = req['op']
    if op == 'shutdown':
        break
    seed = req['seed']
    reply = dict(id=req['id'],ok=True,returncode=0)
    if op == 'stock_run':
        if (root / 'stop').exists():
            sys.exit(1)
        shutil.copyfile(root / f'{seed}.pt',host(req['trajectory_dir']) / 'traj_env0.pt')
        host(req['log_path']).touch()
    elif op == 'resume_segment' and req['segment'] == 7:
        reply.update(ok=False,error_type='RuntimeError',error='safe stop')
    else:
        report = dict(seed=seed, success=True, completed=True, segments=[])
        if op == 'resume_segment':
            report.update(resumed_from_segment=1, is_full_stock_qualification=False)
        host(req['out_json_path']).write_text(json.dumps(report))
    print(json.dumps(reply),flush=True)
"""


def test_diagnostic_resume_is_not_a_full_run_and_worker_crash_falls_back(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resident, "available", isolate.available)
    runs = job.output_dir / "runs"
    runs.mkdir()
    for seed in (0, 101, 202):
        _record(runs, seed)
        (runs / "traj_env0.pt").rename(runs / f"{seed}.pt")
    with evaluator.SimBridge(
        job,
        **resources,
        use_resident_worker=True,
        per_call_timeout_s=10,
        resident_boot_timeout_s=10,
        resident_cmd_builder=lambda: [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _WORKER,
            str(runs),
        ],
    ) as bridge:
        bridge(["--diagnose"])
        bridge(["--diagnose", "--all-dev-seeds"])
        multi = json.loads((runs / "sim-02/diagnosis_multi.json").read_text())
        assert multi["seeds_run"] == [0, 101, 202]
        assert "is_full_stock_qualification=False" in bridge(
            ["--resume-from-segment", "auto"]
        )
        assert "safe stop" in bridge(["--resume-from-segment", "7"])
        bridge(["--stock-seed", "101"])
        assert "best_stock_score" not in bridge.stats
        assert "best_dev_gate_score" not in bridge.stats
        bridge(["--verify-dev-seeds"])
        assert bridge.stats["best_dev_gate_score"] == (True, 3, 3)
        assert bridge.stats["resident_boots"] == 1 and not stock.launched
        (runs / "stop").touch()
        bridge([])
        assert bridge.stats["resident_fallbacks"] == 1
        assert [seed for _, seed, _ in stock.launched] == [0]


@pytest.mark.parametrize(
    ("problem", "layer"),
    [
        ({"static_error": "bad YAML"}, diagnosis.LAYER_STATIC_DECODE),
        (
            {"segments": [{"failure_reason": "missing prepared grasp cache"}]},
            diagnosis.LAYER_AFFORDANCE_GRASP,
        ),
        (
            {"segments": [{"plan_failures": [{"messages": ["no path"]}]}]},
            diagnosis.LAYER_PLANNING_IK,
        ),
        ({"segments": [{"failure_reason": "slip"}]}, diagnosis.LAYER_DYNAMIC_EXEC),
        (
            {"final_acceptance": {"accepted": True, "physical_satisfied": False}},
            diagnosis.LAYER_POST_EVAL,
        ),
        ({"episode_completed": True, "episode_success": True}, diagnosis.LAYER_NONE),
    ],
)
def test_first_failure_distinguishes_planning_execution_and_acceptance(
    problem: dict, layer: str
) -> None:
    result = diagnosis.classify_first_failure(**problem)
    assert result["layer"] == layer


def test_prior_disturbance_is_distinct_from_target_motion() -> None:
    origin = [0, 0, 0, 0, 0, 0, 1]
    before = dict(cup=origin, tray=origin)
    after = dict(cup=[0, 0, 0.1, 0, 0, 0, 1], tray=[0.04, 0, 0, 0, 0, 0, 1])
    moved, unintended = diagnosis.compute_object_displacements(
        before, after, before, target_uid="cup"
    )
    assert {x["uid"] for x in moved} == {"cup", "tray"}
    assert [x["uid"] for x in unintended] == ["tray"]
    assert unintended[0]["delta_pos_m"] == pytest.approx(0.04)
    segments = [
        {"name": "pick", "success": True, "unintended_disturbances": unintended},
        {"name": "place", "success": False, "outcome_kind": "validation_failed"},
        {"name": "park", "success": False, "failure_reason": "ik"},
    ]
    failure = diagnosis.classify_first_failure(segments=segments)
    assert (
        failure["segment_index"] == 1
        and failure["layer"] == diagnosis.LAYER_DYNAMIC_EXEC
    )


def test_diagnosis_uses_manipulated_objects_not_placement_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.gym.envs import demo

    binding = SimpleNamespace(
        entity_id="cup", simulation_uid="obj_01", aliases=("red_cup",)
    )
    scene = SimpleNamespace(rigid_objects=[binding])
    adapter = SimpleNamespace(_registration=SimpleNamespace(scene_binding=scene))
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            _task_program_adapter=adapter,
            cfg=SimpleNamespace(),
            sim=object(),
            robot=SimpleNamespace(get_qpos=lambda: torch.zeros(1, 1)),
        )
    )
    origin = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    lifted = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0]
    initial = dict(obj_01=origin, tray=origin, block=origin)
    snapshots = [
        initial,
        dict(initial, obj_01=lifted),
        dict(initial, obj_01=origin, tray=lifted, block=lifted),
    ]
    monkeypatch.setattr(diagnosis, "_snapshot_rigid_poses", Mock(side_effect=snapshots))

    def episode(env, *, on_segment_completed, **kwargs):
        pick = {"call": {"arguments": {"object": {"entity_id": "red_cup"}}}}
        place = {
            "call": {
                "arguments": {
                    "object": {"entity_id": "cup"},
                    "on": {"entity_id": "tray"},
                }
            }
        }
        move = {"call": {"arguments": {"arguments": {"object": "block"}}}}
        parallel = {
            "branches": {"left": {"calls": [place]}, "right": {"calls": [move]}}
        }
        for i, runtime in enumerate(({"calls": [pick]}, parallel)):
            on_segment_completed(
                SimpleNamespace(
                    name=f"segment_{i}",
                    segment_id=i,
                    target_uid=None,
                    success=True,
                    metadata={"runtime": runtime},
                    failure_reason=None,
                    start_step=i,
                    end_step=i + 1,
                )
            )
        return SimpleNamespace(
            completed=True, all_success=True, terminal_reason="success", length=2
        )

    monkeypatch.setattr(demo, "execute_demo_episode", episode)
    report = diagnosis.diagnose_live_env(
        env, seed=0, selector_path=HANDOVER, skip_reset=True
    )
    first, second = report["segments"]
    assert first["object_displacements"][0]["uid"] == "obj_01"
    assert first["unintended_disturbances"] == []
    assert [d["uid"] for d in second["unintended_disturbances"]] == ["tray"]


def test_held_motion_is_scoped_to_the_active_hand() -> None:
    motion = {
        "skill_id": "move_held_object",
        "call": {"arguments": {"arguments": {"target": "above_tray"}}},
        "resolved_core_policy": {
            "endpoints": [{"resource_id": "arm", "task_state_key": "right"}]
        },
    }
    runtime = {
        "calls": [motion],
        "task_state": {
            "held_objects": [
                {"resource_id": "right", "object_id": "cup", "active_mask": [True]},
                {"resource_id": "left", "object_id": "bottle", "active_mask": [True]},
            ]
        },
    }
    assert diagnosis._manipulated_objects(runtime) == {"cup"}


def test_final_failure_lists_only_unsatisfied_rules_for_the_diagnosed_row() -> None:
    from embodichain.lab.evaluation import EvaluationStatus, RuleResult
    from embodichain.lab.evaluation.observations import _rule_report

    ok, bad = EvaluationStatus.SATISFIED, EvaluationStatus.FAILED
    conditions = {
        "lift": _rule_report(RuleResult(torch.tensor([ok, bad]), {})),
        "place": _rule_report(RuleResult(torch.tensor([bad, ok]), {})),
        "scalar": {"status": "satisfied"},
    }
    failure = diagnosis.classify_first_failure(
        final_acceptance={
            "accepted": False,
            "physical_satisfied": False,
            "conditions": conditions,
        }
    )
    assert set(failure["evidence"]["failed_conditions"]) == {"place"}


def test_multi_seed_summary_counts_only_attempted_segments() -> None:
    reports = []
    for seed, coverage, passed in [(0, 6, 2), (1, 0, 0), (2, 4, 1)]:
        segments = [
            {"segment_id": i, "name": name, "success": i < passed}
            for i, name in enumerate(("pick", "place"))
            if i <= passed
        ]
        reports.append(
            {
                "seed": seed,
                "success": passed == 2,
                "segments": segments,
                "first_failure": diagnosis.classify_first_failure(
                    segments=segments,
                    episode_success=passed == 2,
                    episode_completed=passed == 2,
                ),
                "grasp_coverage": [
                    {"target": "cup", "hand": "eef", "in_cone_grasps": coverage}
                ],
            }
        )
    report = diagnosis.aggregate_multi_seed_diagnosis(reports)
    assert report["passed_count"] == 1 and not report["all_passed"]
    assert report["first_failure_layer_counts"] == {
        diagnosis.LAYER_DYNAMIC_EXEC: 2,
        diagnosis.LAYER_NONE: 1,
    }
    digest = json.loads(diagnosis.format_multi_seed_diagnosis_summary(report))
    place, pick = digest["fragile_segments"]
    assert place["name"] == "place" and place["failure_seeds"] == [2]
    assert place["pass_rate"] == 0.5 and pick["pass_rate"] == pytest.approx(
        2 / 3, abs=0.001
    )
    (coverage,) = digest["grasp_coverage_summary"]
    assert (coverage["min_in_cone_grasps"], coverage["max_in_cone_grasps"]) == (0, 6)


def test_binary_discovery_does_not_require_local_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="codex"):
        codex.find_codex_binary()
    binary = Path(sys.executable).resolve()
    assert codex.find_codex_binary(binary) == binary
    monkeypatch.setattr(shutil, "which", lambda name: str(binary))
    assert codex.find_codex_binary() == binary


def test_custom_binary_name_is_used_inside_sandbox(tmp_path: Path) -> None:
    binary = tmp_path / "bin/codex-linux-x64"
    binary.parent.mkdir()
    binary.touch()
    cmd = codex._client(
        tmp_path,
        ROOT,
        tmp_path,
        codex.find_codex_binary(binary),
        tmp_path / "dummy.json",
    )
    assert Path(cmd[-1]).name == binary.name
    assert Path(cmd[cmd.index(str(Path(cmd[-1]).parent)) - 1]) == binary.parent


@pytest.mark.parametrize(
    ("script", "answer", "expected"),
    [
        ("print(17 * 13)", "221", 0),
        (None, "221", 1),
        ("print(221); raise SystemExit(1)", "221", 1),
        ("print(1221)", "221", 1),
        ("import sys; print(221, file=sys.stderr)", "221", 1),
        ("print(221)", "wrong", 1),
    ],
)
def test_smoke_requires_successful_probe_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    resources: dict,
    script: str | None,
    answer: str,
    expected: int,
) -> None:
    # Only run the fixed, local Python snippet; do not start Codex or access credentials.
    auth = tmp_path / "dummy.json"
    auth.write_text("{}")
    output = tmp_path / "smoke"

    def turn(work, source, logs, binary, auth, prompt, simulate, tick, stats, **kwargs):
        if script is not None:
            simulate(["scratch/probe.py"])
        stats.update(completed=True, last_message=answer)

    monkeypatch.setattr(cli, "run_native", turn)
    monkeypatch.setattr(
        cli, "sandbox", lambda *a, **kw: [sys.executable, "-I", "-S", "-c", script]
    )
    rc = cli.main(
        [
            "smoke",
            "--output",
            str(output),
            "--auth-json",
            str(auth),
            "--codex-bin",
            sys.executable,
        ]
    )
    assert rc == expected
    assert json.loads((output / "stats.json").read_text())["smoke_passed"] is (
        expected == 0
    )


def test_cli_defaults_and_diagnostic_options() -> None:
    parser = cli.build_parser()
    run = parser.parse_args(["run", "--deployment", "task.yaml", "--output", "run"])
    assert run.stop_usd is None and run.service_tier == "priority"
    assert not run.skip_sanity_probe and not run.no_resident_worker
    assert run.eval_workers == 2 and run.renderer == "auto"
    assert run.eval_mode == "per-seed"
    assert cli._parse_dev_verify_seeds(run.dev_verify_seeds, run.seed) == (101, 202)
    diag = parser.parse_args(
        ["diagnose", "--deployment", "task.yaml", "--sandboxed", "--seeds", "0,101"]
    )
    assert diag.sandboxed and diag.seeds == "0,101"
    assert codex.normalize_service_tier("fast") == "priority"
    assert codex.normalize_service_tier("Priority") == "priority"
    with pytest.raises(ValueError):
        codex.normalize_service_tier("unknown")


def test_telemetry_is_advisory_and_unknown_models_have_no_price() -> None:
    usage = {"inputTokens": 1000, "outputTokens": 100, "cacheWriteInputTokens": 250}
    assert codex.estimate_micro_usd(usage, model="gpt-6.1-terra") == 2000
    assert codex.estimate_micro_usd(usage, model="gpt-6.3-astra") == 10000
    assert codex.estimate_micro_usd(usage, model="unknown") is None


# A local stdio peer exercises both sides of the call-budget protocol.
_SERVER = """
import json, sys
if sys.argv[1] == 'sandbox':
    sys.exit(0)
def send(**message):
    print(json.dumps(message),flush=True)
def receive():
    return json.loads(input())
send(id=receive()['id'],result={})
assert receive()['method']=='initialized'
thread=receive()
p=thread['params']
assert p['serviceTier']=='priority' and p['permissions']=='lab'
send(id=thread['id'], result=dict(thread={'id':'t'},model=p['model'],approvalPolicy='never',
                                 activePermissionProfile={'id':'lab'},serviceTier='priority'))
assert receive()['params']['serviceTier']=='priority'
for call, args, ok in [(11,['bad'],False),(12,[],True),(13,[],False)]:
    send(id=call,method='item/tool/call',params=dict(tool='sim_python',arguments={'args':args}))
    response=receive()
    assert response['id']==call and response['result']['success'] is ok
for n in (100,200):
    send(method='thread/tokenUsage/updated',params={'tokenUsage':{'total':{'inputTokens':n}}})
send(method='turn/completed', params={'turn':{'status':'completed'}})
"""


@pytest.mark.parametrize("limit", [None, 0.0009])
def test_native_turn_charges_only_admitted_calls_and_uses_cumulative_tokens(
    tmp_path: Path,
    resources: dict,
    monkeypatch: pytest.MonkeyPatch,
    limit: float | None,
) -> None:
    monkeypatch.setattr(
        codex, "_client", lambda *a, **kw: [sys.executable, "-I", "-S", "-c", _SERVER]
    )
    stats = {}
    simulate = Mock(side_effect=[ValueError("not allowed"), "passed"])
    start = time.monotonic()

    def run(effort: str) -> None:
        codex.run_native(
            tmp_path,
            ROOT,
            tmp_path,
            Path(sys.executable),
            tmp_path / "dummy.json",
            "test",
            simulate,
            lambda: isolate.check(start, 10, stats),
            stats,
            model="gpt-6.3-astra",
            effort=effort,
            service_tier="fast",
            stop_usd=limit,
            max_sim_calls=1,
        )

    with pytest.raises(ValueError, match="effort"):
        run("disabled")
    if limit is None:
        run("medium")
        assert stats["completed"] and stats["active_service_tier"] == "priority"
    else:
        with pytest.raises(RuntimeError, match="spend threshold"):
            run("medium")
    assert simulate.call_count == 2
    assert stats["sim_calls"] == 1 and stats["rejected_calls"] == 1
    assert stats["usage"]["inputTokens"] == 200
    assert stats["api_equivalent_micro_usd"] == 1000
    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert [e["budget"]["remaining_calls"] for e in events if "budget" in e] == [1, 0]


def test_cone_multi_direction_union_and_rigidized_articulation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.gym.envs.task_program import _grasp_preparation

    # Two cached TCPs: one along +Z, one along +X. Two approach directions (+Z and +X)
    # should yield union=2 (not max=1), resolved via rigidized_articulations -> get_articulation.
    g0 = torch.eye(4)
    g1 = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    art_obj = SimpleNamespace(get_local_pose=lambda **_: torch.eye(4)[None])
    sim = SimpleNamespace(
        get_rigid_object=lambda uid: None,
        get_articulation={"art_bottle": art_obj}.get,
    )
    binding = SimpleNamespace(entity_id="bottle", simulation_uid="art_bottle")
    adapter = SimpleNamespace(
        _registration=SimpleNamespace(
            scene_binding=SimpleNamespace(
                rigid_objects=[], rigidized_articulations=[binding]
            )
        ),
        assemble_runtime=lambda integration: object(),
    )
    cache = Mock()
    cache.with_commands.return_value = cache
    cache._label_job.return_value = ("k2", None, None, None)
    cache._lookup.return_value = (
        {"grasp_pose": torch.stack([g0, g1])},
        None,
        None,
    )
    src = SimpleNamespace(
        target="bottle",
        hand="right_eef",
        cache=cache,
        commands=torch.zeros(1, 2, 1),
        affordance=SimpleNamespace(
            mesh_vertices=None, mesh_triangles=None, validation_attrs={}
        ),
        pose_adjustment=None,
        approach=SimpleNamespace(
            link_local=False,
            tcp_tolerance_deg=10.0,
            directions=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        ),
    )
    monkeypatch.setattr(
        _grasp_preparation, "_program_grasp_inputs", lambda *a, **kw: [src]
    )
    env = SimpleNamespace(unwrapped=SimpleNamespace(sim=sim))
    (row,) = diagnosis.inspect_grasp_coverage(
        env, SimpleNamespace(integration=None), adapter
    )
    assert row["cache_status"] == "present"
    assert row["in_cone_grasps"] == 2
    assert row["min_angle_deg"] == 0.0


def test_format_diagnosis_summary_includes_geometry_and_first_failed_trace() -> None:
    report = {
        "schema": diagnosis.SCHEMA_VERSION,
        "seed": 0,
        "renderer": "no-render",
        "completed": False,
        "success": False,
        "terminal_reason": "segment_validation_failed",
        "segments_passed": 1,
        "segments_total": 2,
        "total_steps": 40,
        "wall_s": 3.5,
        "first_failure": {"layer": diagnosis.LAYER_DYNAMIC_EXEC, "segment_index": 1},
        "grasp_coverage": [],
        "scene_geometry": {
            "rigid_objects": {"obj_cup": {"extents_m": [0.08, 0.08, 0.11]}},
            "articulations": {},
            "robot_parts": {"right_eef": {"qpos_limits": [[0.0, 0.04]]}},
        },
        "segments": [
            {"segment_id": 0, "name": "ok_seg", "success": True, "steps": 10},
            {
                "segment_id": 1,
                "name": "bad_seg",
                "success": False,
                "steps": 30,
                "trace_samples": [{"step": i} for i in range(8)],
            },
        ],
    }
    parsed = json.loads(diagnosis.format_diagnosis_summary(report))
    assert parsed["scene_geometry"]["rigid_objects"]["obj_cup"]["extents_m"] == [
        0.08,
        0.08,
        0.11,
    ]
    assert parsed["first_failed_segment_trace"]["segment_name"] == "bad_seg"
    assert len(parsed["first_failed_segment_trace"]["samples"]) == 6


def test_preflight_contract_and_diagnosis_attachment_preserve_audit(
    job: workspace.StagedJob,
) -> None:
    contract_path = job.work_dir / "frozen" / "preflight_contract.json"
    assert contract_path.is_file()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    assert contract["schema"] == "task-program-static-preflight/v1"
    assert contract["program_segment_count"] == job.program_segment_count
    assert "preflight_contract.json" in (job.work_dir / "TASK_BRIEF.md").read_text()

    diag_path = workspace.attach_preflight_diagnosis(
        job,
        {
            "seed": 0,
            "success": False,
            "first_failure": {"layer": "planning_or_ik_retiming"},
        },
        '{"first_failure": {"layer": "planning_or_ik_retiming"}}',
    )
    assert diag_path.is_file()
    assert (
        "Baseline Preflight Diagnosis" in (job.work_dir / "TASK_BRIEF.md").read_text()
    )
    audit_ok = workspace.audit_submission(job.output_dir)
    assert audit_ok["passed"]
    # Preflight metadata must not pollute the clean independent eval bundle.
    assert not (
        job.output_dir / "eval_bundle" / "frozen" / "preflight_contract.json"
    ).exists()
    assert not (
        job.output_dir / "eval_bundle" / "frozen" / "preflight_diagnosis.json"
    ).exists()

    # Mutating the locked preflight artifact must be caught as frozen tampering.
    diag_path.write_text('{"tampered": true}\n', encoding="utf-8")
    audit_bad = workspace.audit_submission(job.output_dir)
    assert not audit_bad["passed"]
    assert any("preflight_diagnosis.json" in v for v in audit_bad["violations"])


def test_concise_log_tail_strips_demo_trace_and_dexsim_noise(tmp_path: Path) -> None:
    log = tmp_path / "sim.log"
    lines = [
        "[DexSim WARNING] Generated conventional CPU tangent frames for mesh A",
        "[DexSim WARNING] Generated conventional CPU tangent frames for mesh B",
        "Ranked 1180 validated grasps from key.pt",
        "IK warning: target z=0.92 out of reach",
        "Failed demo trace: " + ("x" * 30000),
    ]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tail = evaluator._format_concise_log_tail(log, max_chars=800, strip_demo_trace=True)
    assert "IK warning: target z=0.92 out of reach" in tail
    assert "xxxxx" not in tail
    assert "2 repetitive mesh/DexSim warnings omitted" in tail
    assert "Failed demo trace JSON omitted" in tail


def test_single_boot_independent_eval_preserves_isolation_and_seed_order(
    job: workspace.StagedJob,
    resources: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert workspace.audit_submission(job.output_dir)["passed"]
    launched: list[list[str]] = []

    @contextmanager
    def fake_child(cmd: list[str], log: Path, **kwargs):
        log.touch()
        launched.append(cmd)
        paths = cmd[cmd.index("PYTHONPATH") + 1].split(":")
        assert "/job" not in paths
        assert {"/src", "/src/extensions/src"}.issubset(paths)
        assert cmd[cmd.index("/bundle") - 2] == "--ro-bind"
        assert cmd[cmd.index("/eval_out") - 2] == "--bind"
        assert float(cmd[-1]) == 120.0
        seeds = [int(s) for s in cmd[cmd.index("/bundle/task.yaml") + 1].split(",")]
        eval_root = Path(cmd[cmd.index("/eval_out") - 1])
        rows = []
        for s in seeds:
            s_dir = eval_root / f"seed-{s}"
            s_dir.mkdir(parents=True, exist_ok=True)
            (s_dir / "stock.log").write_text("ok\n", encoding="utf-8")
            fail = s == HIDDEN[0]
            if not fail:
                _record(s_dir, s, start=float(s))
            rows.append({"seed": s, "returncode": int(fail), "wall_s": 1.25})
        (eval_root / "single_boot_results.json").write_text(
            json.dumps({"boot_wall_s": 4.2, "results": rows}), encoding="utf-8"
        )
        rc = 0 if all(r["returncode"] == 0 for r in rows) else 1
        yield SimpleNamespace(returncode=rc, poll=lambda: rc)

    monkeypatch.setattr(evaluator, "child", fake_child)
    result = evaluator.evaluate_independent(
        job.output_dir,
        **resources,
        seeds=(0, *HIDDEN),
        per_seed_timeout_s=120.0,
        single_boot=True,
    )
    assert len(launched) == 1
    assert result["eval_mode"] == "single-boot"
    assert result["boot_wall_s"] == 4.2
    assert not result["all_passed"] and result["passed_count"] == 2
    assert [(r["seed"], r["passed"]) for r in result["results"]] == [
        (0, True),
        (HIDDEN[0], False),
        (HIDDEN[1], True),
    ]
    assert result["diversity"]["distinct_trajectories"] == 2


def test_cached_token_discount_and_staged_budget_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = {
        "totalTokens": 1_005_000,
        "inputTokens": 1_000_000,
        "cachedInputTokens": 950_000,
        "cacheWriteInputTokens": 0,
        "outputTokens": 5_000,
        "reasoningOutputTokens": 500,
    }
    # 50k uncached * 5 + 950k cached * 0.5 + 5k output * 25 = 250k + 475k + 125k = 850k micro-USD ($0.85)
    assert codex.estimate_micro_usd(usage, model="gpt-6.3-astra") == 850_000
    # Undiscounted legacy reference = 1M * 5 + 5k * 25 = 5.125M micro-USD ($5.125)
    assert (
        codex.estimate_micro_usd(
            usage, model="gpt-6.3-astra", discount_cached_input=False
        )
        == 5_125_000
    )
    summary = codex.summarize_token_usage(usage, model="gpt-6.3-astra")
    assert summary["uncached_input_tokens"] == 50_000
    assert summary["cached_input_tokens"] == 950_000
    assert summary["cache_hit_rate"] == 0.95
    assert summary["api_equivalent_micro_usd"] == 850_000
    assert summary["api_equivalent_undiscounted_micro_usd"] == 5_125_000

    assert codex.classify_debug_stage(6, 499_999) == codex.STAGE_FAST_FIX
    assert codex.classify_debug_stage(7, 100_000) == codex.STAGE_DEEP_DIAGNOSIS
    assert codex.classify_debug_stage(2, 600_000) == codex.STAGE_DEEP_DIAGNOSIS
    assert codex.classify_debug_stage(13, 200_000) == codex.STAGE_HARD_ESCALATION
    assert codex.classify_debug_stage(3, 1_600_000) == codex.STAGE_HARD_ESCALATION

    # Verify stop_tokens cutoff works in run_native.
    monkeypatch.setattr(
        codex, "_client", lambda *a, **kw: [sys.executable, "-I", "-S", "-c", _SERVER]
    )
    stats: dict = {}
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="token ceiling"):
        codex.run_native(
            tmp_path,
            ROOT,
            tmp_path,
            Path(sys.executable),
            tmp_path / "dummy.json",
            "test",
            Mock(side_effect=[ValueError("bad"), "ok"]),
            lambda: isolate.check(start, 10, stats),
            stats,
            model="gpt-6.3-astra",
            effort="medium",
            service_tier="fast",
            stop_tokens=150,
            max_sim_calls=1,
        )
    assert stats["token_summary"]["total_tokens"] == 200


def test_scene_geometry_prefers_collision_mesh_and_avoids_unsafe_get_vertices() -> None:
    import numpy as np

    called_get_vertices = False

    def _boom(**_kwargs):
        nonlocal called_get_vertices
        called_get_vertices = True
        raise AssertionError(
            "unsafe get_vertices must not be called when get_mesh exists"
        )

    ent_col = SimpleNamespace(
        get_mesh=lambda kind: (
            (
                np.array([[-0.05, 0.0, -0.04], [0.05, 0.15, 0.04]], dtype=np.float32)
                if kind == "collision"
                else np.empty((0, 3), dtype=np.float32)
            ),
            np.empty((0, 3), dtype=np.int32),
        )
    )
    ent_empty = SimpleNamespace(
        get_mesh=lambda kind: (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
        )
    )
    obj_col = SimpleNamespace(
        is_non_dynamic=False,
        _entities=[ent_col],
        get_vertices=_boom,
        cfg=SimpleNamespace(shape=None),
    )
    obj_empty = SimpleNamespace(
        is_non_dynamic=False,
        _entities=[ent_empty],
        get_vertices=_boom,
        cfg=SimpleNamespace(shape=SimpleNamespace(size=[0.1, 0.2, 0.3])),
    )
    sim = SimpleNamespace(
        get_rigid_object_uid_list=lambda: ["sign", "box"],
        get_rigid_object={"sign": obj_col, "box": obj_empty}.get,
    )
    robot = SimpleNamespace(control_parts={})
    geom = diagnosis._snapshot_scene_geometry(sim, robot)
    assert not called_get_vertices
    assert geom["rigid_objects"]["sign"]["extents_m"] == [0.1, 0.15, 0.08]
    assert geom["rigid_objects"]["box"]["extents_m"] == [0.1, 0.2, 0.3]


def test_resident_candidate_error_keeps_worker_alive_and_caches_diagnose_and_dev_gate(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resident, "available", isolate.available)
    runs = job.output_dir / "runs"
    runs.mkdir()
    for seed in (0, 101, 202):
        _record(runs, seed, start=float(seed))
        (runs / "traj_env0.pt").rename(runs / f"{seed}.pt")

    worker_src = """
import json, sys, shutil
from pathlib import Path
root = Path(sys.argv[1])
def host(path):
    return root / Path(path).relative_to('/runs')
print(json.dumps({'event':'ready'}), flush=True)
calls = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req['op']
    if op == 'shutdown':
        break
    calls += 1
    seed = req['seed']
    if (root / 'bad_rebind').exists():
        print(json.dumps(dict(id=req['id'], ok=False, op=op, phase='rebind',
                              error_type='ValueError', error='invalid timing mode')), flush=True)
        continue
    reply = dict(id=req['id'], ok=True, returncode=0, worker_calls=calls)
    if op == 'stock_run':
        shutil.copyfile(root / f'{seed}.pt', host(req['trajectory_dir']) / 'traj_env0.pt')
        host(req['log_path']).write_text('ok\\n')
    else:
        report = dict(seed=seed, success=True, completed=True, segments=[])
        host(req['out_json_path']).write_text(json.dumps(report))
    print(json.dumps(reply), flush=True)
"""
    with evaluator.SimBridge(
        job,
        **resources,
        use_resident_worker=True,
        per_call_timeout_s=10,
        resident_boot_timeout_s=10,
        resident_cmd_builder=lambda: [
            sys.executable,
            "-I",
            "-S",
            "-c",
            worker_src,
            str(runs),
        ],
    ) as bridge:
        # 1) Candidate rebind ValueError must NOT kill the worker or trigger cold fallback.
        (runs / "bad_rebind").touch()
        out_diag = bridge(["--diagnose"])
        assert "invalid timing mode" in out_diag
        assert bridge.stats["resident_boots"] == 1
        assert bridge.stats.get("resident_fallbacks", 0) == 0
        assert bridge.stats.get("resident_candidate_errors", 0) == 1
        assert not stock.launched
        # Edit YAML slightly so diagnose cache invalidates after clearing bad_rebind.
        (runs / "bad_rebind").unlink()
        integ = job.work_dir / "editable/integration.yaml"
        integ.write_text(integ.read_text() + "\n# valid\n")

        # 2) Identical --diagnose call hits cache (0 extra resident calls).
        out1 = bridge(["--diagnose"])
        calls_after_first = bridge.stats["resident_calls"]
        out2 = bridge(["--diagnose"])
        assert "(diagnose seed=0 cached)" in out2
        assert bridge.stats["resident_calls"] == calls_after_first
        assert bridge.stats["diagnose_cache_hits"] == 1
        assert "(diagnose seed=0 resident)" in out1

        # 3) Passing stock_single on seed=0 is reused by --verify-dev-seeds on identical hashes.
        bridge([])
        calls_before_gate = bridge.stats["resident_calls"]
        bridge(["--verify-dev-seeds"])
        # Only seeds 101 and 202 should invoke the resident worker; seed 0 is reused.
        assert bridge.stats["resident_calls"] == calls_before_gate + 2
        assert bridge.stats["dev_gate_seed_reuses"] == 1
        gate = json.loads((runs / "sim-05/dev_gate.json").read_text())
        assert gate["all_passed"] and gate["results"][0]["reused_from"] == "sim-04"
        assert bridge.stats["resident_boots"] == 1


@pytest.fixture
def inline_asset_selector(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    comp_dir = root / "components"
    scene_dir = root / "scenes/01"
    assets = scene_dir / "assets"
    (assets / "robot/Collision").mkdir(parents=True)
    (assets / "table").mkdir(parents=True)
    comp_dir.mkdir(parents=True)
    (assets / "robot/plan.urdf").write_text("<robot name='r'/>")
    (assets / "robot/Collision/link.obj").write_text("v 0 0 0\n")
    (assets / "table/table.obj").write_text("v 0 0 0\n")
    (assets / "table/table.mtl").write_text("newmtl m\n")

    (comp_dir / "dual.yaml").write_text(
        yaml.safe_dump(
            {
                "embodiment_id": "dual",
                "simulation": {
                    "solver_cfg": {"arm": {"urdf_path": "./assets/robot/plan.urdf"}}
                },
                "variants": {"special": {"simulation": {"uid": "special_robot"}}},
            }
        )
    )
    (comp_dir / "policy.yaml").write_text(
        yaml.safe_dump(
            {
                "policy_id": "p",
                "effect_assurance": "verified",
                "motion": {"velocity_limit": 2.0, "acceleration_limit": 10.0},
            }
        )
    )
    (scene_dir / "program.json").write_text(
        json.dumps(
            {
                "program_id": "s01",
                "program": {
                    "kind": "sequence",
                    "items": [
                        {
                            "kind": "segment",
                            "name": "pick_obj",
                            "steps": {
                                "kind": "invoke",
                                "call": {"kind": "pick", "object": "obj"},
                            },
                        },
                        {
                            "kind": "segment",
                            "name": "park_arm",
                            "steps": {
                                "kind": "invoke",
                                "call": {
                                    "kind": "registered",
                                    "call_id": "simulation.park",
                                },
                            },
                        },
                    ],
                },
            }
        )
    )
    (scene_dir / "integration.yaml").write_text(
        yaml.safe_dump(
            {
                "integration_id": "s01",
                "program_id": "s01",
                "scene_binding": {"rigid_objects": []},
                "profile": {"effect_monitors": {}},
                "runtime_services": {},
            }
        )
    )
    selector = scene_dir / "task.yaml"
    selector.write_text(
        yaml.safe_dump(
            {
                "id": "inline_scene",
                "physics": "default",
                "background": [
                    {
                        "uid": "table",
                        "shape": {
                            "shape_type": "Mesh",
                            "fpath": "./assets/table/table.obj",
                        },
                    }
                ],
                "embodiment": {
                    "component": "../../components/dual.yaml",
                    "variant": "special",
                },
                "task_program": {
                    "program": "program.json",
                    "integration": "integration.yaml",
                    "execution_policy": {
                        "component": "../../components/policy.yaml",
                        "overrides": {
                            "motion": {"velocity_limit": 1.5},
                            "timing": {
                                "by_call": {"simulation.park": {"sample_count": 20}}
                            },
                        },
                    },
                },
            }
        )
    )

    return selector


@pytest.mark.parametrize("shared_root", [True, False])
def test_staging_supports_inline_env_assets_tree_variant_and_program_json(
    tmp_path: Path, inline_asset_selector: Path, shared_root: bool
) -> None:
    root = tmp_path / "repo"
    component_assets = root / "components/assets"
    if shared_root:
        component_assets.symlink_to("../scenes/01/assets")
    else:
        shutil.copytree(inline_asset_selector.parent / "assets", component_assets)
    staged = workspace.stage_workspace(
        inline_asset_selector,
        tmp_path / "out",
        repo_root=root,
        skill_dir=SKILL,
        blind_mask=True,
    )
    assert staged.physics == "default"
    assert staged.program_segment_count == 2
    contract = json.loads(
        (staged.work_dir / "frozen/preflight_contract.json").read_text()
    )
    assert [s["calls"] for s in contract["segments"]] == [
        ["pick"],
        ["simulation.park"],
    ]
    staged_task = yaml.safe_load((staged.work_dir / "task.yaml").read_text())
    assert staged_task["embodiment"]["variant"] == "special"
    assert staged_task["task_program"]["execution_policy"] == {
        "component": "editable/execution_policy.yaml",
        "overrides": {"timing": {"by_call": {"simulation.park": {"sample_count": 20}}}},
    }
    staged_policy = yaml.safe_load(
        (staged.work_dir / "editable/execution_policy.yaml").read_text()
    )
    assert staged_policy["motion"]["velocity_limit"] == 1.5
    assert "timing" not in staged_policy
    overlay_args = evaluator._sim_data_overlay_args(
        tmp_path / "data", tmp_path / "cache", assets_dir=staged.work_dir / "assets"
    )
    assert "/data/assets" in overlay_args
    emb_doc = yaml.safe_load((staged.work_dir / "frozen/embodiment.yaml").read_text())
    assert (
        emb_doc["simulation"]["solver_cfg"]["arm"]["urdf_path"]
        == "./assets/robot/plan.urdf"
    )
    assert (staged.work_dir / "frozen/assets/robot/Collision/link.obj").is_file()
    assert (staged.work_dir / "assets/table/table.mtl").is_file()

    audit = workspace.audit_submission(staged.output_dir)
    assert audit["passed"]
    bundle = Path(audit["eval_bundle"])
    assert (bundle / "assets/table/table.mtl").is_file()
    assert (bundle / "frozen/assets/robot/Collision/link.obj").is_file()


@pytest.mark.parametrize("conflict", ["mesh", "directory_link"])
def test_staging_rejects_ambiguous_component_assets(
    tmp_path: Path, inline_asset_selector: Path, conflict: str
) -> None:
    assets = tmp_path / "repo/components/assets"
    source = inline_asset_selector.parent / "assets/robot"
    if conflict == "mesh":
        shutil.copytree(source, assets / "robot")
        (assets / "robot/Collision/link.obj").write_text("v 1 0 0\n")
    else:
        shutil.copytree(source, assets / "other_robot")
        (assets / "robot").symlink_to("other_robot")

    with pytest.raises(ValueError, match="Conflicting asset.*robot"):
        _stage(inline_asset_selector, tmp_path / "out")


def test_terminal_events_and_compact_diagnosis_replace_generic_wrapper() -> None:
    runtime = {
        "events": [
            {
                "kind": "trajectory_segment_entered",
                "message": "Entered trajectory segment 'approach'.",
            },
            {
                "kind": "held_object_lost",
                "skill_id": "place",
                "message": "Held-object invariant 'source_attached' failed during segment 'approach'.",
            },
            {
                "kind": "session_failed",
                "skill_id": "place",
                "message": "No environment remains eligible for execution.",
            },
        ]
    }
    events = diagnosis.extract_terminal_events(runtime)
    assert len(events) == 1
    assert events[0]["kind"] == "held_object_lost"
    ff = diagnosis.classify_first_failure(
        segments=[
            {
                "name": "place_blue",
                "success": False,
                "outcome_kind": "runtime_failed",
                "runtime_failures": [
                    {
                        "code": "semantic_call_failed",
                        "message": "Execution session failed; inspect its terminal events for the cause.",
                    }
                ],
                "terminal_events": events,
            }
        ]
    )
    assert "source_attached" in ff["reason"]
    assert "inspect its terminal events" not in ff["reason"]

    digest = json.loads(
        diagnosis.format_diagnosis_summary(
            {
                "schema": diagnosis.SCHEMA_VERSION,
                "seed": 0,
                "renderer": "no-render",
                "completed": False,
                "success": False,
                "terminal_reason": "task_incomplete",
                "segments_passed": 1,
                "segments_total": 1,
                "total_steps": 100,
                "wall_s": 2.0,
                "first_failure": ff,
                "final_rigid_poses": {"block_001": [0.1, -0.2, 0.77, 0, 0, 0, 1]},
                "final_acceptance": {
                    "accepted": False,
                    "program_completed": True,
                    "physical_satisfied": False,
                    "conditions": {
                        "ok_rule": {"status": ["satisfied"], "parameters": {"big": 1}},
                        "bad_rule": {"status": ["failed"], "metrics": {"inside": [0]}},
                    },
                },
                "segments": [],
            }
        )
    )
    assert digest["final_rigid_poses"]["block_001"][:2] == [0.1, -0.2]
    assert digest["final_acceptance"]["passed_conditions"] == ["ok_rule"]
    assert "bad_rule" in digest["final_acceptance"]["failed_conditions"]


def test_oversized_inline_probe_rejected_and_cold_parity_catches_resident_divergence(
    job: workspace.StagedJob,
    resources: dict,
    stock: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(resident, "available", isolate.available)
    runs = job.output_dir / "runs"
    runs.mkdir()
    for seed in (0, 101, 202):
        _record(runs, seed, start=float(seed))
        (runs / "traj_env0.pt").rename(runs / f"{seed}.pt")

    # Resident succeeds on all seeds, while cold stock CLI fails on seed 0.
    stock.fail.add(0)
    with evaluator.SimBridge(
        job,
        **resources,
        use_resident_worker=True,
        cold_parity_check=True,
        per_call_timeout_s=10,
        resident_boot_timeout_s=10,
        resident_cmd_builder=lambda: [
            sys.executable,
            "-I",
            "-S",
            "-c",
            _WORKER,
            str(runs),
        ],
    ) as bridge:
        with pytest.raises(ValueError, match="scratch/probe.py"):
            bridge(["-c", "x = 1\n" * 300])
        out = bridge(["--verify-dev-seeds"])
        assert "cold_parity_notice:" in out
        assert bridge.stats["cold_parity_checks"] == 1
        assert bridge.stats["cold_parity_failures"] == 1
        assert bridge.stats["resident_retired_on_parity_mismatch"] is True
        assert bridge.stats["best_dev_gate_score"][0] is False
        assert bridge._resident is None
        with pytest.raises(ValueError, match="retired|disabled"):
            bridge(["--resume-from-segment", "auto"])
        # Once cold stock succeeds on seed 0, dev gate runs cold and passes cleanly.
        stock.fail.clear()
        out_ok = bridge(["--verify-dev-seeds"])
        assert "all_passed=True" in out_ok
        assert bridge.stats["best_dev_gate_score"][0] is True


def test_failed_rule_margin_diagnostics_and_scene_geometry_dedup() -> None:
    # Object sits at x=0.030m relative to identity container frame with local corner at origin;
    # container lower/upper is [-0.025, 0.025] -> exact +5.0 mm violation along X.
    node = SimpleNamespace(
        kind="corner_containment_in_object",
        bindings={
            "pose": "rigid_objects/target2/frame",
            "frame": "rigid_objects/pen_holder/frame",
        },
        params={
            "lower": (-0.025, -0.025, 0.0),
            "upper": (0.025, 0.025, 0.10),
            "corners": ((0.0, 0.0, 0.0),),
            "tolerance": 0.0,
        },
    )
    spec = SimpleNamespace(_nodes=(("geometry_2", node),))
    frame = SimpleNamespace(
        fields={
            "rigid_objects/target2/frame": SimpleNamespace(
                values=torch.tensor([[0.03, 0.0, 0.05, 0.0, 0.0, 0.0, 1.0]])
            ),
            "rigid_objects/pen_holder/frame": SimpleNamespace(
                values=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
            ),
        }
    )
    entry: dict[str, object] = {"status": ["failed"]}
    diagnosis._annotate_failed_rule_margins(spec, frame, entry)
    diag = entry["margin_diagnostics"]["geometry_2"]
    assert diag["bindings"]["pose"] == "rigid_objects/target2/frame"
    assert diag["axis_violation_mm"] == [[5.0, 0.0, 0.0]]

    rep = {
        "schema": diagnosis.SCHEMA_VERSION,
        "seed": 0,
        "renderer": "no-render",
        "completed": True,
        "success": True,
        "terminal_reason": "success",
        "segments_passed": 1,
        "segments_total": 1,
        "total_steps": 10,
        "wall_s": 1.0,
        "first_failure": {"layer": "none", "reason": "all_passed"},
        "scene_geometry": {"rigid_objects": {"box": {"extents_m": [0.1, 0.1, 0.1]}}},
        "segments": [],
    }
    full = json.loads(
        diagnosis.format_diagnosis_summary(rep, include_scene_geometry=True)
    )
    dedup = json.loads(
        diagnosis.format_diagnosis_summary(rep, include_scene_geometry=False)
    )
    assert "scene_geometry" in full
    assert "scene_geometry" not in dedup
