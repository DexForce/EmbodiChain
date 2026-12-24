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

"""Motion workflow dispatch, budget units, run recovery and evaluation routing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.tasks.locomotion.tracking._training import workflow
from embodichain.extensions.tasks.locomotion.tracking._training.loop import (
    run_loop,
    save_weights,
)
from embodichain.learning.rl.train import train_from_config
from embodichain.learning.rl.policy_evaluation import cli as policy_cli
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.utils.utility import load_config

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking"


def _deployment(robot: str) -> str:
    return f"{_ROOT}/motion_tracking/env.{robot}.{'dexuni' if robot == 'h1' else 'newton'}.yaml"


@pytest.mark.parametrize("robot", ["g1", "h1", "rp1"])
@pytest.mark.parametrize(
    ("name", "updates"), [("blinkmimic", 24000), ("xmimic_v2", 18000)]
)
def test_tracking_recipe_budget_and_observability(
    robot: str, name: str, updates: int
) -> None:
    """Every selector uses physical collections and the same snapshot interval."""
    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        validate_recipe,
        deployment,
    )
    from embodichain.learning.dynamics import (
        OnlineModelBasedSchedule,
        OnlineModelBasedScheduleCfg,
    )

    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        compose,
    )

    selector = load_config(f"{_ROOT}/motion_tracking/agents/{name}.yaml")
    selector["trainer"]["gym_config"] = _deployment(robot)
    config = compose(selector, Path.cwd())
    trainer = config["trainer"]
    layout = "packed" if robot == "h1" else "scene"
    validate_recipe(config, layout)
    flow = config["workflow"]
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        deployment_options,
    )

    scene = layout == "scene"
    gym = deployment(config)
    options = deployment_options(gym)
    assert options["state_layout"] == layout
    assert options["reference_displacement"]
    if scene:
        assert options["reference_orientation_history"]
        assert options["full_reference_residual"] and not options["xy_feedback"]
        assert options["randomize_com_once"]
    else:
        assert (
            not flow["evaluate_final"] and "action_dim" not in config["policy"]["cfg"]
        )
    assert flow["collections"] == 60000 and flow["snapshot_every"] == 500
    assert flow["learning_batch"] == 2048
    ratio = flow["updates_per_collect"]
    batch = trainer["num_envs"]
    assert flow["wm_cuda_graph"] and flow["mimic_cuda_graph"]
    assert (
        flow["policy_first"]
        == flow["zero_critic_output"]
        == flow["group_by_policy_update"]
        == (not scene)
    )
    assert flow["mimic"]["name"] == name
    assert batch == 4096 and flow["prefill_steps"] == 64
    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=flow.get("warmup_updates", 0),
            updates_per_collect=ratio,
            model_updates_per_cycle=flow["wm_batches"],
        )
    )
    for _ in range(500):
        schedule.step(lambda: batch, dict, dict)
    assert schedule.policy_updates * 120 == updates
    assert schedule.model_updates == 5 * schedule.policy_updates
    optimizer = config["algorithm"]["cfg"]["optimizer"]
    optimizer["name"] = "sgd"
    with pytest.raises(ValueError, match="Adam"):
        validate_recipe(config, layout)
    optimizer["name"] = "adam"
    flow["mimic"]["name"] = "blinkmimic" if name == "xmimic_v2" else "xmimic_v2"
    with pytest.raises(ValueError, match="tracking preset"):
        validate_recipe(config, layout)


@pytest.mark.parametrize(
    ("robot", "batch", "default_clip"), [("g1", 2048, 0.0), ("h1", 128, 0.1)]
)
def test_effective_rollout_config(
    robot: str, batch: int, default_clip: float, tmp_path: Path
) -> None:
    """A YAML-only override must reach the actual APG configuration and saved recipe."""
    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        compose,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        trainer_config,
    )

    selector = load_config(f"{_ROOT}/motion_tracking/agents/blinkmimic.yaml")
    selector["trainer"]["gym_config"] = _deployment(robot)
    selector["trainer"]["num_envs"] = 128
    for clip in (None, 0.25, 0.0, -1.0):
        if clip is not None:
            selector["workflow"]["action_adjoint_max_norm"] = clip
        config = compose(selector, tmp_path)
        args = dict(
            updates=None, num_envs=None, eval_cap=None, resume=None, wm_checkpoint=None
        )
        if clip == -1.0:
            with pytest.raises(ValueError, match="action_adjoint_max_norm"):
                workflow._prepare(config, **args)
            continue
        _, gym = workflow._prepare(config, **args)
        assert gym["num_envs"] == 128
        assert config["workflow"]["learning_batch"] == batch
        cfg = trainer_config(config["workflow"])
        assert cfg.action_adjoint_max_norm == (default_clip if clip is None else clip)


def test_override_preserves_explicit_deployment_and_learner_settings(tmp_path) -> None:
    """A custom deployment and nested learner overrides must retain their settings."""
    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        compose,
    )

    gym = load_config(f"{_ROOT}/motion_tracking/env.g1.newton.yaml")
    gym["env"]["extensions"]["motion_tracking"].update(
        clips=["stand"], reference_displacement=False, xy_feedback=True
    )
    (tmp_path / "custom.json").write_text(json.dumps(gym))
    selector = dict(
        trainer=dict(gym_config="custom.json", num_envs=16),
        workflow=dict(preset="blinkmimic", learning_batch=8, seed=7),
        policy=dict(cfg=dict(latent_dim=16)),
        algorithm=dict(cfg=dict(optimizer=dict(learning_rate=0.0005))),
    )
    config = compose(selector, tmp_path)
    flow = config["workflow"]
    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        deployment,
    )

    options = deployment(config)["env"]["extensions"]["motion_tracking"]
    assert options["clips"] == ["stand"] and flow["seed"] == 7
    assert Path(config["trainer"]["gym_config"]) == tmp_path / "custom.json"
    assert options["xy_feedback"] and not options["reference_displacement"]
    assert config["trainer"]["num_envs"] == 16 and flow["learning_batch"] == 8
    assert config["policy"]["cfg"]["latent_dim"] == 16
    optimizer = config["algorithm"]["cfg"]["optimizer"]
    assert optimizer["kwargs"]["fused"] and optimizer["learning_rate"] == 0.0005
    # Grouping changes target validity even with the same physical scene.
    args = dict(
        updates=None,
        num_envs=None,
        eval_cap=None,
        resume=None,
        wm_checkpoint=None,
        collections=1,
    )
    assert workflow._prepare(config, **args)[0] == 1
    flow["group_by_policy_update"] = True
    with pytest.raises(ValueError, match="ending on a policy update"):
        workflow._prepare(config, **args)
    selector["workflow"]["num_envs"] = 4
    with pytest.raises(ValueError, match="num_envs"):
        compose(selector, tmp_path)
    del selector["workflow"]["num_envs"]
    selector["policy"]["cfg"]["latent_dims"] = 12
    with pytest.raises(ValueError, match="latent_dims"):
        compose(selector, tmp_path)


def test_h1_mirror_without_randomization_context() -> None:
    """Check calibrated H1 left/right axes, midline joints and a zero-width context."""
    from embodichain.extensions.robots.dexforce.h1 import _tracking as profile
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )

    from embodichain.extensions.robots._motion import load_tracking_profile

    mirror = Mirror(
        load_tracking_profile("dexforce/h1").reflection(), torch.device("cpu")
    )
    rest = torch.tensor(profile.REST)
    torch.testing.assert_close(mirror.joints(rest), rest)
    scales = torch.tensor(profile.SCALES)
    torch.testing.assert_close(scales[mirror.index], scales)
    q = torch.arange(1.0, 32.0).reshape(1, 1, 31)
    state = torch.cat((torch.ones(1, 1, 18), q, 2 * q), -1)
    data = dict(
        state=state,
        next_state=state.clone(),
        action=q.clone(),
        context=torch.empty(1, 1, 0),
    )
    mirror.augment(data, 1)
    for dst, src, sign in [
        ("head_z_joint", "head_z_joint", -1),
        ("l_hip_x_joint", "r_hip_x_joint", -1),
        ("r_knee_y_joint", "l_knee_y_joint", 1),
    ]:
        i, j = profile.JOINTS.index(dst), profile.JOINTS.index(src)
        assert data["action"][0, 0, i] == sign * q[0, 0, j]
        assert data["next_state"][0, 0, 49 + i] == sign * 2 * q[0, 0, j]
    mirror.augment(data, 1)
    torch.testing.assert_close(data["action"], q)
    torch.testing.assert_close(data["state"][..., 18:49], q)


@pytest.mark.parametrize(
    ("robot", "recipe", "expected"),
    [
        ("g1", "model_based", 5),
        ("h1", "model_based_full", 5),
        ("g1", "xmimic_v2", 7),
        ("h1", "xmimic_v2", 7),
    ],
)
def test_cli_preserves_policy_update_target_and_workflow(
    tmp_path, monkeypatch, robot, recipe, expected
):
    """Both layouts stop at two updates, regardless of the collection ratio."""
    shared = recipe == "xmimic_v2"
    agent = recipe if shared else f"{recipe}.{robot}"
    cfg = f"{_ROOT}/motion_tracking/agents/{agent}.yaml"
    dest = tmp_path / "run"
    if shared:
        with pytest.raises(ValueError, match="--gym-config"):
            train_from_config(cfg, output=dest)
    else:
        with pytest.raises(ValueError, match="--gym-config"):
            train_from_config(cfg, output=dest, gym_config=_deployment("rp1"))
    cap = 32
    if recipe == "model_based_full":
        saved = load_config(cfg)
        saved["workflow"]["eval_cap"] = cap
        cfg = tmp_path / "saved.json"
        cfg.write_text(json.dumps(saved))
        cap = None
    from embodichain.extensions.tasks.locomotion.tracking._training import session

    class Session:
        def __init__(self, config, gym, folder, *, resume):
            assert resume is None and folder == dest
            assert config["trainer"]["num_envs"] == 8
            assert config["workflow"]["learning_batch"] == gym["num_envs"] == 8

        def run(self, *, cap, target):
            return dict(cap=cap, target=target, method="rwm")

        def close(self):
            pass

    monkeypatch.setattr(session, "MotionTraining", Session)
    assert train_from_config(
        cfg,
        output=dest,
        updates=2,
        num_envs=8,
        eval_cap=cap,
        gym_config=_deployment(robot) if shared else None,
    ) == dict(cap=32, target=expected, method="rwm")


def test_invalid_motion_budget_fails_before_allocation(tmp_path):
    run = tmp_path / "not-created"
    with pytest.raises(ValueError, match="budget"):
        train_from_config(
            f"{_ROOT}/motion_tracking/agents/model_based.g1.yaml",
            updates=81,
            output=run,
        )
    with pytest.raises(ValueError, match="--wm-checkpoint"):
        train_from_config(
            f"{_ROOT}/motion_tracking/agents/model_based_fixed_wm.g1.yaml", output=run
        )
    assert not run.exists()


class _Session:
    """Two-step run with a deliberately weaker second policy."""

    method = "rwm"

    def __init__(self):
        self.index = 0
        self.trainer = SimpleNamespace(num_updates=0)
        self.training_s = 0.0
        self.best = None

    def update(self):
        self.index += 1
        self.trainer.num_updates += 1
        return dict(
            physical_steps=8 * self.index,
            imagined_steps=16 * self.index,
            wm_updates=2 * self.index,
        )

    def record_step(self, record, stream, *, final):
        print(json.dumps(record), file=stream, flush=True)

    def evaluate(self, label, cap):
        return dict(metrics=dict(complete=1, coverage=1.0, reward=1 / self.index))

    def snapshot(self):
        return dict(num_updates=self.index)

    def checkpoint(self, path):
        save_weights(path, dict(**self.snapshot(), trainer={}, best=self.best))


def test_run_manifest_resume_and_policy_evaluation(tmp_path, monkeypatch):
    session = _Session()
    config = load_config(f"{_ROOT}/motion_tracking/agents/model_based_full.h1.yaml")

    def grow(target):
        return run_loop(
            session,
            tmp_path,
            config,
            target=target,
            save_every=1,
            eval_every=0,
            evaluate_final=True,
            cap=None,
        )

    grow(1)
    log = tmp_path / "metrics.jsonl"
    with log.open("a") as stream:
        print(json.dumps(dict(iteration=2, update=999)), file=stream)
    summary = grow(2)
    assert [json.loads(line)["update"] for line in log.read_text().splitlines()] == [
        1,
        2,
    ]
    assert summary["physical_steps"] == 16 and summary["wm_updates"] == 4
    manifest = RunManifest.load(tmp_path)
    latest = manifest.select_checkpoint("latest")[1]
    best = manifest.select_checkpoint("best")[1]
    restored = torch.load(latest, weights_only=True)
    assert restored["num_updates"] == 2
    assert restored["best"] == (1, 1.0, 1.0)
    assert torch.load(best, weights_only=True)["num_updates"] == 1

    def score(recipe, checkpoint, output, args, *, pretrained):
        assert pretrained is None
        assert recipe == config and checkpoint == best and args.control_steps == 20
        return output / "evaluation.json"

    monkeypatch.setattr(workflow, "evaluate_checkpoint", score)
    args = policy_cli.parse_args(
        [str(tmp_path), "--checkpoint", "best", "--control-steps", "20"]
    )
    assert policy_cli.run(args) == tmp_path / "evaluations/evaluation.json"


def test_final_evaluation_failure_preserves_training_boundary(tmp_path, monkeypatch):
    session = _Session()
    config = load_config(f"{_ROOT}/motion_tracking/agents/model_based.g1.yaml")

    def fail(label, cap):
        manifest = RunManifest.load(tmp_path)
        latest = torch.load(manifest.checkpoints["latest"], weights_only=True)
        assert latest["num_updates"] == 2 and "trainer" in latest
        assert manifest.checkpoints["best"] is None
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(session, "evaluate", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        run_loop(
            session,
            tmp_path,
            config,
            target=2,
            save_every=0,
            eval_every=0,
            evaluate_final=True,
            cap=None,
        )
    assert session.best is None and not (tmp_path / "best.pt").exists()


@pytest.mark.parametrize("tail", ['{"iteration": 2', ""])
def test_resume_repairs_metrics_before_prefill(tmp_path, tail):
    session = _Session()
    session.update()
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        '{"iteration": 1, "phase": "online"}' + ("\n" + tail if tail else "")
    )

    def prefill():
        with metrics.open("a") as stream:
            print(json.dumps(dict(phase="prefill", iteration=1)), file=stream)

    run_loop(
        session,
        tmp_path,
        {},
        target=2,
        save_every=0,
        eval_every=0,
        evaluate_final=False,
        cap=None,
        prepare_online=prefill,
    )
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [(r["phase"], r["iteration"]) for r in rows] == [
        ("online", 1),
        ("prefill", 1),
        ("online", 2),
    ]


def test_pretrained_h1_headless_control_steps(tmp_path, monkeypatch):
    """Dispatch a downloaded H1 run with a step cap and retain its Hub identity."""
    from embodichain.data.assets import policy_assets
    from embodichain.extensions.tasks.locomotion.tracking._training.backends import (
        packed as packed_runtime,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.evaluation import (
        packed as packed_evaluation,
        rollout,
        runner,
    )
    from embodichain.policy_registry import get_policy_spec
    from embodichain.learning.rl.policy_evaluation.manifest import write_run_manifest

    model_id = "dexforce-h1-motion-rwm-dexuni"
    source = dict(
        model_id=model_id, revision="a" * 40, repo_id="DexForceAI/embodichain_model"
    )
    run = tmp_path / "bundle"
    run.mkdir()
    checkpoint = run / "checkpoint.pt"
    recipe = load_config(f"{_ROOT}/motion_tracking/agents/model_based_full.h1.yaml")
    # The registered export supplies only the actor and critic. The catalog owns
    # the deployment and the physical calibration used to interpret these weights.
    torch.save({"policy": {}}, checkpoint)
    physics = get_policy_spec(model_id).provider_config["motion_inference"]["physics"]
    monkeypatch.setattr(packed_runtime, "identity", lambda env: {"physics": physics})
    train = run / "train.json"
    train.write_text(json.dumps(recipe))
    write_run_manifest(run, train_config=train, latest_checkpoint=checkpoint)

    def download(name, *, cache_dir, revision):
        assert name == model_id and cache_dir == str(tmp_path)
        return run, source

    monkeypatch.setattr(policy_assets, "download_pretrained_policy", download)

    def make_env(gym, seed, *, evaluation):
        options = gym["env"]["extensions"]["motion_tracking"]
        assert evaluation and options["state_layout"] == "packed"
        assert not options["reference_displacement"]
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(packed_runtime, "make_env", make_env)
    monkeypatch.setattr(
        rollout, "load_policy", lambda env, weights: SimpleNamespace(actor=weights)
    )
    monkeypatch.setattr(
        packed_evaluation,
        "evaluate",
        lambda env, actor, *, cap, record: dict(cap=cap, identity={"physics": physics}),
    )
    args = policy_cli.parse_args(
        [
            "--pretrained",
            model_id,
            "--cache-dir",
            str(tmp_path),
            "--control-steps",
            "250",
            "--output",
            str(tmp_path / "report"),
        ]
    )
    result = json.loads(policy_cli.run(args).read_text())
    assert result["pretrained"] == source
    assert result["cap"] == 251 and not result["full_horizon"]
    assert result["reference_policy"] == model_id
    monkeypatch.setattr(
        packed_runtime, "identity", lambda env: {"physics": "different"}
    )
    with pytest.raises(ValueError, match="physics differ"):
        policy_cli.run(args)
    with pytest.raises(ValueError, match="self-contained"):
        runner.evaluate(checkpoint, tmp_path / "invalid.json")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("context_dim", [0, 3])
def test_world_graph_gradients_and_restore(context_dim: int) -> None:
    """Exercise H1's empty context and G1's weighted, contextual loss across replay."""
    from copy import deepcopy

    from embodichain.extensions.models.dynamics.rwm import (
        KinematicWorldModel,
        KinematicWorldModelCfg,
        RobotWorldModelObjective,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        _GraphWorldLearner,
    )
    from embodichain.learning.sl import SupervisedBatch, SupervisedLearner

    torch.manual_seed(7)
    fixture = Path(__file__).parents[1] / "fixtures/kinematics/seven_dof.urdf"
    model = KinematicWorldModel(
        fixture.read_text(),
        KinematicWorldModelCfg(
            joint_names=tuple(f"j{i}" for i in range(7)),
            resting_position=(0.0,) * 7,
            action_dim=7,
            context_dim=context_dim,
            hidden_dims=(32,),
        ),
    ).cuda()
    weights = (1.0,) * 12 + (2.0,) * 14 if context_dim else ()
    objective = RobotWorldModelObjective(
        None, temporal_reduction="sum", error_weights=weights
    )
    reference = deepcopy(model)
    eager = SupervisedLearner(
        reference, objective, torch.optim.Adam(reference.parameters())
    )
    graph = _GraphWorldLearner(model, objective, torch.optim.Adam(model.parameters()))
    state = torch.zeros(16, model.state_dim, device="cuda")
    state[:, 3:12] = torch.eye(3, device="cuda").flatten()
    for step in range(8):
        if step in (3, 7):
            # Simulate a compiled policy recording between model replays.
            assert graph._graph.is_captured
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
        if step == 4:
            # The checkpoint contains optimizer moments and normalizers, never graph storage.
            assert graph._graph.is_captured
            saved = deepcopy(eager.state_dict())
            graph.load_state_dict(saved)
            assert graph._graph is None
        actions = torch.randn(16, 3, 7, device="cuda")
        context = torch.randn(16, 3, context_dim, device="cuda")
        target = state[:, None].repeat(1, 3, 1)
        target[:, :, 12:] = torch.randn_like(target[:, :, 12:]) * 0.02
        batch = SupervisedBatch(
            dict(initial_state=state, actions=actions, contexts=context),
            target,
            {"valid": torch.ones(16, 3, device="cuda", dtype=torch.bool)},
        )
        for net in (reference, model):
            net.update_normalization(state, actions[:, 0], target[:, 0], context[:, 0])
        expected = eager.update(batch)
        actual = graph.update(batch)
        assert actual == pytest.approx(expected, rel=2e-4, abs=1e-5)
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-5, rtol=3e-4)
            torch.testing.assert_close(p, q)
    assert graph._graph.is_captured


@pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="Requires project Torch >=2.10"
)
def test_hidden_muon_matches_native_optimizers_across_resume() -> None:
    from copy import deepcopy
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.optimizers import (
        HiddenMuon,
    )

    net = torch.nn.Sequential(
        torch.nn.Linear(4, 6), torch.nn.Linear(6, 6), torch.nn.Linear(6, 2)
    )
    expected = deepcopy(net)
    mu = torch.optim.Muon(
        [expected[1].weight], lr=0.001, weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
    )
    adam = torch.optim.Adam(
        [p for p in expected.parameters() if p is not expected[1].weight],
        lr=0.001,
        betas=(0.9, 0.95),
        eps=1e-4,
        weight_decay=0.015,
        fused=False,
    )
    opt = HiddenMuon(
        [net],
        torch.optim.Adam(
            net.parameters(),
            lr=0.001,
            betas=(0.9, 0.95),
            eps=1e-4,
            weight_decay=0.015,
            fused=False,
        ),
    )
    assert opt.param_groups[1]["fused"] is False
    for _ in range(2):
        x = torch.randn(3, 4)
        for model in (net, expected):
            model.zero_grad()
            model(x).square().sum().backward()
        mu.step()
        adam.step()
        opt.step()
        for a, b in zip(net.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(a, b)
        state = deepcopy(opt.state_dict())
        opt = HiddenMuon([net], torch.optim.Adam(net.parameters(), lr=0.01))
        opt.load_state_dict(state)


def test_mirror_keeps_measurement_and_target_in_one_frame() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )

    mirror = Mirror(([1, 0], [-1.0, -1.0]), torch.device("cpu"))
    state = torch.randn(2, 3, 22)
    context = torch.randn(2, 3, 6)
    windows = dict(
        state=state.clone(),
        next_state=state.clone(),
        context=context.clone(),
        action=state[..., 18:20].clone(),
    )
    mirror.augment(windows, 1)
    torch.testing.assert_close(windows["state"][0, :, 1], -state[0, :, 1])
    torch.testing.assert_close(windows["next_state"][0, :, 15], -state[0, :, 15])
    torch.testing.assert_close(windows["action"][0], -state[0, :, 18:20].flip(-1))
    torch.testing.assert_close(windows["context"][0, :, -2], -context[0, :, -2])
    torch.testing.assert_close(windows["state"][1], state[1])
    mirror.augment(windows, 1)
    torch.testing.assert_close(windows["context"], context)
    torch.testing.assert_close(windows["state"], state)


def test_actor_commutes_with_mirror_after_optimizer_update() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        TiedActor,
        Mirror,
    )
    from embodichain.extensions.models.policy.motion_tracking import (
        MotionTrackingPolicy,
        MotionTrackingPolicyCfg,
    )

    actor = MotionTrackingPolicy(
        MotionTrackingPolicyCfg(
            history_dim=36,
            critic_dim=74,
            goal_dim=38,
            action_dim=2,
            latent_dim=4,
            encoder_hidden=(8,),
            decoder_hidden=(8,),
        )
    ).actor
    mirror = Mirror(([1, 0], [-1.0, -1.0]), torch.device("cpu"))
    task = SimpleNamespace(
        reference_orientation_history=True,
        xy_feedback=False,
        cfg=SimpleNamespace(history_steps=2, future_offsets=(1, 2)),
    )
    task.reference_weight = torch.tensor([0.0, 1.0])
    with pytest.raises(ValueError, match="control modes"):
        TiedActor(actor, mirror, task)
    task.reference_weight.zero_()
    tied = TiedActor(actor, mirror, task)
    sample = torch.randn(4, 74)
    history, goal = sample.split((36, 38), -1)
    actor.obs_norm.update(history)
    actor.goal_norm.update(goal)
    tied.normalize(actor)
    opt = torch.optim.Adam(actor.parameters(), lr=0.01)
    actor(sample).sum().backward()
    tied.project(gradients=True)
    opt.step()
    tied.project()

    def reflect(x, m):
        return x[:, m[0]] * m[1]

    flipped = torch.cat((reflect(history, tied.history), reflect(goal, tied.goal)), -1)
    torch.testing.assert_close(
        actor(flipped), -actor(sample).flip(-1), atol=1e-6, rtol=1e-5
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not hasattr(torch.optim, "Muon"),
    reason="Requires CUDA and Muon",
)
def test_hidden_muon_graph_preserves_projection_hooks() -> None:
    """The accelerated second update and later replays must retain both projections."""
    from copy import deepcopy
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.optimizers import (
        HiddenMuon,
        install,
    )

    net = torch.nn.Sequential(
        torch.nn.Linear(8, 16), torch.nn.Linear(16, 16), torch.nn.Linear(16, 4)
    ).cuda()
    reference = deepcopy(net)
    opt = HiddenMuon(
        [net],
        torch.optim.Adam(net.parameters(), lr=0.001, betas=(0.9, 0.95), fused=True),
    )
    eager = HiddenMuon(
        [reference],
        torch.optim.Adam(
            reference.parameters(), lr=0.001, betas=(0.9, 0.95), fused=True
        ),
    )
    calls = []

    def before(*args: object) -> None:
        calls.append("pre")
        net[1].weight.grad[0].zero_()

    def after(*args: object) -> None:
        calls.append("post")
        net[2].bias.detach()[0].zero_()

    opt.register_step_pre_hook(before)
    opt.register_step_post_hook(after)
    install(opt)
    for i in range(8):
        if i == 5:
            opt.load_state_dict(deepcopy(opt.state_dict()))
        for p, q in zip(net.parameters(), reference.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        reference[1].weight.grad[0].zero_()
        eager.step()
        reference[2].bias.detach()[0].zero_()
        opt.step()
        assert calls == ["pre", "post"] * (i + 1)
        for p, q in zip(net.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("fraction", "h1"), [(0.0, False), (0.25, False), (0.0, True), (0.25, True)]
)
def test_mimic_windows_keep_replay_order_and_generator(
    fraction: float, h1: bool
) -> None:
    """Match the native sampler across ring wrap, rejected starts and graph reuse."""
    from embodichain.extensions.models.dynamics.rwm.replay import TransitionReplay
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.sampling import (
        WindowGraph,
    )

    device = torch.device("cuda:0")
    fields = {"frame": (None, torch.long)}
    if not h1:
        fields["usable"] = (None, torch.bool)
    replay = TransitionReplay(
        16,
        4,
        22,
        2,
        device=device,
        context_dim=0 if h1 else 6,
        seed=39,
        extra_fields=fields,
    )
    mirror = Mirror(([1, 0], [-1.0, -1.0]), device)
    priority = torch.arange(64, device=device) % 3 == 0 if fraction else None
    graph = WindowGraph(
        replay,
        32,
        3,
        priority=priority,
        mirror=mirror,
        hard=round(32 * fraction),
        flip=16,
        consecutive_frames=h1,
    )
    envs = torch.arange(4, device=device)
    for step in range(24):
        state = (envs.float() + 4 * step)[:, None].expand(-1, 22).clone()
        extras = {"frame": envs + step}
        if h1:
            if step == 13:
                extras["frame"][1] += 2
        else:
            extras["usable"] = (envs != 1) | (step != 13)
        replay.append(
            state,
            state[:, :2],
            state + 4,
            context=state[:, :0] if h1 else state[:, :6],
            terminated=(envs == 0) & (step == 14),
            extras=extras,
        )
        if step < 16:
            continue
        seed = replay.generator.get_state()
        expected = replay.sample_complete_windows(
            32,
            3,
            preferred_frames=priority,
            preferred_count=round(32 * fraction),
            consecutive_frames=h1,
        )
        mirror.augment(expected, 16)
        after = replay.generator.get_state()
        replay.generator.set_state(seed)
        actual = graph(32, 3)
        assert torch.equal(replay.generator.get_state(), after)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert graph.filter.is_captured and graph.fetch.is_captured


def test_evaluation_uses_averaged_actor_and_buffers_only_after_update(
    monkeypatch,
) -> None:
    """An evaluation snapshot must leave the live actor and critic intact."""
    from embodichain.extensions.tasks.locomotion.tracking._training.evaluation import (
        packed as packed_evaluation,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        MotionTraining,
    )

    policy = torch.nn.Module()
    policy.actor = torch.nn.Linear(2, 1)
    policy.actor.register_buffer("scale", torch.tensor([3.0]))
    policy.critic = torch.nn.Linear(2, 1)
    ema = torch.optim.swa_utils.AveragedModel(policy.actor, use_buffers=True)
    world = object.__new__(MotionTraining)
    from embodichain.extensions.tasks.locomotion.tracking._training.backends.packed import (
        PackedBackend,
    )

    world.backend = object.__new__(PackedBackend)
    world.backend.env = None
    world.output = Path(".")
    world.schedule = SimpleNamespace(iterations=0)
    world.phase_times = {"evaluation": 0.0}
    world.record = lambda *_: None
    monkeypatch.setattr(
        packed_evaluation,
        "evaluate",
        lambda env, actor, *, cap: {"actor": actor, "metrics": {}},
    )
    world.policy = policy
    world.trainer = SimpleNamespace(num_updates=0)
    world.learning = SimpleNamespace(ema=ema)
    with torch.no_grad():
        policy.actor.weight.add_(1.0)
        policy.actor.scale.add_(2.0)
    live = {k: t.clone() for k, t in policy.state_dict().items()}
    assert world.evaluate("start")["actor"] is policy.actor
    torch.testing.assert_close(world.evaluation_weights(), live)
    world.trainer.num_updates = 1
    assert world.evaluate("update")["actor"] is ema.module
    snapshot = world.evaluation_weights()
    torch.testing.assert_close(snapshot["actor.weight"], ema.module.weight)
    torch.testing.assert_close(snapshot["actor.scale"], ema.module.scale)
    torch.testing.assert_close(snapshot["critic.weight"], live["critic.weight"])
    torch.testing.assert_close(policy.state_dict(), live)


def test_tracking_profile_without_joint_naming_conventions(tmp_path, monkeypatch):
    """Bind an asymmetric three-axis test rig without changing the trainer."""
    from embodichain.extensions.robots import _motion
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )
    from embodichain.extensions.tasks.locomotion.tracking._packed import _state

    folder = tmp_path / "vendor" / "test_rig"
    folder.mkdir(parents=True)
    (folder / "tracking.yaml").write_text(
        "robot: Rig\nroot: base\ntorso: trunk\ntracked_links: [base, tip]\n"
        "joint_names: [a, mid, b]\nrest: [0, 0, 0]\nscale: [1, 2, 1]\n"
        "drives: {stiffness: {a: 2, mid: 3, b: 2}}\n"
        "mirror_pairs: [[a,b]]\nnegated_joints: [a,b]\nabsolute_joints: [mid]\n"
    )
    monkeypatch.setattr(_motion, "files", lambda _: tmp_path)
    profile = _motion.load_tracking_profile("vendor/test_rig")
    from embodichain.extensions.tasks.locomotion.tracking._packed import prepare_packed

    with pytest.raises(ValueError, match="armature.*damping"):
        with prepare_packed(SimpleNamespace(), profile):
            pytest.fail("Missing drives must fail before scene construction")
    mirror = Mirror(profile.reflection(), torch.device("cpu"))
    x = torch.arange(19, dtype=torch.float32)
    state = _state(x)
    assert state["q"].tolist() == [7, 8, 9]
    assert state["qd"].tolist() == [16, 17, 18]
    assert mirror.joints(state["q"]).tolist() == [-9, 8, -7]
    assert profile.reference_weights(False) == [1.0, 0.0, 1.0]
    assert profile.reference_weights(True) == [1.0, 1.0, 1.0]
    for field in ("rest", "scale"):
        original = getattr(profile, field)
        setattr(profile, field, (0.5, *original[1:]))
        with pytest.raises(ValueError, match="symmetric"):
            profile.reflection()
        setattr(profile, field, original)
    profile.negated_joints = ["b"]
    with pytest.raises(ValueError, match="involution"):
        profile.reflection()
    profile.mirror_pairs.append(["mid", "b"])
    with pytest.raises(ValueError, match="disjoint"):
        profile.reflection()


@pytest.mark.parametrize("full_residual", [False, True])
def test_mixed_joint_controls_match_scene(full_residual: bool) -> None:
    """Use the same mixed targets in physics and imagination without changing reference goals."""
    from embodichain.extensions.tasks.locomotion.tracking._packed import (
        PackedState,
    )
    from embodichain.extensions.tasks.locomotion.tracking._task import (
        MotionTrackingTask,
    )

    env = object.__new__(PackedState)
    env.options = SimpleNamespace(full_reference_residual=full_residual)
    env.profile = SimpleNamespace(absolute_joints=("mid",))
    env.nq = 9
    env.rest = torch.tensor([0.1, -0.2])
    env.scale = torch.tensor([0.5, 0.25])
    env.task = SimpleNamespace(
        resting_position=env.rest,
        action_scale=env.scale,
        reference_weight=torch.tensor([1.0, float(full_residual)]),
    )
    env.reference = torch.zeros((2, 17))
    env.reference[1, 7:9] = torch.tensor([0.8, 1.2])
    env.hi = torch.tensor([1, 1])
    env._control_q = env._control_references()
    env._physics = lambda _, target: target
    frame = torch.tensor([0, 1])
    action = torch.tensor([[0.0, 0.0], [0.25, -0.5]])
    reference = torch.tensor([[0.8, 1.2], [0.8, 1.2]])
    control, goal = MotionTrackingTask.control(
        env.task, action, reference, torch.zeros_like(action)
    )
    torch.testing.assert_close(env.advance(env.reference, frame, action), goal)
    torch.testing.assert_close(env.model_control(frame, action), control)
    torch.testing.assert_close(env.reference[1, 7:9], reference[1])


@pytest.mark.parametrize("poll", [1, 64])
def test_rollout_cannot_restart_a_terminal_clip(poll):
    """Exercise asynchronous endings, padded rows and an early diagnostic limit."""
    from embodichain.extensions.tasks.locomotion.tracking._training.evaluation.rollout import (
        rollout,
    )

    steps = torch.zeros(3, dtype=torch.long)

    def transition(index, action, active):
        assert torch.equal(action, steps)
        steps.add_(active)
        return torch.tensor([index != 1, True, True])

    active = rollout(
        lambda obs: obs,
        steps.clone,
        transition,
        torch.tensor([True, True, False]),
        3,
        check_every=poll,
    )
    assert active.tolist() == [False, True, False]
    assert steps.tolist() == [1, 3, 0]


def test_grouped_collection_resume_detects_missing_update(tmp_path):
    """Fractional rates produce irregular row lengths, but the log must be contiguous."""
    from embodichain.extensions.tasks.locomotion.tracking._training.loop import (
        _trim_metrics,
    )

    path = tmp_path / "metrics.jsonl"
    rows = [
        dict(phase="online", iteration=i, collections_this_step=count)
        for i, count in [(4, 4), (7, 3), (10, 3), (14, 4)]
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    _trim_metrics(path, 10)
    assert [json.loads(s) for s in path.read_text().splitlines()] == rows[:3]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows[::2]))
    with pytest.raises(ValueError, match="iteration prefix"):
        _trim_metrics(path, 10)
