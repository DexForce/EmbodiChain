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

from embodichain.extensions.tasks.locomotion.tracking._storage.identity import (
    canonical_recipe,
)
from embodichain.extensions.tasks.locomotion.tracking import workflow
from embodichain.extensions.tasks.locomotion.tracking._training.loop import (
    run_loop,
)
from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
    save_weights,
)
from embodichain.learning.rl.train import train_from_config
from embodichain.learning.rl.policy_evaluation import cli as policy_cli
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.utils.utility import load_config

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking"


def _deployment(robot: str) -> str:
    return f"{_ROOT}/motion_tracking/env.{robot}.mujoco_warp.yaml"


@pytest.mark.parametrize("robot", ["g1", "h1", "rp1"])
@pytest.mark.parametrize(
    ("name", "updates"), [("blinkmimic", 6500), ("xmimic_v2", 18000)]
)
def test_tracking_recipe_budget_and_observability(
    robot: str, name: str, updates: int
) -> None:
    """Every selector uses physical collections and the same snapshot interval."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        validate_recipe,
        deployment,
    )
    from embodichain.learning.dynamics import (
        OnlineModelBasedSchedule,
        OnlineModelBasedScheduleCfg,
    )

    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
    )

    selector = load_config(f"{_ROOT}/motion_tracking/agents/{name}.yaml")
    selector["trainer"]["gym_config"] = _deployment(robot)
    config = compose(selector, Path.cwd())
    trainer = config["trainer"]
    validate_recipe(config, deployment(config).gym)
    flow = config["workflow"]
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        deployment_options,
    )

    options = deployment_options(deployment(config).gym)
    assert options["reference_orientation_history"]
    assert options["full_reference_residual"] and not options["xy_feedback"]
    assert options["randomize_com_once"]
    assert not flow["evaluate_final"] and "action_dim" not in config["policy"]["cfg"]
    blink = name == "blinkmimic"
    assert flow["collections"] == (16250 if blink else 60000)
    assert flow["snapshot_every"] == 500
    assert flow["learning_batch"] == 2048
    ratio = flow["updates_per_collect"]
    batch = trainer["num_envs"]
    assert all(
        flow["execution"][key + "_cuda_graph"] for key in ("fit", "replay", "optimizer")
    )
    assert flow["source_preset"] == name
    method = flow["method"]
    assert method["world_model"]["kind"] == "structured"
    assert method["world_model"]["optimizer"]["kwargs"]["betas"] == [
        0.9,
        0.999 if blink else 0.95,
    ]
    assert method["lr_schedule"]["counter"] == "policy_updates"
    assert method["symmetry"]["tie_actor"] == (name == "xmimic_v2")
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
    assert schedule.policy_updates * flow["collections"] == updates * 500
    assert schedule.model_updates == 5 * schedule.policy_updates
    optimizer = config["algorithm"]["cfg"]["optimizer"]
    optimizer["name"] = "sgd"
    with pytest.raises(ValueError, match="Adam"):
        validate_recipe(config, deployment(config).gym)


@pytest.mark.parametrize(
    ("robot", "batch", "default_clip"), [("g1", 2048, 0.0), ("h1", 2048, 0.0)]
)
def test_effective_rollout_config(
    robot: str, batch: int, default_clip: float, tmp_path: Path
) -> None:
    """A YAML-only override must reach the actual APG configuration and saved recipe."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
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
        _, resolved = workflow._prepare(config, **args)
        assert resolved.gym["num_envs"] == 128
        assert config["workflow"]["learning_batch"] == batch
        cfg = trainer_config(config["workflow"])
        assert cfg.action_adjoint_max_norm == (default_clip if clip is None else clip)


def test_override_preserves_explicit_deployment_and_learner_settings(tmp_path) -> None:
    """A custom deployment and nested learner overrides must retain their settings."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        deployment,
    )

    gym = deployment(
        compose(
            dict(
                trainer=dict(gym_config=_deployment("g1")),
                workflow=dict(preset="blinkmimic"),
            ),
            Path.cwd(),
        )
    ).gym
    gym["env"]["extensions"]["motion_tracking"].update(
        clips=["stand"],
        reference_displacement=False,
        xy_feedback=True,
        task={"tilt_threshold": 0.9, "reference_heading_preview": False},
    )
    (tmp_path / "custom.json").write_text(json.dumps(gym))
    selector = dict(
        trainer=dict(gym_config="custom.json", num_envs=16),
        workflow=dict(
            preset="blinkmimic",
            learning_batch=8,
            seed=7,
            task_options={"task": {"history_steps": 4, "tilt_threshold": 0.7}},
        ),
        policy=dict(cfg=dict(latent_dim=16)),
        algorithm=dict(cfg=dict(optimizer=dict(learning_rate=0.0005))),
    )
    config = compose(selector, tmp_path)
    flow = config["workflow"]
    options = deployment(config).gym["env"]["extensions"]["motion_tracking"]
    assert (
        options["task"]["tilt_threshold"] == 0.9
        and options["task"]["history_steps"] == 4
    )
    assert (
        not options["task"]["reference_heading_preview"]
        and options["task"]["setpoint_history"]
    )
    restored = compose(json.loads(json.dumps(config)), tmp_path)
    assert restored == config
    assert canonical_recipe(restored) == canonical_recipe(config)
    assert deployment(restored).gym == deployment(config).gym
    assert options["clips"] == ["stand"] and flow["seed"] == 7
    assert Path(config["trainer"]["gym_config"]) == tmp_path / "custom.json"
    assert options["xy_feedback"] and not options["reference_displacement"]
    assert config["trainer"]["num_envs"] == 16 and flow["learning_batch"] == 8
    assert config["policy"]["cfg"]["latent_dim"] == 16
    optimizer = config["algorithm"]["cfg"]["optimizer"]
    assert optimizer["kwargs"]["fused"] and optimizer["learning_rate"] == 0.0005
    args = dict(
        updates=None,
        num_envs=None,
        eval_cap=None,
        resume=None,
        wm_checkpoint=None,
        collections=1,
    )
    assert workflow._prepare(config, **args)[0] == 1
    selector["workflow"]["task_options"]["compile_mode"] = "default"
    with pytest.raises(ValueError, match="workflow.task_options.compile_mode"):
        compose(selector, tmp_path)
    del selector["workflow"]["task_options"]["compile_mode"]
    selector["workflow"]["num_envs"] = 4
    with pytest.raises(ValueError, match="num_envs"):
        compose(selector, tmp_path)
    del selector["workflow"]["num_envs"]
    selector["policy"]["cfg"]["latent_dims"] = 12
    with pytest.raises(ValueError, match="latent_dims"):
        compose(selector, tmp_path)


def test_h1_mirror_without_randomization_context() -> None:
    """Check calibrated H1 left/right axes, midline joints and a zero-width context."""
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )

    from embodichain.extensions.robots.motion import load_tracking_profile

    profile = load_tracking_profile("dexforce/h1")
    mirror = Mirror(profile.reflection(), torch.device("cpu"))
    rest = torch.tensor(profile.rest)
    torch.testing.assert_close(mirror.joints(rest), rest)
    scales = torch.tensor(profile.scale)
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
        i, j = profile.joint_names.index(dst), profile.joint_names.index(src)
        assert data["action"][0, 0, i] == sign * q[0, 0, j]
        assert data["next_state"][0, 0, 49 + i] == sign * 2 * q[0, 0, j]
    mirror.augment(data, 1)
    torch.testing.assert_close(data["action"], q)
    torch.testing.assert_close(data["state"][..., 18:49], q)


@pytest.fixture
def resolved_session(monkeypatch):
    """Keep the real CLI resolver and stop at the physical session boundary."""
    from embodichain.extensions.tasks.locomotion.tracking._training import session

    class Session:
        def __init__(self, config, resolved, folder, *, resume):
            self.inputs = dict(
                config=config, gym=resolved.gym, folder=folder, resume=resume
            )

        def run(self, *, cap, target, started_at=None, max_wall_seconds=None):
            return dict(self.inputs, cap=cap, target=target)

        def close(self):
            pass

    monkeypatch.setattr(session, "TrackingSession", Session)


@pytest.mark.parametrize(
    ("robot", "recipe", "expected"),
    [
        ("rp1", "blinkmimic", 5),
        ("g1", "model_based", 5),
        ("h1", "supermimic", 5),
        ("g1", "xmimic_v2", 7),
        ("h1", "xmimic_v2", 7),
    ],
)
def test_cli_preserves_policy_update_target_and_workflow(
    tmp_path, resolved_session, robot, recipe, expected
):
    """All deployments stop at two updates, regardless of the collection ratio."""
    cfg = f"{_ROOT}/motion_tracking/agents/{recipe}.yaml"
    dest = tmp_path / "run"
    with pytest.raises(ValueError, match="--gym-config"):
        train_from_config(cfg, output=dest)
    cap = 32
    if recipe == "supermimic":
        saved = load_config(cfg)
        saved["workflow"]["eval_cap"] = cap
        cfg = tmp_path / "saved.json"
        cfg.write_text(json.dumps(saved))
        cap = None
    resolved = train_from_config(
        cfg,
        output=dest,
        updates=2,
        num_envs=8,
        eval_cap=cap,
        gym_config=_deployment(robot),
    )
    assert resolved["cap"] == 32 and resolved["target"] == expected
    assert resolved["resume"] is None and resolved["folder"] == dest
    config = resolved["config"]
    assert config["trainer"]["num_envs"] == 8
    assert config["workflow"]["learning_batch"] == resolved["gym"]["num_envs"] == 8


@pytest.mark.parametrize(
    "preset,example,component,change",
    [
        ("supermimic", "supermimic_ema", "ema", {"enabled": True, "evaluation": "ema"}),
        ("xmimic_v2", "xmimic_v2_untied", "symmetry", {"tie_actor": False}),
        ("blinkmimic", "blinkmimic_actor_muon", "muon", {"world_model": False}),
    ],
)
def test_train_rl_ablation_changes_one_component(
    tmp_path, resolved_session, preset, example, component, change
):
    """The packaged examples must preserve the whole baseline, including betas and LR units."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
    )

    baseline = compose(
        dict(trainer=dict(gym_config=_deployment("g1")), workflow=dict(preset=preset)),
        tmp_path,
    )
    baseline["workflow"]["method"][component].update(change)

    actual = train_from_config(
        f"{_ROOT}/motion_tracking/ablations/{example}.yaml",
        gym_config=_deployment("g1"),
        output=tmp_path / "run",
    )
    assert actual["config"] == baseline


@pytest.mark.parametrize(
    "key,override",
    [
        ("sampling", {"kind": "uniform"}),
        ("ema", {"enabled": False}),
        ("symmetry", {"tie_actor": False}),
    ],
)
def test_independent_sampling_and_resume_identity(tmp_path, key, override):
    from copy import deepcopy
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        validate_recipe,
        deployment,
    )

    recipe = dict(
        trainer=dict(gym_config=_deployment("g1")),
        workflow=dict(
            preset="xmimic_v2",
            method={key: override},
        ),
    )
    resolved = compose(recipe, tmp_path)
    validate_recipe(resolved, deployment(resolved).gym)
    baseline = compose(
        dict(trainer=recipe["trainer"], workflow={"preset": "xmimic_v2"}), tmp_path
    )
    expected = baseline["workflow"]["method"]
    if key == "sampling":
        expected["sampling"] = {"kind": "uniform"}
    elif key == "ema":
        expected["ema"].update(enabled=False, evaluation="live")
    else:
        expected["symmetry"]["tie_actor"] = False
    assert resolved == baseline
    resumed = deepcopy(resolved)
    resumed["workflow"]["execution"].update(compile_mode=None, replay_cuda_graph=False)
    assert canonical_recipe(resumed) == canonical_recipe(resolved)
    resumed["workflow"]["method"]["lr_schedule"]["counter"] = "collections"
    assert canonical_recipe(resumed) != canonical_recipe(resolved)


@pytest.mark.parametrize(
    "invalid,path",
    [
        ({"sampling": {"kind": "uniform", "lookahead": 2}}, "sampling.lookahead"),
        ({"ema": {"enabled": False, "evaluation": "ema"}}, "ema.evaluation"),
        ({"ema": {"start_seconds": -1.0}}, "ema"),
        ({"ema": {"half_life_seconds": float("inf")}}, "ema"),
        ({"muon": {"actor_encoder": 1}}, "muon.actor_encoder"),
        (
            {"world_model": {"optimizer": {"kwargs": {"beta": [0.8, 0.9]}}}},
            "world_model.optimizer.kwargs.beta",
        ),
        (
            {"world_model": {"kind": "kinematic", "hidden_norm": "rms"}},
            "world_model.hidden_norm",
        ),
    ],
)
def test_invalid_component_reports_yaml_path(tmp_path, invalid, path):
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        deployment,
        validate_recipe,
    )

    recipe = dict(
        trainer=dict(gym_config=_deployment("g1")),
        workflow=dict(preset="xmimic_v2", method=invalid),
    )
    with pytest.raises(ValueError) as exc:
        resolved = compose(recipe, tmp_path)
        validate_recipe(resolved, deployment(resolved).gym)
    assert "workflow.method." + path in str(exc.value)


@pytest.mark.parametrize(
    "component,field",
    [("sampling", "priority_fraction"), ("augmentation", "mirror_fraction")],
)
def test_positive_fraction_needs_at_least_one_window(tmp_path, component, field):
    settings = {field: 0.25}
    if component == "sampling":
        settings["kind"] = "tilted_reference"
    cfg = workflow.compose(
        dict(
            trainer=dict(gym_config=_deployment("g1")),
            workflow=dict(
                preset="supermimic", wm_batch=2, method={component: settings}
            ),
        ),
        tmp_path,
    )
    with pytest.raises(ValueError, match=f"{field}.*wm_batch=2"):
        workflow.validate_recipe(cfg, workflow.deployment(cfg).gym)
    cfg["workflow"]["wm_batch"] = 4
    workflow.validate_recipe(cfg, workflow.deployment(cfg).gym)


def test_model_only_cycles_shift_update_targets_and_require_a_complete_phase(tmp_path):
    from embodichain.extensions.tasks.locomotion.tracking._config import compose
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        trainer_config,
    )

    flow = dict(
        preset="supermimic",
        execution=dict(compile_mode=None, policy_cuda_graph=True),
        wm_only_cycles=250,
        wm_batches=10,
        wm_switch_cycle=1500,
        wm_batches_after_switch=4,
    )
    recipe = dict(trainer={"gym_config": _deployment("g1")}, workflow=flow)
    options = dict(
        updates=1,
        collections=None,
        num_envs=None,
        eval_cap=None,
        resume=None,
        wm_checkpoint=None,
    )
    config = compose(recipe, tmp_path)
    target, _ = workflow._prepare(config, **options)
    assert target == 628
    assert trainer_config(config["workflow"]).use_cuda_graph
    for change in (
        dict(collections=627),
        dict(wm_batches_after_switch=0),
        dict(wm_only_cycles=-1),
    ):
        with pytest.raises(ValueError, match="world model schedule"):
            workflow._prepare(
                compose({**recipe, "workflow": {**flow, **change}}, tmp_path), **options
            )
    with pytest.raises(ValueError, match="policy_cuda_graph"):
        compose(
            {
                **recipe,
                "workflow": {
                    **flow,
                    "execution": {
                        **flow["execution"],
                        "compile_mode": "reduce-overhead",
                    },
                },
            },
            tmp_path,
        )


@pytest.mark.parametrize(
    "changes,match",
    [
        (dict(execution=dict(compile_fit=True, fit_cuda_graph=False)), "compile_fit"),
        (dict(execution=dict(overlap_collection=True)), "staged batches"),
        (dict(lagged_actor=True, wm_staged_batches=1), "lagged_actor"),
        (dict(lagged_actor=True, updates_per_collect=0.1), "lagged_actor"),
        (
            dict(wm_staged_batches=5, wm_switch_seconds=300, wm_batches_after_switch=4),
            "staged_batches",
        ),
        (
            dict(
                method=dict(world_model=dict(kind="kinematic")),
                execution=dict(actor_geometry="batched"),
            ),
            "structured",
        ),
    ],
)
def test_split_execution_rejects_invalid_combinations(tmp_path, changes, match) -> None:
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        deployment,
        validate_recipe,
    )

    flow = dict(preset="supermimic", **changes)
    flow["execution"] = dict(compile_mode=None, **flow.get("execution", {}))
    with pytest.raises(ValueError, match=match):
        cfg = compose(
            dict(trainer=dict(gym_config=_deployment("g1")), workflow=flow),
            tmp_path,
        )
        validate_recipe(cfg, deployment(cfg).gym)


def test_staged_batches_refresh_statistics_once_and_policy_needs_no_critic():
    """Speculative fits share the future cycle, before the scheduler commits it."""
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        TrackingUpdates,
    )
    from embodichain.learning.dynamics import (
        OnlineModelBasedSchedule,
        OnlineModelBasedScheduleCfg,
    )

    schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(
            warmup_updates=0, updates_per_collect=1.0, model_updates_per_cycle=3
        )
    )
    refresh = []

    def fit(windows, *, update_normalization):
        refresh.append(update_normalization)
        return {"loss": 1.0}

    model = torch.nn.Linear(1, 1)
    model._statistics_frozen = False

    def policy():
        assert not model.weight.requires_grad
        return {"reward": 2.0}

    updates = TrackingUpdates(
        SimpleNamespace(
            update_once=policy, policy=SimpleNamespace(actor=torch.nn.Linear(1, 1))
        ),
        SimpleNamespace(learner=SimpleNamespace(model=model), update=fit),
        SimpleNamespace(execution={"compile_mode": None}, windows=dict, ema=None),
        schedule,
        2,
        dict.fromkeys(("wm", "apg", "critic", "policy_rollout_actor"), 0.0),
        {},
    )
    staged = iter([updates.update_model(batch_index=i) for i in range(3)])
    for fn in (lambda: next(staged), updates.update_model, updates.update_model):
        schedule.step(lambda: 1, fn, updates.update_policy)
    assert refresh == [True, False, False, False, False, False, True, False, False]
    assert model.weight.requires_grad
    assert schedule.model_updates == 9 and schedule.policy_updates == 3


def test_execution_reports_disabled_compiler():
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        TrackingUpdates,
    )

    env = SimpleNamespace(
        device=torch.device("cpu"), motion_cfg=SimpleNamespace(compile_mode=None)
    )
    cfg = dict(
        fit_cuda_graph=False,
        replay_cuda_graph=False,
        optimizer_cuda_graph=False,
        actor_geometry="step",
    )
    world = SimpleNamespace(
        first_call_seconds={"wm": 1.0},
        compile_mode="reduce-overhead",
        fitter=SimpleNamespace(learner=SimpleNamespace(optimizer=None)),
        learning=SimpleNamespace(
            replay_status="eager", execution=cfg, optimizers={"actor": None}
        ),
        _actor_stepped=False,
    )
    with torch._dynamo.config.patch(disable=True):
        report = TrackingUpdates.execution_report(world, env.device, None)
    assert (
        report["fit"].startswith("eager") and "torch.compile disabled" in report["fit"]
    )
    assert report["actor_optimizer"] == "not_run"


def test_learning_rate_counter_and_actor_multiplier_are_independent():
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
        learning_rate_scales,
    )

    cfg = dict(
        counter="collections",
        decay_steps=100,
        final_fraction=0.2,
        actor_multiplier=dict(start=20, length=60, final_fraction=0.5),
    )
    assert learning_rate_scales(cfg, collections=50, policy_updates=0) == pytest.approx(
        (0.6, 0.45)
    )
    cfg["counter"] = "policy_updates"
    assert learning_rate_scales(cfg, collections=50, policy_updates=0) == (1.0, 1.0)
    assert learning_rate_scales(
        cfg, collections=500, policy_updates=100
    ) == pytest.approx((0.2, 0.1))


def test_tilt_priority_stops_at_clip_boundary():
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.sampling import (
        tilted_frames,
    )

    rotations = torch.eye(3).repeat(6, 1, 1)
    rotations[:, 2, 2] = torch.tensor([1, 1, 0.4, 1, 0.1, 1])
    motion = SimpleNamespace(
        num_frames=6,
        device="cpu",
        frame=lambda i: {"rot": rotations[i]},
        ends=torch.tensor([2, 6]),
        clip_ids=lambda i: (i >= 2).long(),
    )
    assert tilted_frames(motion, 1, 0.5).tolist() == [
        False,
        False,
        True,
        True,
        True,
        False,
    ]
    assert tilted_frames(motion, 0, 0.2).tolist() == [
        False,
        False,
        False,
        False,
        True,
        False,
    ]

    # The first tilted frame of a new processing block is still visible to the
    # previous block, but never to the preceding clip.
    boundary = 65536
    motion.num_frames = boundary + 2
    rotations = torch.eye(3).repeat(motion.num_frames, 1, 1)
    rotations[boundary, 2, 2] = 0
    motion.ends = torch.tensor([boundary - 1, boundary + 2])
    motion.clip_ids = lambda i: (i >= boundary - 1).long()
    assert tilted_frames(motion, 3, 0.5)[-4:].tolist() == [False, True, True, False]


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="Requires Muon")
@pytest.mark.parametrize("with_critic", [True, False])
def test_encoder_only_muon_needs_no_reflection_and_keeps_adam(tmp_path, with_critic):
    from embodichain.extensions.models.dynamics.rwm import TransitionReplay
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.method import (
        TrackingMethod,
    )

    cfg = compose(
        dict(
            trainer=dict(gym_config=_deployment("g1")),
            workflow=dict(
                preset="supermimic", method={"muon": {"actor_encoder": True}}
            ),
        ),
        tmp_path,
    )

    def network():
        return torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(3)))

    actor = torch.nn.Module()
    actor.encoder, actor.decoder = network(), network()
    critic, model = network(), network()
    algo = SimpleNamespace(
        policy=SimpleNamespace(critic=critic),
        optimizer=torch.optim.Adam(actor.parameters(), lr=0.01, betas=(0.8, 0.9)),
        critic_optimizer=torch.optim.Adam(critic.parameters()),
    )
    learner = SimpleNamespace(
        model=model, optimizer=torch.optim.Adam(model.parameters())
    )
    method = TrackingMethod(cfg["workflow"])
    if not with_critic:
        del algo.critic_optimizer, algo.policy.critic
    replay = TransitionReplay(
        method.horizon, 1, 1, 1, extra_fields={"usable": (None, torch.bool)}
    )
    method.bind(
        SimpleNamespace(device=torch.device("cpu")), actor, algo, learner, replay
    )
    assert ("critic" in method.optimizers) == with_critic
    mu, adam = algo.optimizer.param_groups
    assert mu["params"] == [actor.encoder[1].weight]
    assert set(adam["params"]) == set(actor.parameters()) - {actor.encoder[1].weight}
    assert adam["betas"] == (0.8, 0.9)
    assert isinstance(learner.optimizer, torch.optim.Adam) and method.ema is None
    method.update_rates(
        SimpleNamespace(iterations=125000, policy_updates=0),
    )
    assert mu["lr"] == adam["lr"] == pytest.approx(0.00515)


def test_native_template_requires_exactly_one_deployment(tmp_path):
    """The native PPO launcher accepts an unbound recipe and rejects rebinding."""
    recipe = f"{_ROOT}/motion_tracking/agents/ppo.yaml"
    with pytest.raises(ValueError, match="--gym-config"):
        train_from_config(recipe)
    # A workflow-only flag should reach the normal PPO validation after binding.
    with pytest.raises(ValueError, match="Workflow overrides"):
        train_from_config(recipe, gym_config=_deployment("rp1"), updates=2)
    bound = load_config(recipe)
    bound["trainer"]["gym_config"] = _deployment("g1")
    path = tmp_path / "bound.json"
    path.write_text(json.dumps(bound))
    with pytest.raises(ValueError, match="--gym-config"):
        train_from_config(path, gym_config=_deployment("h1"))


def test_invalid_motion_budget_fails_before_allocation(tmp_path):
    run = tmp_path / "not-created"
    with pytest.raises(ValueError, match="budget"):
        train_from_config(
            f"{_ROOT}/motion_tracking/agents/model_based.yaml",
            gym_config=_deployment("g1"),
            updates=81,
            output=run,
        )
    with pytest.raises(ValueError, match="--wm-checkpoint"):
        train_from_config(
            f"{_ROOT}/motion_tracking/agents/model_based_fixed_wm.yaml",
            gym_config=_deployment("g1"),
            output=run,
        )
    assert not run.exists()


class _Session:
    """Two-step run with a deliberately weaker second policy."""

    method = "rwm"
    pending_collections = 0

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
        return dict(
            metrics=dict(complete=1, coverage=1.0, reward=1 / self.index, invalid=0)
        )

    def snapshot(self):
        return dict(num_updates=self.index)

    def checkpoint(self, path):
        save_weights(path, dict(**self.snapshot(), trainer={}, best=self.best))


@pytest.mark.parametrize(
    "excluded",
    [{"invalid": 1}, {"generalization": {}}, {"evaluation_role": "training_screen"}],
)
def test_invalid_evaluation_keeps_latest_without_publishing_best(
    tmp_path: Path,
    excluded: dict,
) -> None:
    session = _Session()

    def evaluate(label, cap):
        role = excluded.copy() if session.index != 2 else {}
        return dict(
            metrics=dict(
                complete=1,
                coverage=1.0,
                reward=session.index,
                invalid=role.pop("invalid", 0),
            ),
            **role,
        )

    session.evaluate = evaluate
    for target in (1, 2, 3):
        result = run_loop(
            session,
            tmp_path,
            {},
            target=target,
            save_every=0,
            eval_every=1,
            evaluate_final=False,
            cap=None,
        )
        report = json.loads((tmp_path / f"eval_{target:06d}.json").read_text())
        assert report["metrics"]["invalid"] == (
            excluded.get("invalid", 0) if target != 2 else 0
        )
        latest = torch.load(tmp_path / "latest.pt", weights_only=True)
        assert latest["num_updates"] == target
        best = tmp_path / "best.pt"
        if target == 1:
            assert result["best_checkpoint_path"] is None
            assert latest["best"] is None and not best.exists()
        else:
            assert latest["best"] == session.best == (1, 1.0, 2)
            assert torch.load(best, weights_only=True)["num_updates"] == 2


def test_run_manifest_resume_and_policy_evaluation(tmp_path, monkeypatch):
    session = _Session()
    config = load_config(f"{_ROOT}/motion_tracking/agents/supermimic.yaml")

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
    config = load_config(f"{_ROOT}/motion_tracking/agents/model_based.yaml")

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
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
        physical,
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
    recipe = load_config(f"{_ROOT}/motion_tracking/agents/supermimic.yaml")
    # The registered export supplies only the actor and critic. The catalog owns
    # the deployment and the physical calibration used to interpret these weights.
    torch.save({"policy": {}}, checkpoint)
    physics = get_policy_spec(model_id).provider_config["motion_inference"]["physics"]
    train = run / "train.json"
    train.write_text(json.dumps(recipe))
    write_run_manifest(run, train_config=train, latest_checkpoint=checkpoint)

    def download(name, *, cache_dir, revision):
        assert name == model_id and cache_dir == str(tmp_path)
        return run, source

    monkeypatch.setattr(policy_assets, "download_pretrained_policy", download)

    def evaluate(checkpoint, output, *, state, max_steps, **kwargs):
        gym = state["gym_config"]
        assert gym["physics_config"]["solver_cfg"]["solver_type"] == "dexuni"
        assert not gym["env"]["extensions"]["motion_tracking"]["reference_displacement"]
        physical.verify_deployment(state, {"physics": physics})
        return dict(
            max_steps=max_steps, full_horizon=False, identity={"physics": physics}
        )

    monkeypatch.setattr(physical, "evaluate", evaluate)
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
    assert result["max_steps"] == 250 and not result["full_horizon"]
    assert result["reference_policy"] == model_id
    physics = "different"
    with pytest.raises(ValueError, match="physics differ"):
        policy_cli.run(args)
    with pytest.raises(ValueError, match="self-contained"):
        runner.evaluate(checkpoint, tmp_path / "invalid.json")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_restored_kinematic_model_can_compile_before_normalization() -> None:
    """A resumed fit can skip normalization on its first update."""
    from embodichain.extensions.models.dynamics.rwm import (
        KinematicWorldModel,
        KinematicWorldModelCfg,
        build_transition_model,
    )

    fixture = Path(__file__).parents[1] / "fixtures/kinematics/seven_dof.urdf"
    cfg = KinematicWorldModelCfg(
        joint_names=tuple(f"j{i}" for i in range(7)),
        resting_position=(0.0,) * 7,
        action_dim=7,
        context_dim=0,
        hidden_dims=(32,),
    )

    device = torch.device("cuda")

    def build() -> KinematicWorldModel:
        return build_transition_model(
            fixture.read_text(),
            cfg,
            device=device,
            kind="kinematic",
            substeps=4,
            hidden_norm=None,
        )

    model = build()
    state = torch.zeros(4, model.state_dim, device=device)
    state[:, 3:12] = torch.eye(3, device=device).flatten()
    action = torch.randn(4, 7, device=device)
    model.update_normalization(state, action, state)
    restored = build()
    restored.load_state_dict(model.state_dict())
    compiled = torch.compile(restored, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(state, action), model(state, action))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("context_dim,compile_fit", [(0, False), (3, False), (3, True)])
def test_world_graph_gradients_and_restore(context_dim: int, compile_fit: bool) -> None:
    """Check graph replay and resume, including compiled structured dynamics."""
    from copy import deepcopy

    from embodichain.extensions.models.dynamics.rwm import (
        build_transition_model,
        KinematicWorldModelCfg,
        RobotWorldModelObjective,
    )
    from embodichain.extensions.models.dynamics.rwm._graph_learner import (
        _GraphWorldLearner,
    )
    from embodichain.learning.sl import SupervisedBatch, SupervisedLearner

    torch.manual_seed(7)
    fixture = Path(__file__).parents[1] / "fixtures/kinematics/seven_dof.urdf"
    model = build_transition_model(
        fixture.read_text(),
        KinematicWorldModelCfg(
            joint_names=tuple(f"j{i}" for i in range(7)),
            resting_position=(0.0,) * 7,
            action_dim=7,
            context_dim=context_dim,
            hidden_dims=(32,),
            body_links=("link6", "base") if compile_fit else (),
            body_loss=1.0 if compile_fit else 0.0,
        ),
        kind="structured" if compile_fit else "kinematic",
        hidden_norm="layer" if compile_fit else None,
        substeps=4,
        device=torch.device("cuda"),
    )
    weights = (1.0,) * 12 + (2.0,) * 14 if context_dim else ()
    objective = RobotWorldModelObjective(
        None, temporal_reduction="sum", error_weights=weights
    )
    reference = deepcopy(model)
    eager = SupervisedLearner(
        reference, objective, torch.optim.Adam(reference.parameters())
    )
    graph = _GraphWorldLearner(model, objective, torch.optim.Adam(model.parameters()))
    graph.compile_fit = compile_fit
    # The initial state is a strided view into an intact replay window.
    state = torch.zeros(16, 3, model.state_dim, device="cuda")[:, 0]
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
    from embodichain.learning.optim import (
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


@pytest.mark.parametrize("singular", [False, True])
def test_soap_uses_actor_groups_and_resumes_across_basis_refresh(
    singular: bool, monkeypatch
) -> None:
    from copy import deepcopy

    from embodichain.extensions.tasks.locomotion.tracking._training.learning.soap import (
        ActorSOAP,
    )

    def build(actor):
        adam = torch.optim.Adam(actor.parameters(), lr=0.01, betas=(0.9, 0.95))
        return ActorSOAP(actor, adam, precondition_every=2)

    if singular:
        # Force the repeated-eigenvalue failure seen with short H1/RP1 windows.
        def fail(gram):
            raise torch.linalg.LinAlgError("rank deficient")

        monkeypatch.setattr(torch.linalg, "eigh", fail)
    actor = torch.nn.Module()
    actor.encoder = torch.nn.Linear(3, 2)
    actor.decoder = torch.nn.Linear(2, 1)
    optimizer = build(actor)
    before = deepcopy(actor)
    for p in actor.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()
    torch.testing.assert_close(actor.encoder.weight, before.encoder.weight - 0.001)
    torch.testing.assert_close(actor.decoder.bias, before.decoder.bias - 0.01)
    assert optimizer.state[actor.encoder.bias]["bases"] == {}
    bases = optimizer.state[actor.encoder.weight]["bases"]
    assert not torch.equal(bases[0], torch.eye(2))
    clone = deepcopy(actor)
    restored = build(clone)
    restored.load_state_dict(deepcopy(optimizer.state_dict()))
    torch.manual_seed(52)
    for _ in range(3):
        for p, q in zip(actor.parameters(), clone.parameters(), strict=True):
            p.grad = q.grad = torch.randn_like(p)
        optimizer.step()
        restored.step()
    for p, q in zip(actor.parameters(), clone.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
        for basis in optimizer.state[p]["bases"].values():
            torch.testing.assert_close(basis.T @ basis, torch.eye(basis.shape[0]))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_soap_graph_matches_eager_across_refresh_and_restore() -> None:
    """Replay must use fresh gradients, rates, moments and rotating bases."""
    from copy import deepcopy

    from embodichain.extensions.tasks.locomotion.tracking._training.learning.soap import (
        ActorSOAP,
    )

    def build(actor, capture):
        adam = torch.optim.Adam(actor.parameters(), lr=0.01, betas=(0.9, 0.95))
        return ActorSOAP(actor, adam, precondition_every=6, use_cuda_graph=capture)

    actor = torch.nn.Module()
    actor.encoder = torch.nn.Linear(5, 4, device="cuda")
    actor.decoder = torch.nn.Linear(4, 3, device="cuda")
    reference = deepcopy(actor)
    graph = build(actor, True)
    eager = build(reference, False)
    generator = torch.Generator(device="cuda").manual_seed(52)
    for step in range(1, 19):
        if step == 8:
            # Replace storage without changing the shape or current value.
            state = graph.state[actor.encoder.weight]
            state["mean"] = state["mean"].clone()
        if step == 13:
            graph.load_state_dict(deepcopy(eager.state_dict()))
        for p, q in zip(actor.parameters(), reference.parameters(), strict=True):
            p.grad = q.grad = torch.randn(p.shape, generator=generator, device="cuda")
        if step == 17:
            actor.decoder.bias.grad = reference.decoder.bias.grad = None
        for optimizer in (graph, eager):
            for group, rate in zip(optimizer.param_groups, (0.001, 0.01), strict=True):
                group["lr"] = rate / step
            optimizer.step()
        assert eager.graph_status.startswith("eager")
        if step in (5, 7, 11, 16):
            assert graph.graph_status == "cuda_graph"
        if step in (6, 12, 17, 18):
            assert graph.graph_status.startswith("eager")
        for p, q in zip(actor.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=0, rtol=0)
            torch.testing.assert_close(graph.state[p], eager.state[q], atol=0, rtol=0)


def test_soap_preserves_adam_for_a_single_active_gradient_coordinate():
    """Changing basis must not lose variance along the sole active direction."""
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.soap import (
        ActorSOAP,
    )

    actor = torch.nn.Module()
    actor.encoder = torch.nn.Linear(2, 2, bias=False)
    actor.decoder = torch.nn.Linear(2, 2, bias=False)
    weight = actor.decoder.weight
    weight.detach().zero_()
    reference = torch.nn.Parameter(torch.zeros_like(weight))
    settings = dict(lr=0.0006, betas=(0.9, 0.95))
    adam = torch.optim.Adam([reference], **settings)
    soap = ActorSOAP(actor, torch.optim.Adam(actor.parameters(), **settings))
    for value in (0.1, 0.0):
        weight.grad = reference.grad = torch.diag(torch.tensor([0.0, value]))
        adam.step()
        soap.step()
        torch.testing.assert_close(weight, reference, rtol=1e-6, atol=1e-9)


def test_soap_rotates_second_moments_on_subsequent_refreshes():
    """Compare repeated QR refreshes against an explicit 4-by-4 covariance."""
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.soap import (
        ActorSOAP,
    )

    actor = torch.nn.Module()
    actor.encoder = torch.nn.Linear(2, 2, bias=False)
    actor.decoder = torch.nn.Linear(2, 2, bias=False)
    weight = actor.decoder.weight
    weight.detach().zero_()
    lr, b1, b2 = 0.0006, 0.9, 0.95
    optimizer = ActorSOAP(
        actor,
        torch.optim.Adam(actor.parameters(), lr=lr, betas=(b1, b2)),
        precondition_every=2,
    )
    # Rotate both axes without directly exciting (0, 0). A stale variance in
    # that component can make momentum explode on the following zero gradient.
    weight.grad = torch.diag(torch.tensor([0.0, 0.1]))
    optimizer.step()
    target = -lr * weight.grad.sign()
    mean = (1 - b1) * weight.grad.flatten()
    covariance = torch.diag((1 - b2) * weight.grad.flatten().square())
    for step in range(2, 8):
        gradient = (
            torch.tensor([[0.0, 0.1], [0.1, 0.1]])
            if step % 2 == 0
            else torch.zeros_like(weight)
        )
        bases = optimizer.state[weight]["bases"]
        rotation = torch.kron(bases[0].contiguous(), bases[1].contiguous())
        mean = b1 * mean + (1 - b1) * gradient.flatten()
        covariance = b2 * covariance + (1 - b2) * torch.outer(
            gradient.flatten(), gradient.flatten()
        )
        variance = (rotation.T @ covariance @ rotation).diagonal()
        covariance = rotation @ torch.diag(variance) @ rotation.T
        update = (rotation.T @ mean / (1 - b1**step)) / (
            (variance / (1 - b2**step)).sqrt() + 1e-8
        )
        target -= lr * (rotation @ update).reshape_as(weight)
        weight.grad = gradient
        optimizer.step()
        torch.testing.assert_close(weight, target, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("average", [False, True])
def test_actor_commutes_with_mirror_after_optimizer_update(average) -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        TiedActor,
        Mirror,
        actor_reflection,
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
    mapping = ([1, 0], [-1.0, -1.0])
    mirror = Mirror(mapping, torch.device("cpu"))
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
    if average:
        cfg = actor.cfg.to_dict()
        cfg["reflection"] = actor_reflection(task, mapping)
        actor = MotionTrackingPolicy(MotionTrackingPolicyCfg(**cfg)).actor
    sample = torch.randn(4, 74)
    history, goal = sample.split((36, 38), -1)
    actor.obs_norm.update(history)
    actor.goal_norm.update(goal)
    if not average:
        tied.normalize(actor)
    opt = torch.optim.Adam(actor.parameters(), lr=0.01)
    actor(sample).sum().backward()
    if not average:
        tied.project(gradients=True)
    opt.step()
    if not average:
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
    from embodichain.learning.optim import (
        HiddenMuon,
        enable_muon_graph,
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
    enable_muon_graph(opt)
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
@pytest.mark.parametrize("fraction", [0.0, 0.25])
def test_mimic_windows_keep_replay_order_and_generator(fraction: float) -> None:
    """Match the native sampler across ring wrap, rejected starts and graph reuse."""
    from embodichain.extensions.models.dynamics.rwm.replay import TransitionReplay
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.sampling import (
        WindowGraph,
    )

    device = torch.device("cuda:0")
    fields = {"frame": (None, torch.long), "usable": (None, torch.bool)}
    replay = TransitionReplay(
        16,
        4,
        22,
        2,
        device=device,
        context_dim=6,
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
    )
    envs = torch.arange(4, device=device)
    for step in range(24):
        state = (envs.float() + 4 * step)[:, None].expand(-1, 22).clone()
        extras = {"frame": envs + step}
        extras["usable"] = (envs != 1) | (step != 13)
        replay.append(
            state,
            state[:, :2],
            state + 4,
            context=state[:, :6],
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
        )
        mirror.augment(expected, 16)
        after = replay.generator.get_state()
        replay.generator.set_state(seed)
        actual = graph()
        assert torch.equal(replay.generator.get_state(), after)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert graph.filter.is_captured and graph.fetch.is_captured


@pytest.mark.parametrize("use_buffers", [False, True])
def test_evaluation_uses_averaged_actor_and_buffers_only_after_update(use_buffers):
    """Only successful actor updates advance EMA, including its buffer policy."""
    from contextlib import nullcontext
    from embodichain.learning.optim import update_ema
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.online import (
        policy_step,
    )
    from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
        evaluation_weights,
    )

    policy = torch.nn.Module()
    policy.actor = torch.nn.Linear(2, 1)
    policy.actor.register_buffer("scale", torch.tensor([3.0]))
    policy.critic = torch.nn.Linear(2, 1)
    ema = torch.optim.swa_utils.AveragedModel(
        policy.actor,
        use_buffers=use_buffers,
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.5),
    )

    def update():
        trainer.num_updates += 1
        skipped = trainer.num_updates in (1, 3)
        trainer.num_skipped_updates += int(skipped)
        if not skipped:
            policy.actor.weight.detach().add_(1)
        return dict(critic_seconds=0, skipped_update=skipped)

    trainer = SimpleNamespace(num_updates=0, num_skipped_updates=0, update_once=update)
    cfg = {"enabled": True, "evaluation": "ema"}

    def exported():
        return evaluation_weights(
            policy.state_dict(),
            dict(ema=cfg, snapshots=dict(count=0)),
            ema.state_dict(),
            trainer.num_updates,
            trainer.num_skipped_updates,
            [],
        )

    initial = policy.actor.weight.detach().clone()
    for i in range(4):
        policy.actor.scale.add_(1)
        policy_step(
            trainer,
            nullcontext(),
            lambda skipped: update_ema(ema, policy.actor, skipped=skipped),
        )
        assert int(ema.n_averaged) == (i + 1) // 2
        if i == 0:
            torch.testing.assert_close(exported(), policy.state_dict())
    snapshot = exported()
    torch.testing.assert_close(snapshot["actor.weight"], initial + 1.5)
    assert snapshot["actor.scale"].item() == (6 if use_buffers else 7)
    torch.testing.assert_close(snapshot["critic.weight"], policy.critic.weight)
    torch.testing.assert_close(policy.actor.weight, initial + 2)
    cfg["evaluation"] = "live"
    torch.testing.assert_close(exported(), policy.state_dict())


@pytest.mark.parametrize("half_life,expected", [(0.0, 5.0), (2.0, 4.0)])
def test_wall_clock_ema_copies_live_then_blends_only_successful_updates(
    monkeypatch, half_life, expected
):
    from embodichain.extensions.tasks.locomotion.tracking._training.learning import (
        online,
    )
    from embodichain.learning.optim import (
        build_ema,
        update_ema,
    )

    cfg = dict(
        enabled=True,
        decay=0.25,
        use_buffers=False,
        start_seconds=10.0,
        half_life_seconds=half_life,
    )
    actor = torch.nn.Linear(1, 1, bias=False)
    ema = build_ema(actor, decay=cfg["decay"], use_buffers=cfg["use_buffers"])
    clock = online.TrainingClock(100.0)

    def advance(now, value, skipped=False):
        actor.weight.detach().fill_(value)
        update_ema(
            ema,
            actor,
            skipped=skipped,
            decay=None if skipped else clock.decay(cfg, now),
        )

    advance(101.0, 1)
    advance(109.0, 2)
    assert ema.module.weight.item() == 2
    monkeypatch.setattr(online, "time", SimpleNamespace(perf_counter=lambda: 109.5))
    state = clock.state_dict()
    clock = online.TrainingClock(1000.0)
    clock.load_state_dict(state)
    advance(1001.5, 200, skipped=True)
    advance(1002.5, 6)
    assert ema.n_averaged.item() == 3
    assert ema.module.weight.item() == pytest.approx(expected)
    assert actor.weight.item() == 6
    with pytest.raises(ValueError, match="wall clock"):
        clock.load_state_dict(dict(state, last_ema=10.0))


def test_tracking_profile_without_joint_naming_conventions(tmp_path, monkeypatch):
    """Bind an asymmetric three-axis test rig without changing the trainer."""
    from embodichain.extensions.robots import motion
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
    )

    folder = tmp_path / "vendor" / "test_rig"
    folder.mkdir(parents=True)
    (folder / "motion.yaml").write_text(
        "robot: Rig\nroot: base\njoint_names: [a, mid, b]\nrest: [0, 0, 0]\n"
    )
    (folder / "tracking.yaml").write_text(
        "torso: trunk\ntracked_links: [base, tip]\nscale: [1, 2, 1]\n"
        "drives: {stiffness: {a: 2, mid: 3, b: 2}}\n"
        "mirror_pairs: [[a,b]]\nnegated_joints: [a,b]\nabsolute_joints: [mid]\n"
    )
    monkeypatch.setattr(motion, "files", lambda _: tmp_path)
    profile = motion.load_tracking_profile("vendor/test_rig")
    mirror = Mirror(profile.reflection(), torch.device("cpu"))
    assert mirror.joints(torch.tensor([7.0, 8.0, 9.0])).tolist() == [-9, 8, -7]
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
    source = folder / "tracking.yaml"
    source.write_text(
        source.read_text().replace("mirror_pairs: [[a,b]]\nnegated_joints: [a,b]\n", "")
    )
    asymmetric = motion.load_tracking_profile("vendor/test_rig")
    assert asymmetric.reference_weights(False) == [1.0, 0.0, 1.0]
    with pytest.raises(ValueError, match="mirror_pairs"):
        asymmetric.reflection()


@pytest.mark.parametrize("poll", [1, 64])
def test_rollout_cannot_restart_a_terminal_clip(poll):
    """Exercise asynchronous endings, padded rows and an early diagnostic limit."""
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.rollout import (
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


def test_soft_budget_exports_one_complete_boundary(tmp_path):
    """Startup can already exceed the soft budget. Export a resumable policy."""
    result = run_loop(
        _Session(),
        tmp_path,
        {},
        target=20,
        save_every=0,
        eval_every=0,
        evaluate_final=True,
        cap=None,
        started_at=0.0,
        max_wall_seconds=1e-6,
    )
    assert result["iteration"] == 1 and result["budget_overrun_seconds"] > 0
    assert result["evaluation"]["reward"] == 1
    for name in ("latest.pt", "last.pt"):
        assert torch.load(tmp_path / name, weights_only=True)["num_updates"] == 1


def test_periodic_reports_survive_model_only_cycles(tmp_path):
    session = _Session()
    collect = session.update

    def model_only():
        record = collect()
        session.trainer.num_updates = 0
        return record

    session.update = model_only
    run_loop(
        session,
        tmp_path,
        {},
        target=2,
        save_every=0,
        eval_every=1,
        evaluate_final=False,
        cap=None,
    )
    for step in (1, 2):
        report = json.loads((tmp_path / f"eval_{step:06d}.json").read_text())
        assert (report["iteration"], report["update"]) == (step, 0)


def test_budget_stops_after_slow_periodic_checkpoint(tmp_path, monkeypatch):
    from embodichain.extensions.tasks.locomotion.tracking._training import loop

    session = _Session()
    elapsed = 1.0
    original = session.checkpoint

    def slow_save(path):
        nonlocal elapsed
        original(path)
        elapsed += 12

    session.checkpoint = slow_save
    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: elapsed))
    result = run_loop(
        session,
        tmp_path,
        {},
        target=10,
        save_every=1,
        eval_every=0,
        evaluate_final=True,
        cap=None,
        started_at=0,
        max_wall_seconds=10,
    )
    assert result["iteration"] == 1
    assert result["wall_seconds_to_export"] == 1
    assert result["budget_overrun_seconds"] == 0
    assert result["evaluation"]["complete"] == 1


def test_recipe_uses_verified_mirror_pairs_only():
    from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
        mirror_pairs,
    )

    split = SimpleNamespace(
        names=("a", "a_M", "b", "b_M", "c", "c_M", "d", "d_M"),
        groups=("a", "a", "b", "b", "c", "c2", "d", "d"),
        sources=("x", "x", "x", "y", "x", "x", "x", "x"),
        frames=(12, 12, 15, 15, 8, 8, 7, 9),
    )
    assert mirror_pairs(split).tolist() == [[0, 1]]


def test_tracking_value_bound_uses_task_reward_and_algorithm_discount():
    """Keep the return bound opt-in and derive it from the deployment."""
    from embodichain.extensions.tasks.locomotion.tracking._config import (
        compose,
        deployment,
        validate_recipe,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training import session

    for preset, method, expected in [
        ("blinkmimic", {}, 2.5),
        ("xmimic_v6", {}, 2.5),
        ("supermimic", {}, None),
        ("xmimic_v2", {}, None),
        ("blinkmimic", {"bound_critic": False}, None),
        ("xmimic_v2", {"bound_critic": True}, 2.5),
    ]:
        cfg = compose(
            dict(
                trainer=dict(gym_config=_deployment("g1")),
                algorithm=dict(cfg=dict(gamma=0.95)),
                workflow=dict(preset=preset, method=method),
            ),
            Path.cwd(),
        )
        gym = deployment(cfg).gym
        validate_recipe(cfg, gym)
        selected = session.algorithm_config(
            cfg["algorithm"],
            max_step_reward=(
                0.125 if cfg["workflow"]["method"]["bound_critic"] else None
            ),
        )
        assert selected["cfg"].get("value_upper_bound") == pytest.approx(expected)
        assert "value_upper_bound" not in cfg["algorithm"]["cfg"]
    gym["env"]["extensions"]["motion_tracking"]["task"] = {"reward_weights": [1.0] * 8}
    with pytest.raises(ValueError, match="nonpositive penalties"):
        validate_recipe(cfg, gym)


def test_exam_role_switch_cuts_before_refill_and_preserves_online_credit():
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        TrackingSession,
    )
    from embodichain.learning.dynamics import (
        OnlineModelBasedSchedule,
        OnlineModelBasedScheduleCfg,
    )

    events = []
    run = object.__new__(TrackingSession)
    run.env = SimpleNamespace(
        curriculum=SimpleNamespace(
            cfg=SimpleNamespace(kind="exam", exam_start=2, refill_on_exam=True)
        ),
        reset_exam_roles=lambda updates: torch.tensor([updates]),
    )
    run.schedule = OnlineModelBasedSchedule(
        OnlineModelBasedScheduleCfg(updates_per_collect=0.4)
    )
    run.replay = SimpleNamespace(
        capacity=3, truncate_episodes=lambda ids: events.append(ids.tolist())
    )

    def collect():
        events.append("row")
        return 8

    run.collect = collect
    for previous in (0, 1, 2, 3):
        run.schedule.policy_updates = previous + 1
        count = run._sync_exam_roles(previous, screened=previous == 3)
        assert count == (3 if previous == 1 else 0)
    assert events == [[2], "row", "row", "row", [4]]
    assert run.schedule.physical_transitions == 24 and run.schedule.prefill_steps == 3
    assert (
        run.schedule.iterations
        == run.schedule.credit
        == run.schedule.model_updates
        == 0
    )


def test_blink_second_generation_phases_and_checkpoint_average(tmp_path):
    from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
        Practice,
    )
    from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
        load_evaluation_state,
        LESSON_SCHEMA,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        TrackingSession,
    )
    from embodichain.extensions.tasks.locomotion.tracking._config import compose

    spec = dict(
        trainer={"gym_config": _deployment("g1")}, workflow={"preset": "blinkmimic"}
    )
    config = compose(spec, Path.cwd())
    flow = config["workflow"]
    assert config["algorithm"]["cfg"]["optimizer"]["learning_rate"] == pytest.approx(
        0.00064
    )
    assert flow["collections"] * flow["updates_per_collect"] == 6500
    method = flow["method"]
    assert (
        method["starts"]["exam_share"] == 0.9
        and method["starts"]["deployment_share"] == 0.25
    )
    assert method["screen"]["prefix_steps"] == 300 and method["screen"]["rotation"] == 8
    assert flow["task_options"]["task"]["imagined_contact_weight"] == 0.25
    assert flow["task_options"]["curriculum"]["refill_on_exam"]
    actor = torch.nn.Linear(1, 1, bias=False)
    actor.register_buffer("count", torch.tensor(10))
    clock = SimpleNamespace(policy_updates=0, iterations=0)
    policy = torch.nn.Module()
    policy.actor = actor
    policy.critic = torch.nn.Linear(1, 1)
    actor.obs_norm = torch.nn.Module()
    actor.obs_norm.register_buffer("mean", torch.zeros(1))
    ema = torch.optim.swa_utils.AveragedModel(actor)
    run = object.__new__(TrackingSession)
    run.workflow = flow
    run.env = SimpleNamespace(device="cpu", curriculum=None)
    run.policy = policy
    run.learning = SimpleNamespace(ema=ema)
    run.schedule = clock
    run.trainer = SimpleNamespace(num_updates=6500, num_skipped_updates=1)
    flow["method"]["starts"].update(deployment_share=0.0, exam_share=0.0)
    flow["method"]["screen"]["every"] = 0
    plan = Practice(flow, run.env)
    # Intervening updates and a skipped step on the boundary must be ignored.
    for i in range(34, 66):
        clock.policy_updates = 100 * i
        with torch.no_grad():
            actor.weight.fill_(-i)
            ema.module.weight.fill_(63 if i == 65 else i)
            ema.module.obs_norm.mean.fill_(i)
            ema.module.count.fill_(i)
        plan.snapshots.update(
            clock.policy_updates,
            lambda name: ema.module if name == "ema" else actor,
            skipped=i == 60,
        )
    ema.n_averaged.fill_(6499)
    run.practice = Practice(flow, run.env)
    run.practice.load_state_dict(plan.state_dict())
    result = run.evaluation_weights()
    # This five-snapshot sum distinguishes direct CPU division from the
    # reciprocal multiplication used by the FP32 CUDA policy export.
    expected = torch.tensor(40 + 45 + 50 + 55 + 63, dtype=torch.float32) * 0.2
    assert result["actor.weight"].item() == expected.item()
    assert result["actor.obs_norm.mean"].item() == 65
    assert result["actor.count"].item() == 65
    assert actor.weight.item() == -65
    torch.testing.assert_close(result["critic.bias"], policy.critic.bias)
    state = dict(
        schema=LESSON_SCHEMA,
        purpose="training",
        method="blinkmimic",
        run_id="test",
        num_updates=6500,
        schedule={"iterations": 16250},
        identity={"training": canonical_recipe(config)},
        gym_config={},
        config=config,
        trainer={"num_skipped_updates": 1},
        policy=policy.state_dict(),
        ema=ema.state_dict(),
        practice=plan.state_dict(),
    )
    path = tmp_path / "latest.pt"
    save_weights(path, state)
    default = load_evaluation_state(path)
    assert default["actor_source"] == "snapshots"
    torch.testing.assert_close(default["policy"], result, rtol=0, atol=0)
    for source, weight, count in (("live", -65, 10), ("ema", 63, 65)):
        selected = load_evaluation_state(path, actor=source)
        assert selected["actor_source"] == source
        assert selected["policy"]["actor.weight"].item() == weight
        assert selected["policy"]["actor.count"].item() == count
        assert canonical_recipe(selected["config"]) == state["identity"]["training"]
    save_weights(path, dict(state, purpose="evaluation", policy=result))
    for source in ("live", "ema"):
        with pytest.raises(ValueError, match="full training checkpoint"):
            load_evaluation_state(path, actor=source)
    ema.n_averaged.zero_()
    save_weights(path, dict(state, num_updates=1, ema=ema.state_dict()))
    with pytest.raises(ValueError, match="No successfully updated EMA"):
        load_evaluation_state(path, actor="ema")


def test_physical_progress_clock_triggers_only_on_measured_evidence():
    from embodichain.extensions.tasks.locomotion.tracking._training.practice import (
        Practice,
    )
    from embodichain.extensions.tasks.locomotion.tracking._config import compose

    flow = compose(
        dict(
            trainer=dict(gym_config=_deployment("rp1")),
            workflow=dict(
                preset="supermimic",
                task_options=dict(curriculum=dict(kind="review")),
                method=dict(
                    screen=dict(first=500, every=500, trigger="physical"),
                    lr_schedule=dict(adaptive=True, counter="policy_updates"),
                ),
            ),
        ),
        Path.cwd(),
    )["workflow"]
    evidence = iter([100, 94, 81])
    course = SimpleNamespace(
        active_clips=lambda: next(evidence),
        set_progress=lambda _: None,
        observe_screen=lambda risk, *args: risk,
    )
    env = SimpleNamespace(device="cpu", curriculum=course)
    plan = Practice(flow, env)
    flow["collections"] = 6000
    resumed = Practice(flow, env)
    assert resumed.clock.fallback == 1920
    resumed.load_state_dict(plan.state_dict())
    assert resumed.clock.fallback == 19200
    plan.screen = SimpleNamespace(
        run=lambda selected: SimpleNamespace(
            risk=torch.ones(200), practice_frame=torch.zeros(200, dtype=torch.long)
        )
    )

    def observe(updates, pending):
        return plan.after(
            updates, skipped=False, pending=pending, select=lambda _: None, model=None
        )

    assert not plan.needs_current_evidence(449)
    plan.wall_fallback = 0.0
    observe(449, 3)
    assert not plan.clock.t1 and not plan.clock.peak
    plan.wall_fallback = float("inf")
    for update in (450, 500, 550):
        assert plan.needs_current_evidence(update)
        observe(update, 0)
    assert (plan.clock.peak, plan.clock.t0, plan.clock.t1, plan.last_screen) == (
        100,
        500,
        550,
        500,
    )
    assert plan.clock.rate(550) == pytest.approx(3)
    assert plan.clock.rate(660) == pytest.approx(1)
    assert plan.clock.rate(1320) == pytest.approx(0.5)


def test_actor_ema_preserves_discrete_reflection_indices():
    from embodichain.learning.optim import (
        build_ema,
    )

    actor = torch.nn.Linear(4, 2)
    actor.register_buffer("permutation", torch.arange(3000), persistent=False)
    ema = build_ema(actor, use_buffers=True, decay=0.9)
    ema.update_parameters(actor)
    ema.update_parameters(actor)
    assert torch.equal(ema.module.permutation, actor.permutation)


@pytest.mark.parametrize("setpoint_history", [False, True])
def test_collector_publishes_setpoints_and_pre_reset_successors(setpoint_history):
    """Collect a terminal row and an unusable continuing row in one vector step."""
    from types import SimpleNamespace
    from embodichain.extensions.tasks.locomotion.tracking._training.collector import (
        TrackingCollector,
    )
    from embodichain.extensions.tasks.locomotion.tracking._world import build_replay

    def state(q):
        return dict(
            pos=torch.zeros(2, 3),
            rot=torch.eye(3).expand(2, 3, 3),
            v=torch.zeros(2, 3),
            w=torch.zeros(2, 3),
            q=torch.tensor(q).reshape(2, 1),
            qd=torch.zeros(2, 1),
        )

    def step(action):
        transition = dict(
            state=state([5.0, 6.0]),
            action=action,
            setpoint_action=action + 1,
            usable=torch.tensor([True, False]),
        )
        return (
            state([-1.0, 6.0]),
            torch.ones(2),
            torch.tensor([True, False]),
            torch.zeros(2, dtype=torch.bool),
            dict(transition=transition),
        )

    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        task=SimpleNamespace(
            dof=1, cfg=SimpleNamespace(setpoint_history=setpoint_history)
        ),
        curriculum=None,
        context_dim=1,
        step=step,
        policy_observation=lambda: torch.tensor([[2.0], [3.0]]),
        capture_transition_start=lambda: dict(
            state=state([0.0, 1.0]),
            frame=torch.arange(2),
            previous_action=torch.zeros(2, 1),
            context=torch.ones(2, 1),
        ),
    )
    replay = build_replay(
        env,
        SimpleNamespace(state_dim=20, cfg=SimpleNamespace(action_dim=1)),
        capacity=2,
        seed=0,
        record_actions=True,
    )
    collector = TrackingCollector(
        env,
        SimpleNamespace(
            actor=lambda obs: obs, update_actor_normalization=lambda obs: None
        ),
        replay,
        dict(
            action_noise=0.0,
            deterministic_fraction=1.0,
            execution=dict(compile_mode=None),
        ),
        None,
        None,
    )

    def failed_reader():
        assert replay.size == 0
        raise RuntimeError("model update failed")

    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        TrackingSession,
    )

    session = SimpleNamespace(
        collector=collector, first_call_seconds={}, phase_times={"collect": 0.0}
    )
    with pytest.raises(RuntimeError, match="model update failed"):
        TrackingSession.collect(session, before_publish=failed_reader)
    assert replay.size == collector.invalid_transitions == 0
    assert not collector.latest_collection
    assert collector.collect() == 2
    data = replay.state_dict()["data"]
    assert data["next_state"][0, :, 18].tolist() == [5.0, 6.0]
    assert data["action"][0, :, 0].tolist() == [3.0, 4.0]
    assert data["policy_action"][0, :, 0].tolist() == (
        [3.0, 4.0] if setpoint_history else [2.0, 3.0]
    )
    assert data["usable"][0].tolist() == [True, False]
    assert data["terminated"][0].tolist() == [True, False]
    assert collector.invalid_transitions == 1


def test_tied_world_dynamics_reflect_after_measured_fit_in_non_urdf_order() -> None:
    """A fixed child and a permuted policy order must not corrupt link channels."""
    from embodichain.compute.kinematics import TreeKinematics
    from embodichain.extensions.models.dynamics.rwm import (
        build_transition_model,
        KinematicWorldModelCfg,
        RWMFitter,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.learning.symmetry import (
        Mirror,
        TiedWorldModel,
    )

    names = ("left", "center", "right")
    urdf = '<robot name="fork"><link name="base"/><link name="fixed"/><joint name="f" type="fixed"><parent link="base"/><child link="fixed"/></joint>'
    for name, y in (("center", 0), ("left", 1), ("right", -1)):
        urdf += f'<link name="{name}"/><joint name="{name}" type="prismatic"><parent link="fixed"/><child link="{name}"/><origin xyz="0 {y} 0"/><axis xyz="0 1 0"/><limit lower="-3" upper="3"/></joint>'
    urdf += "</robot>"
    task = SimpleNamespace(kinematics=TreeKinematics(urdf, names))
    cpu = torch.device("cpu")
    mirror = Mirror(([2, 1, 0], [-1.0, -1.0, -1.0]), cpu)
    cfg = KinematicWorldModelCfg(
        joint_names=names,
        resting_position=(0.0,) * 3,
        hidden_dims=(16, 16),
        action_dim=3,
        context_dim=7,
    )
    model = build_transition_model(
        urdf,
        cfg,
        kind="structured",
        hidden_norm="rms",
        body_frame=True,
        drive_features=((0.5, 2.0, 0.2, 8.0),) * 3,
        device=cpu,
        substeps=4,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    tied = TiedWorldModel(model, mirror, task)
    tied.bind(optimizer)
    fit = RWMFitter.create(model, optimizer)
    fit.project_statistics = tied.normalize
    generator = torch.Generator().manual_seed(14)
    rand = lambda n: torch.randn(4, 2, n, generator=generator) * 0.1
    state = rand(24)
    state[..., 3:12] = torch.eye(3).flatten()
    target = state.clone()
    target[..., 12:] += rand(12)
    windows = dict(
        state=state,
        action=rand(3),
        context=rand(7),
        next_state=target,
        valid=torch.ones(4, 2, dtype=torch.bool),
    )
    for _ in range(2):
        fit.update(windows, update_normalization=True)
    prediction = lambda: model(
        state[:, 0], windows["action"][:, 0], windows["context"][:, 0]
    )
    windows["next_state"] = prediction().detach().clone()
    mirror.augment(windows, 4)
    torch.testing.assert_close(
        prediction(), windows["next_state"], atol=2e-6, rtol=1e-5
    )
