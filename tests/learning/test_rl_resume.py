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

from __future__ import annotations

import json
import random
from copy import deepcopy
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from embodichain.learning.rl.algo import build_algo
from embodichain.learning.checkpoint import atomic_write
from embodichain.learning.rl.checkpoint import _resolve_resume
from embodichain.learning.rl.policies import ActorCritic
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.learning.rl.train import (
    _checkpoint_context,
    _configure_checkpoints,
    _save_final_checkpoint,
    cli,
    parse_args,
    train_from_config,
)
from embodichain.learning.rl.utils.trainer import Trainer
from embodichain.extensions.tasks.classic_control.point_mass import PointMassEnv


def _export_prepared_policy_resource(env, config, config_dir):
    """Configured exporter fixture using the initialized policy environment."""
    assert env.cfg.task_program_execution == "policy"
    (config_dir / "prepared-resource.bin").write_bytes(env.prepared_resource)
    env.export_calls += 1
    return config


def _trainer(
    directory: Path, algorithm: str = "ppo", scheduler: dict | None = None, **cfg
) -> Trainer:
    env = PointMassEnv(num_envs=4, max_episode_steps=4)
    policy = ActorCritic(
        14,
        2,
        torch.device("cpu"),
        torch.nn.Linear(14, 2),
        torch.nn.Linear(14, 1),
        actor_obs_normalization=True,
        critic_obs_normalization=True,
    )
    algo_cfg = dict(
        n_epochs=1, batch_size=8, optimizer=dict(name="adam", learning_rate=1e-3), **cfg
    )
    if scheduler is not None:
        algo_cfg["lr_scheduler"] = scheduler
    algo = build_algo(algorithm, algo_cfg, policy, torch.device("cpu"))
    return Trainer(
        policy,
        env,
        algo,
        buffer_size=4,
        writer=None,
        eval_freq=32,
        save_freq=32,
        checkpoint_dir=str(directory),
        exp_name="resume",
        use_wandb=False,
    )


def _assert_state_equal(first, second) -> None:
    if isinstance(first, torch.Tensor):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            _assert_state_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for a, b in zip(first, second):
            _assert_state_equal(a, b)
    else:
        assert first == second


def _attach_curriculum(trainer: Trainer, level: int) -> None:
    """Expose rank-local task state on the existing lightweight environment."""
    env = trainer.env
    env.levels = torch.full((env.num_envs,), level, dtype=torch.long)

    def validate(state):
        if state["levels"].shape != env.levels.shape:
            raise ValueError("Curriculum instance count differs")

    def load(state):
        validate(state)
        env.levels.copy_(state["levels"])

    env.get_training_state = lambda: {"levels": env.levels.clone()}
    env.validate_training_state = validate
    env.load_training_state = load


def test_v2_restores_environment_state_before_reset(tmp_path, monkeypatch):
    source = _trainer(tmp_path / "source")
    _attach_curriculum(source, 3)
    source.train(16)
    path = source.save_checkpoint()
    payload = torch.load(path, weights_only=True)
    assert payload["schema_version"] == 2
    assert len(payload["environment_state_by_rank"]) == 1
    restored = _trainer(tmp_path / "restored")
    _attach_curriculum(restored, 0)
    reset = restored.collector._reset_env

    def check_reset():
        torch.testing.assert_close(restored.env.levels, source.env.levels)
        return reset()

    monkeypatch.setattr(restored.collector, "_reset_env", check_reset)
    restored.load_checkpoint(path)
    _assert_state_equal(source.policy.state_dict(), restored.policy.state_dict())
    _assert_state_equal(source.algorithm.state_dict(), restored.algorithm.state_dict())
    restored.train(32)
    assert restored.num_updates == 2
    again = torch.load(restored.save_checkpoint(), weights_only=True)
    assert again["schema_version"] == 2
    _assert_state_equal(
        payload["environment_state_by_rank"], again["environment_state_by_rank"]
    )


@pytest.mark.parametrize("defect", ["rank_count", "instance_count", "loader"])
def test_environment_state_rejected_before_learning_state_changes(tmp_path, defect):
    source = _trainer(tmp_path / "source")
    _attach_curriculum(source, 3)
    source.train(16)
    payload = torch.load(source.save_checkpoint(), weights_only=True)
    restored = _trainer(tmp_path / "restored")
    _attach_curriculum(restored, 0)
    if defect == "rank_count":
        payload["environment_state_by_rank"] = []
    elif defect == "instance_count":
        payload["environment_state_by_rank"][0]["levels"] = torch.zeros(3)
    else:
        del restored.env.load_training_state
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    policy = deepcopy(restored.policy.state_dict())
    optimizer = deepcopy(restored.algorithm.state_dict())
    with pytest.raises(ValueError, match="[Ee]nvironment|[Cc]urriculum"):
        restored.load_checkpoint(path)
    _assert_state_equal(policy, restored.policy.state_dict())
    _assert_state_equal(optimizer, restored.algorithm.state_dict())
    assert restored.num_updates == 0
    assert not restored.env.levels.any()


def test_stateless_checkpoint_warns_for_stateful_environment(tmp_path):
    source = _trainer(tmp_path / "source")
    source.train(16)
    payload = torch.load(source.save_checkpoint(), weights_only=True)
    assert payload["environment_state_by_rank"] == [None]
    path = tmp_path / "stateless.pt"
    torch.save(payload, path)
    restored = _trainer(tmp_path / "restored")
    _attach_curriculum(restored, 0)
    with pytest.warns(UserWarning, match="environment training state"):
        restored.load_checkpoint(path)
    assert restored.num_updates == 1
    _assert_state_equal(source.policy.state_dict(), restored.policy.state_dict())


@pytest.mark.parametrize(
    "algorithm,scheduler",
    [
        ("ppo", None),
        ("grpo", dict(name="linear", kwargs=dict(total_iters=4))),
        ("ppo", dict(name="cosine", kwargs=dict(T_max=4))),
        ("grpo", dict(name="step", kwargs=dict(step_size=2, gamma=0.5))),
        ("ppo", dict(name="exponential", kwargs=dict(gamma=0.9))),
    ],
)
def test_restored_next_update_matches_fixed_rollout(tmp_path, algorithm, scheduler):
    torch.manual_seed(7)
    trainer = _trainer(tmp_path / "first", algorithm, scheduler)
    trainer.train(16)
    rollout = trainer.collector.collect(4, trainer.buffer.start_rollout()).clone()
    path = trainer.save_checkpoint()
    rng_expected = (random.random(), np.random.rand(), torch.rand(3))
    trainer.load_checkpoint(path)
    expected = trainer.algorithm.update(rollout)
    policy_expected = deepcopy(trainer.policy.state_dict())
    optimizer_expected = deepcopy(trainer.algorithm.state_dict())

    restored = _trainer(tmp_path / "second", algorithm, scheduler)
    restored.load_checkpoint(path)
    rng_actual = (random.random(), np.random.rand(), torch.rand(3))
    _assert_state_equal(rng_expected, rng_actual)
    # The baseline update starts at the checkpoint RNG, before the draws above.
    restored.load_checkpoint(path)
    actual = restored.algorithm.update(rollout)
    _assert_state_equal(expected, actual)
    _assert_state_equal(policy_expected, restored.policy.state_dict())
    _assert_state_equal(optimizer_expected, restored.algorithm.state_dict())
    assert restored.global_step == 16
    assert restored.num_updates == 1
    assert restored._next_eval_step == 32
    assert restored._next_save_step == 32


def test_resume_throughput_counts_only_new_steps(tmp_path, monkeypatch):
    import embodichain.learning.rl.utils.trainer as training

    trainer = _trainer(tmp_path / "first")
    trainer.train(16)
    path = trainer.save_checkpoint()
    restored = _trainer(tmp_path / "restored")
    clock = [200.0]
    monkeypatch.setattr(training.time, "time", lambda: clock[0])
    restored.load_checkpoint(path)
    assert restored.get_summary()["training_fps"] == 0
    update = restored.algorithm.update

    def timed_update(rollout):
        result = update(rollout)
        clock[0] += 2.0
        return result

    monkeypatch.setattr(restored.algorithm, "update", timed_update)
    summary = restored.train(48)
    assert summary["global_step"] == 48
    assert summary["num_updates"] == 3
    assert summary["training_fps"] == 8
    assert summary["last_train_metrics"]["charts/SPS"] == 8


def test_resume_trains_only_remaining_budget_and_restarts_schedule(tmp_path):
    trainer = _trainer(tmp_path / "first", scheduler=dict(name="linear"))
    trainer.train(16)
    path = trainer.save_checkpoint()
    original = deepcopy(trainer.algorithm.optimizer.state_dict()["state"])
    restored = _trainer(tmp_path / "second", scheduler=dict(name="linear"))
    restored.load_checkpoint(path)
    with pytest.raises(ValueError, match="resume-scheduler restart"):
        restored.train(48)
    restored.load_checkpoint(path, resume_scheduler="restart")
    assert restored.algorithm.current_learning_rate() == 1e-3
    _assert_state_equal(original, restored.algorithm.optimizer.state_dict()["state"])
    restored.train(48)
    assert restored.num_updates == 3
    assert restored.global_step == 48
    assert restored.algorithm._lr_scheduler_cfg.kwargs["total_iters"] == 2
    restarted = restored.save_checkpoint()
    again = _trainer(tmp_path / "third", scheduler=dict(name="linear"))
    again.load_checkpoint(restarted)
    _assert_state_equal(restored.algorithm.state_dict(), again.algorithm.state_dict())
    again.train(48)
    assert again.num_updates == 3


@pytest.mark.parametrize(
    "algorithm,scheduler,horizon_key,horizon",
    [
        ("grpo", dict(name="linear"), "total_iters", 2),
        ("ppo", dict(name="cosine"), "T_max", 2),
        ("ppo", dict(name="linear", kwargs=dict(total_iters=4)), "total_iters", 4),
        ("grpo", dict(name="cosine", kwargs=dict(T_max=4)), "T_max", 4),
        ("grpo", dict(name="step", kwargs=dict(step_size=2, gamma=0.5)), None, None),
    ],
)
def test_pending_scheduler_restart_survives_checkpoint_round_trip(
    tmp_path, algorithm, scheduler, horizon_key, horizon
):
    trainer = _trainer(tmp_path / "first", algorithm, scheduler)
    trainer.train(16)
    path = trainer.save_checkpoint()

    def restored(directory, checkpoint, **kwargs):
        # Match fresh-episode initialization; simulator state is not checkpointed.
        torch.manual_seed(7)
        result = _trainer(tmp_path / directory, algorithm, scheduler)
        result.load_checkpoint(checkpoint, **kwargs)
        return result

    direct = restored("direct", path, resume_scheduler="restart")
    direct.train(48)
    pending = restored("pending", path, resume_scheduler="restart")
    again = restored("again", pending.save_checkpoint())
    again.train(48)

    assert again.global_step == 48
    assert again.num_updates == 3
    if horizon_key is not None:
        assert again.algorithm._lr_scheduler_cfg.kwargs[horizon_key] == horizon
    _assert_state_equal(direct.algorithm.state_dict(), again.algorithm.state_dict())
    _assert_state_equal(direct.policy.state_dict(), again.policy.state_dict())


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda c: c.update(schema_version=999), "schema version"),
        (lambda c: c.pop("rng_by_rank"), "required fields"),
        (lambda c: c.pop("environment_state_by_rank"), "required fields"),
        (lambda c: c.pop("restart_schedule"), "required fields"),
        (lambda c: c.update(lr_scheduler_cfg=None), "scheduler configuration"),
        (lambda c: c["metadata"].update(environment="different"), "environment"),
        (
            lambda c: c["metadata"]["algorithm_config"].update(auxiliary_coef=0.5),
            "auxiliary_coef",
        ),
        (
            lambda c: c["metadata"]["algorithm_config"].pop("auxiliary_coef"),
            "auxiliary_coef",
        ),
        (lambda c: c.update(world_size=2), "world_size"),
        (lambda c: c.update(restart_schedule="false"), "restart_schedule"),
        (
            lambda c: c["metadata"]["policy_attributes"].update(
                actor_obs_groups=["different"]
            ),
            "actor_obs_groups",
        ),
    ],
)
def test_invalid_checkpoint_fails_before_policy_changes(tmp_path, mutation, match):
    trainer = _trainer(tmp_path)
    trainer.train(16)
    checkpoint = torch.load(trainer.save_checkpoint(), weights_only=True)
    mutation(checkpoint)
    path = tmp_path / "invalid.pt"
    torch.save(checkpoint, path)
    restored = _trainer(tmp_path / "restored")
    initial = deepcopy(restored.policy.state_dict())
    with pytest.raises(ValueError, match=match):
        restored.load_checkpoint(path)
    _assert_state_equal(initial, restored.policy.state_dict())


@pytest.mark.parametrize("version", [None, 1])
def test_old_checkpoint_schemas_are_rejected_before_mutation(tmp_path, version):
    trainer = _trainer(tmp_path / "ppo")
    trainer.train(16)
    checkpoint = torch.load(trainer.save_checkpoint(), weights_only=True)
    checkpoint["schema_version"] = version
    path = tmp_path / "unsupported.pt"
    torch.save(checkpoint, path)
    restored = _trainer(tmp_path / "restored")
    before = deepcopy(restored.policy.state_dict())
    with pytest.raises(ValueError, match="Unsupported checkpoint schema"):
        restored.load_checkpoint(path)
    _assert_state_equal(before, restored.policy.state_dict())


def _config(name: str) -> dict:
    actor = dict(type="mlp", network_cfg=dict(hidden_sizes=[8], activation="tanh"))
    cfg = dict(
        trainer=dict(
            exp_name=f"resume_{name}",
            learning_env=dict(name="PointMassRL", cfg=dict(max_episode_steps=4)),
            device="cpu",
            num_envs=4,
            iterations=1,
            buffer_size=4,
            segment_length=2,
            update_horizon=4,
            save_frequency_updates=1,
            enable_eval=False,
            use_wandb=False,
        ),
        policy=dict(
            name="actor_only" if name == "apg" else "actor_critic", actor=actor
        ),
        algorithm=dict(
            name=name,
            cfg=dict(optimizer=dict(name="adam", learning_rate=1e-3), batch_size=8),
        ),
    )
    if name != "apg":
        cfg["policy"].update(critic=actor, actor_obs_normalization=True)
        cfg["algorithm"]["cfg"].update(n_epochs=1)
    return cfg


@pytest.mark.parametrize(
    "algorithm,source", [("ppo", "file"), ("grpo", "latest"), ("apg", "best")]
)
def test_cli_contract_resumes_all_algorithms(tmp_path, monkeypatch, algorithm, source):
    monkeypatch.chdir(tmp_path)
    config = _config(algorithm)
    if source == "best":
        config["trainer"].update(
            enable_eval=True, eval_freq=16, num_eval_envs=2, num_eval_episodes=2
        )
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config))
    first = train_from_config(str(config_path))
    path = Path(first["latest_checkpoint_path"]).resolve()
    run = path.parents[1]
    manifest = RunManifest.load(run)
    assert manifest.select_checkpoint("latest")[1] == path
    if source == "best":
        assert manifest.checkpoints["best"] is not None
    config["trainer"]["iterations"] = 3
    config_path.write_text(json.dumps(config))
    if source == "file":
        second = train_from_config(str(config_path), resume=path)
    else:
        second = train_from_config(str(config_path), resume=source, run=run)
    assert second["global_step"] == 48
    assert second["num_updates"] == 3
    assert Path(second["latest_checkpoint_path"]).resolve().parents[1] != run


@pytest.mark.parametrize(
    "scheduler,horizon_key", [("linear", "total_iters"), ("cosine", "T_max")]
)
def test_cli_zero_update_resume_preserves_scheduler_restart(
    tmp_path, monkeypatch, scheduler, horizon_key
):
    monkeypatch.chdir(tmp_path)
    config = _config("ppo")
    config["algorithm"]["cfg"]["lr_scheduler"] = dict(name=scheduler)
    config_path = tmp_path / "train.json"

    def run(name, iterations, *args):
        config["trainer"].update(exp_name=name, iterations=iterations)
        config_path.write_text(json.dumps(config))
        cli(["--config", str(config_path), *args])
        manifests = list((tmp_path / "outputs").glob(f"{name}_*/run-manifest.json"))
        assert len(manifests) == 1
        path = RunManifest.load(manifests[0].parent).select_checkpoint()[1]
        return str(path), torch.load(path, weights_only=True)

    first, _ = run("first", 1)
    pending, payload = run(
        "pending", 1, "--resume", first, "--resume-scheduler", "restart"
    )
    assert payload["num_updates"] == 1
    assert payload["global_step"] == 16
    assert payload["lr_scheduler"] is None
    _, expected = run("direct", 3, "--resume", first, "--resume-scheduler", "restart")
    _, actual = run("resumed", 3, "--resume", pending)
    assert actual["num_updates"] == 3
    assert actual["global_step"] == 48
    assert actual["lr_scheduler_cfg"]["kwargs"][horizon_key] == 2
    assert actual["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0)
    for key in ("policy", "optimizer", "lr_scheduler", "lr_scheduler_cfg"):
        _assert_state_equal(expected[key], actual[key])


def _saved_run(run: Path) -> Trainer:
    trainer = _trainer(run / "checkpoints")
    _configure_checkpoints(
        trainer,
        _config("ppo"),
        "train.json",
        run,
        gym_config="gym.json",
        gym_data={"id": "test"},
    )
    trainer.train(16)
    trainer.best_eval_value = 2.5
    trainer.best_checkpoint_path = str(run / "checkpoints" / "best.pt")
    trainer.save_checkpoint(trainer.best_checkpoint_path)
    trainer.train(32)
    return trainer


@pytest.mark.parametrize("role", ["latest", "best"])
def test_resume_selector_requires_only_selected_file(tmp_path, role):
    run = tmp_path / "source"
    _saved_run(run)
    manifest = RunManifest.load(run)
    selected = manifest.checkpoints[role]
    other = manifest.checkpoints["best" if role == "latest" else "latest"]
    other.unlink()
    for path in manifest.configs.values():
        path.unlink()
    assert _resolve_resume(role, run) == selected
    with pytest.raises(FileNotFoundError):
        RunManifest.load(run)


@pytest.mark.parametrize("role", ["latest", "best"])
@pytest.mark.parametrize("missing", ["manifest", "entry", "file"])
def test_resume_selector_never_substitutes_another_file(tmp_path, role, missing):
    run = tmp_path / "source"
    _saved_run(run)
    manifest_path = run / "run-manifest.json"
    manifest = RunManifest.load(run)
    if missing == "manifest":
        manifest_path.unlink()
    elif missing == "entry":
        data = json.loads(manifest_path.read_text())
        data["checkpoints"][role] = None
        manifest_path.write_text(json.dumps(data))
    else:
        manifest.checkpoints[role].unlink()
    with pytest.raises(FileNotFoundError, match="manifest|checkpoint"):
        _resolve_resume(role, run)


def test_resume_selector_rejects_path_escape_when_file_checks_are_deferred(tmp_path):
    run = tmp_path / "source"
    _saved_run(run)
    manifest_path = run / "run-manifest.json"
    data = json.loads(manifest_path.read_text())
    data["checkpoints"]["latest"] = "../outside.pt"
    manifest_path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="escapes the run"):
        _resolve_resume("latest", run)


@pytest.mark.parametrize("role", ["latest", "best"])
def test_corrupt_selected_checkpoint_fails_before_mutation(tmp_path, role):
    run = tmp_path / "source"
    _saved_run(run)
    manifest = RunManifest.load(run)
    selected = manifest.checkpoints[role]
    selected.write_bytes(b"")
    restored = _trainer(tmp_path / "restored")
    initial = deepcopy(restored.policy.state_dict())
    with pytest.raises(EOFError):
        restored.load_checkpoint(_resolve_resume(role, run))
    _assert_state_equal(initial, restored.policy.state_dict())
    assert restored.num_updates == 0


def test_v2_checkpoint_restores_without_source_run_or_best_copy(tmp_path):
    run = tmp_path / "source"
    trainer = _saved_run(run)
    manifest = RunManifest.load(run)
    portable = tmp_path / "portable.pt"
    manifest.checkpoints["latest"].replace(portable)
    manifest.checkpoints["best"].unlink()
    for path in manifest.configs.values():
        path.unlink()
    (run / "run-manifest.json").unlink()
    restored = _trainer(tmp_path / "restored")
    with pytest.warns(UserWarning, match="CLI configuration context"):
        restored.load_checkpoint(portable)
    assert restored.best_eval_value == trainer.best_eval_value
    assert restored.best_checkpoint_path is None
    _assert_state_equal(trainer.algorithm.state_dict(), restored.algorithm.state_dict())
    restored.save_checkpoint()
    assert len(list((tmp_path / "restored").glob("*.pt"))) == 1
    restored.train(48)
    assert restored.num_updates == 3


@pytest.mark.parametrize(
    "operation,missing",
    [
        ("periodic", "manifest"),
        ("periodic", "train"),
        ("periodic", "latest"),
        ("final", "gym"),
        ("final", "best"),
    ],
)
def test_deleted_run_artifact_fails_before_write_or_final_reuse(
    tmp_path, monkeypatch, operation, missing
):
    import embodichain.learning.rl.checkpoint as checkpoints

    run = tmp_path / "source"
    trainer = _saved_run(run)
    manifest = RunManifest.load(run)
    paths = {
        "manifest": run / "run-manifest.json",
        **manifest.configs,
        **manifest.checkpoints,
    }
    removed = paths[missing]
    removed.unlink()
    before = set(run.rglob("*"))

    def unexpected_write(*args, **kwargs):
        pytest.fail("Missing artifacts must be detected before writing a checkpoint")

    monkeypatch.setattr(checkpoints, "atomic_write", unexpected_write)
    with pytest.raises(FileNotFoundError) as failure:
        if operation == "periodic":
            trainer.train(64)
        else:
            _save_final_checkpoint(trainer)
    assert str(removed) in str(failure.value)
    assert not removed.exists()
    assert set(run.rglob("*")) == before


def test_unreferenced_checkpoint_deletion_does_not_block_active_run(tmp_path):
    run = tmp_path / "source"
    trainer = _saved_run(run)
    old_latest = Path(trainer.latest_checkpoint_path)
    trainer.train(64)
    old_latest.unlink()
    trainer.train(96)
    _save_final_checkpoint(trainer)
    assert trainer.num_updates == 6
    assert RunManifest.load(run).checkpoints["latest"].is_file()


@pytest.mark.parametrize("algorithm", ["ppo", "grpo", "apg"])
def test_cli_and_public_trainer_checkpoints_interoperate(
    tmp_path, monkeypatch, algorithm
):
    from embodichain.learning.rl.differentiable_trainer import (
        DifferentiableTrainer,
        DifferentiableTrainerCfg,
    )
    from embodichain.learning.rl.runtime import build_learning_policy_runtime

    monkeypatch.chdir(tmp_path)
    config = _config(algorithm)
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config))
    first = train_from_config(str(config_path))
    runtime = build_learning_policy_runtime(
        config, num_envs=4, device=torch.device("cpu")
    )
    algo = build_algo(
        algorithm, config["algorithm"]["cfg"], runtime.policy, torch.device("cpu")
    )
    if algorithm == "apg":
        trainer = DifferentiableTrainer(
            DifferentiableTrainerCfg(segment_length=2, update_horizon=4),
            runtime.env,
            runtime.policy,
            algo,
        )
    else:
        trainer = Trainer(
            runtime.policy,
            runtime.env,
            algo,
            buffer_size=4,
            writer=None,
            eval_freq=0,
            save_freq=0,
            checkpoint_dir=str(tmp_path / "api"),
            exp_name="api",
            use_wandb=False,
        )
    try:
        with pytest.warns(UserWarning, match="CLI configuration context"):
            trainer.load_checkpoint(first["latest_checkpoint_path"])
        trainer.train(32)
        api_path = trainer.save_checkpoint(tmp_path / "api.pt")
    finally:
        runtime.close()
    config["trainer"]["iterations"] = 3
    config_path.write_text(json.dumps(config))
    with pytest.warns(UserWarning, match="CLI configuration context"):
        resumed = train_from_config(str(config_path), resume=api_path)
    assert resumed["global_step"] == 48
    assert resumed["num_updates"] == 3


def test_periodic_saves_reuse_frozen_configs_and_final_checkpoint(
    tmp_path, monkeypatch
):
    import embodichain.learning.rl.train as training

    monkeypatch.chdir(tmp_path)
    config = _config("ppo")
    config["trainer"]["iterations"] = 2
    config["notes"] = {"recorded_at": date(2026, 10, 20), "tags": {"resume", "cpu"}}
    config_path = tmp_path / "train.yaml"
    config_path.write_text(yaml.safe_dump(config))
    collect = Trainer._collect_rollout
    atomic_write = training.atomic_write
    snapshot_writes = []
    checkpoint_writes = []
    save = Trainer.save_checkpoint

    def record_snapshot(path, write):
        snapshot_writes.append(Path(path))
        return atomic_write(path, write)

    def remove_source_after_first_update(self):
        if self.num_updates == 1:
            config_path.unlink()
        return collect(self)

    def record_checkpoint(self, path=None):
        checkpoint_writes.append(self.num_updates)
        return save(self, path)

    monkeypatch.setattr(training, "atomic_write", record_snapshot)
    monkeypatch.setattr(Trainer, "_collect_rollout", remove_source_after_first_update)
    monkeypatch.setattr(Trainer, "save_checkpoint", record_checkpoint)
    result = train_from_config(str(config_path))
    run = Path(result["latest_checkpoint_path"]).resolve().parents[1]
    manifest = RunManifest.load(run)
    assert yaml.safe_load(manifest.configs["train"].read_text()) == config
    assert len(snapshot_writes) == 1
    assert checkpoint_writes == [1, 2]
    assert len(list((run / "checkpoints").glob("*.pt"))) == 2

    config_path.write_text(yaml.safe_dump(config))
    unchanged = train_from_config(str(config_path), resume="latest", run=run)
    assert unchanged["num_updates"] == 2
    assert Path(unchanged["latest_checkpoint_path"]).resolve().parents[1] != run
    assert checkpoint_writes == [1, 2, 2]


def test_periodic_manifest_survives_interrupted_update(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config("ppo")
    config["trainer"]["iterations"] = 3
    path = tmp_path / "train.json"
    path.write_text(json.dumps(config))
    original = Trainer._collect_rollout

    def interrupt_second(self):
        if self.num_updates == 1:
            raise KeyboardInterrupt
        return original(self)

    monkeypatch.setattr(Trainer, "_collect_rollout", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        train_from_config(str(path))
    manifests = list((tmp_path / "outputs").glob("*/run-manifest.json"))
    assert len(manifests) == 1
    checkpoint = RunManifest.load(manifests[0].parent).select_checkpoint()[1]
    payload = torch.load(checkpoint, weights_only=True)
    assert payload["global_step"] == 16
    assert payload["num_updates"] == 1


def test_atomic_write_preserves_previous_contents_on_error(tmp_path):
    path = tmp_path / "checkpoint"
    path.write_bytes(b"complete")

    def broken(stream):
        stream.write(b"incomplete")
        raise OSError("injected failure")

    with pytest.raises(OSError, match="injected"):
        atomic_write(path, broken)
    assert path.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "args",
    [
        ["--resume", "latest"],
        ["--run", "run"],
        ["--resume", "file.pt", "--run", "run"],
        ["--resume-scheduler", "restart"],
    ],
)
def test_cli_rejects_invalid_resume_arguments(args):
    with pytest.raises(SystemExit):
        parse_args(["--config", "train.yaml", *args])


def test_scheduler_validation_does_not_mutate_policy(tmp_path):
    trainer = _trainer(
        tmp_path, scheduler=dict(name="linear", kwargs=dict(total_iters=4))
    )
    trainer.train(16)
    payload = torch.load(trainer.save_checkpoint(), weights_only=True)
    payload["lr_scheduler_cfg"]["name"] = "unknown"
    path = tmp_path / "bad-scheduler.pt"
    torch.save(payload, path)
    restored = _trainer(
        tmp_path / "new", scheduler=dict(name="linear", kwargs=dict(total_iters=4))
    )
    original = deepcopy(restored.policy.state_dict())
    with pytest.raises(ValueError, match="Unsupported lr_scheduler"):
        restored.load_checkpoint(path)
    _assert_state_equal(original, restored.policy.state_dict())


def test_cli_rejects_changed_environment_and_policy_semantics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config("ppo")
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config))
    first = train_from_config(str(config_path))
    for changed, match in [
        (
            lambda cfg: cfg["trainer"]["learning_env"]["cfg"].update(
                max_episode_steps=8
            ),
            "learning_env",
        ),
        (
            lambda cfg: cfg["policy"]["actor"]["network_cfg"].update(activation="relu"),
            "modules|context.policy",
        ),
    ]:
        candidate = deepcopy(config)
        changed(candidate)
        config_path.write_text(json.dumps(candidate))
        with pytest.raises(ValueError, match=match):
            train_from_config(str(config_path), resume=first["latest_checkpoint_path"])


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_checks_training_events_but_allows_evaluation_output_changes(
    tmp_path, legacy
):
    """Enabled training events change the task even outside the Gym declaration."""
    config = _config("ppo")
    config["trainer"]["events"] = {
        "train": {
            "randomize": {"func": "randomize", "interval_step": 2},
            "clamp": {"func": "clamp", "interval_step": 2},
        },
        "eval": {"video": {"func": "record_camera_data", "params": {}}},
    }
    gym_config = {"id": "EmbodiedEnv-v1"}
    run = tmp_path / "source"
    source = _trainer(run / "checkpoints")
    _configure_checkpoints(
        source, config, "train.json", run, gym_config="gym.json", gym_data=gym_config
    )
    source.train(16)
    path = source.save_checkpoint()
    if legacy:
        payload = torch.load(path, weights_only=True)
        del payload["metadata"]["context"]["train_events"]
        torch.save(payload, path)
    restored = _trainer(tmp_path / "restored")
    candidate = deepcopy(config)
    candidate["trainer"]["events"]["eval"]["video"]["params"]["save_path"] = "new"
    restored._checkpoint_context = _checkpoint_context(candidate, gym_config)
    restored.load_checkpoint(path)
    assert restored.global_step == source.global_step

    changed_interval = deepcopy(config["trainer"]["events"]["train"])
    changed_interval["randomize"]["interval_step"] = 3
    reordered = dict(reversed(config["trainer"]["events"]["train"].items()))
    for events in ({}, changed_interval, reordered):
        incompatible = _trainer(tmp_path / "incompatible")
        candidate["trainer"]["events"]["train"] = events
        incompatible._checkpoint_context = _checkpoint_context(candidate, gym_config)
        before = deepcopy(incompatible.policy.state_dict())
        with pytest.raises(ValueError, match="train_events"):
            incompatible.load_checkpoint(path)
        _assert_state_equal(before, incompatible.policy.state_dict())


@pytest.mark.parametrize("suffix,eventful", [(".json", True), (".yaml", False)])
def test_legacy_native_checkpoint_migrates_history_and_then_restores_portably(
    tmp_path, suffix, eventful
):
    config = _config("ppo")
    if eventful:
        config["trainer"]["events"] = {
            "train": {"randomize": {"func": "randomize", "interval_step": 2}}
        }
    gym_config = {"id": "EmbodiedEnv-v1"}
    run = tmp_path / "source"
    source = _trainer(run / "checkpoints")
    _configure_checkpoints(
        source,
        config,
        f"train{suffix}",
        run,
        gym_config=f"gym{suffix}",
        gym_data=gym_config,
    )
    source.train(16)
    path = source.save_checkpoint()
    payload = torch.load(path, weights_only=True)
    del payload["metadata"]["context"]["train_events"]
    torch.save(payload, path)
    source.train(32)
    manifest = RunManifest.load(run)
    assert Path(path) not in manifest.checkpoints.values()

    restored = _trainer(tmp_path / "restored")
    restored._checkpoint_context = _checkpoint_context(config, gym_config)
    restored.load_checkpoint(path)
    assert restored.global_step == 16
    _assert_state_equal(payload["policy"], restored.policy.state_dict())
    migrated = restored.save_checkpoint()
    migrated_payload = torch.load(migrated, weights_only=True)
    assert migrated_payload["metadata"]["context"]["train_events"] == (
        config["trainer"].get("events", {}).get("train", {})
    )

    for snapshot in manifest.configs.values():
        snapshot.unlink()
    (run / "run-manifest.json").unlink()
    portable = _trainer(tmp_path / "portable")
    portable._checkpoint_context = _checkpoint_context(config, gym_config)
    portable.load_checkpoint(migrated)
    assert portable.global_step == restored.global_step
    _assert_state_equal(restored.policy.state_dict(), portable.policy.state_dict())


@pytest.mark.parametrize("failure", ["manifest", "train", "context", "gym"])
def test_legacy_native_checkpoint_requires_matching_source_before_mutation(
    tmp_path, failure
):
    config = _config("ppo")
    config["trainer"]["events"] = {
        "train": {"randomize": {"func": "randomize", "interval_step": 2}}
    }
    gym_config = {"id": "EmbodiedEnv-v1"}
    run = tmp_path / "source"
    source = _trainer(run / "checkpoints")
    _configure_checkpoints(
        source, config, "train.json", run, gym_config="gym.json", gym_data=gym_config
    )
    source.train(16)
    path = source.save_checkpoint()
    payload = torch.load(path, weights_only=True)
    del payload["metadata"]["context"]["train_events"]
    torch.save(payload, path)
    manifest = RunManifest.load(run)
    if failure == "manifest":
        (run / "run-manifest.json").unlink()
    elif failure == "train":
        manifest.configs["train"].unlink()
    elif failure == "context":
        changed = deepcopy(config)
        changed["policy"]["actor"]["network_cfg"]["activation"] = "relu"
        manifest.configs["train"].write_text(json.dumps(changed))
    else:
        manifest.configs["gym"].write_text(json.dumps({"id": "DifferentEnv-v1"}))

    # An empty current declaration cannot establish that the legacy run had no
    # events: it must not bypass missing-source validation.
    config["trainer"]["events"]["train"] = {}
    restored = _trainer(tmp_path / "restored")
    restored._checkpoint_context = _checkpoint_context(config, gym_config)
    before = deepcopy(restored.policy.state_dict())
    with pytest.raises(ValueError, match="Legacy native v2.*source run"):
        restored.load_checkpoint(path)
    _assert_state_equal(before, restored.policy.state_dict())
    assert restored.global_step == 0


@pytest.mark.parametrize("failure_stage", ["algorithm", "resume"])
def test_gym_setup_or_resume_error_closes_runtime_without_process_exit(
    tmp_path, monkeypatch, failure_stage
):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import embodichain.learning.rl.train as training

    config = _config("ppo")
    config["trainer"].pop("learning_env")
    config["trainer"]["gym_config"] = "gym.json"
    config_path = tmp_path / "train.json"
    config_path.write_text(json.dumps(config))
    source = tmp_path / "source.pt"
    source.touch()
    components = _trainer(tmp_path / "components")
    sim_cfg = SimpleNamespace(
        headless=True,
        render_cfg=SimpleNamespace(renderer="hybrid"),
        device="cpu",
    )
    runtime = SimpleNamespace(
        env=components.env,
        policy=components.policy,
        gym_config_path=tmp_path / "gym.json",
        gym_config={"id": "PointMassRL"},
        env_cfg=SimpleNamespace(num_envs=4, sim_cfg=sim_cfg),
        close=Mock(),
    )
    monkeypatch.setattr(
        training, "build_gym_policy_runtime", lambda *args, **kwargs: runtime
    )

    def incompatible(self, path, **kwargs):
        raise ValueError("incompatible resume configuration")

    if failure_stage == "algorithm":
        monkeypatch.setattr(
            training,
            "build_algo",
            Mock(side_effect=ValueError("incompatible resume configuration")),
        )
    else:
        monkeypatch.setattr(Trainer, "load_checkpoint", incompatible)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="incompatible resume"):
        train_from_config(str(config_path), resume=source)
    runtime.close.assert_called_once_with()


def test_cli_propagates_resume_error(monkeypatch):
    import embodichain.learning.rl.train as training
    from embodichain.lab.gym.utils import registration

    def incompatible(*args, **kwargs):
        raise ValueError("incompatible resume configuration")

    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(training, "train_from_config", incompatible)
    with pytest.raises(ValueError, match="incompatible resume"):
        training.cli(["--config", "train.json", "--resume", "source.pt"])


@pytest.mark.parametrize("legacy", [False, True])
def test_componentized_gym_snapshot_reloads_after_source_components_are_removed(
    tmp_path, monkeypatch, legacy
):
    from embodichain.lab.gym.utils.gym_utils import (
        config_to_cfg,
        DEFAULT_MANAGER_MODULES,
    )

    source = tmp_path / "source"
    source.mkdir()
    robot_file = source / "robot.urdf"
    robot_file.write_text("""<robot name="snapshot">
      <link name="base"/><link name="first"/><link name="second"/>
      <joint name="joint_0" type="revolute"><parent link="base"/>
        <child link="first"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
      <joint name="joint_1" type="revolute"><parent link="first"/>
        <child link="second"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
    </robot>""")
    environment = source / "environment.yaml"
    environment.write_text(
        yaml.safe_dump(
            {
                "environment_id": "snapshot",
                "physics": "default",
                "simulation": {},
                "env": {
                    "actions": {
                        "first": {
                            "func": "RelativeJointPositionAction",
                            "params": {"joint_names": ["joint_0"]},
                        },
                        "second": {
                            "func": "RelativeJointPositionAction",
                            "params": {"joint_names": ["joint_1"]},
                        },
                    }
                },
                "max_episode_steps": 17,
            }
        )
    )
    embodiment = source / "embodiment.yaml"
    embodiment.write_text(
        yaml.safe_dump(
            {
                "embodiment_id": "snapshot",
                "simulation": {
                    "uid": "SnapshotRobot",
                    "fpath": "./robot.urdf",
                },
                "sensor": [],
            }
        )
    )
    deployment = source / "task.yaml"
    gym_data = {
        "id": "EmbodiedEnv-v1",
        "environment": {"component": "environment.yaml"},
        "embodiment": {"component": "embodiment.yaml"},
    }
    deployment.write_text(yaml.safe_dump(gym_data))
    run = tmp_path / "run"
    run.mkdir()
    trainer = _trainer(run / "checkpoints")
    _configure_checkpoints(
        trainer,
        _config("ppo"),
        source / "train.yaml",
        run,
        gym_config=deployment,
        gym_data=gym_data,
    )
    trainer.train(16)
    checkpoint = trainer.save_checkpoint()
    if legacy:
        payload = torch.load(checkpoint, weights_only=True)
        del payload["metadata"]["context"]["train_events"]
        torch.save(payload, checkpoint)
    environment.unlink()
    embodiment.unlink()
    deployment.unlink()
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    snapshot = RunManifest.load(run).configs["gym"]
    frozen = yaml.safe_load(snapshot.read_text())
    assert "environment" not in frozen and "embodiment" not in frozen
    cfg = config_to_cfg(
        frozen, manager_modules=DEFAULT_MANAGER_MODULES, source_path=snapshot
    )
    assert cfg.max_episode_steps == 17
    assert cfg.robot.uid == "SnapshotRobot"
    assert cfg.robot.fpath == str(robot_file.resolve())
    assert gym_data["environment"]["component"] == "environment.yaml"
    restored = _trainer(tmp_path / "restored" / "checkpoints")
    _configure_checkpoints(
        restored,
        _config("ppo"),
        "train.yaml",
        tmp_path / "restored",
        gym_config=snapshot,
        gym_data=frozen,
    )
    restored.load_checkpoint(checkpoint)
    assert restored.global_step == 16
    assert restored._checkpoint_context["gym"] == gym_data
    restored.train(32)
    assert restored.global_step == 32
    assert restored.num_updates == 2

    changed = deepcopy(frozen)
    changed["max_episode_steps"] += 1
    reordered = deepcopy(frozen)
    assert list(reordered["env"]["actions"]) == ["first", "second"]
    reordered["env"]["actions"] = dict(reversed(reordered["env"]["actions"].items()))
    for name, candidate in (("parameter", changed), ("action_order", reordered)):
        incompatible = _trainer(tmp_path / name / "checkpoints")
        _configure_checkpoints(
            incompatible,
            _config("ppo"),
            "train.yaml",
            tmp_path / name,
            gym_config=snapshot,
            gym_data=candidate,
        )
        before = deepcopy(incompatible.policy.state_dict())
        with pytest.raises(ValueError, match="Incompatible checkpoint configuration"):
            incompatible.load_checkpoint(checkpoint)
        _assert_state_equal(before, incompatible.policy.state_dict())


def test_gym_snapshot_export_hook_runs_on_unwrapped_environment(tmp_path):
    from types import SimpleNamespace

    class AssetEnvironment:
        def export(self, env, frozen_config, config_dir):
            artifact = config_dir / "physical-asset.json"
            artifact.write_text('{"version": 4}')
            frozen_config.setdefault("env", {}).setdefault("extensions", {})[
                "physical_asset"
            ] = {"fpath": "./physical-asset.json"}
            return frozen_config

    gym_data = {"id": "test", "env": {}}
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    environment = AssetEnvironment()
    environment.cfg = SimpleNamespace(
        resource_export=FunctorCfg(func=environment.export)
    )
    trainer = SimpleNamespace(rank=0, env=SimpleNamespace(unwrapped=environment))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"snapshot fixture")
    _configure_checkpoints(
        trainer,
        _config("ppo"),
        "train.yaml",
        tmp_path,
        gym_config="gym.yaml",
        gym_data=gym_data,
    )
    trainer._checkpoint_callback(
        {"latest_checkpoint_path": str(checkpoint), "best_checkpoint_path": None}
    )
    manifest = RunManifest.load(tmp_path)
    frozen = yaml.safe_load(manifest.configs["gym"].read_text())
    reference = frozen["env"]["extensions"]["physical_asset"]["fpath"]
    artifact = manifest.configs["gym"].parent / reference
    assert json.loads(artifact.read_text()) == {"version": 4}
    assert gym_data == {"id": "test", "env": {}}
    assert trainer._checkpoint_context["gym"] == gym_data


@pytest.mark.parametrize("algorithm,expected_value_calls", [("ppo", 2), ("grpo", 1)])
def test_trainer_requests_timeout_bootstrap_only_when_algorithm_consumes_it(
    tmp_path, monkeypatch, algorithm, expected_value_calls
):
    from unittest.mock import Mock

    trainer = _trainer(tmp_path, algorithm=algorithm)
    get_value = Mock(wraps=trainer.policy.get_value)
    monkeypatch.setattr(trainer.policy, "get_value", get_value)
    rollout = trainer.collector.collect(4, trainer.buffer.start_rollout())
    assert get_value.call_count == expected_value_calls
    assert torch.isfinite(rollout["timeout_value"]).any().item() == (algorithm == "ppo")


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("export_resources", [False, True])
def test_saved_policy_task_program_reloads_from_unrelated_directory(
    tmp_path, monkeypatch, inline, export_resources
):
    from types import SimpleNamespace
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.utils._yaml import safe_load_yaml
    from embodichain.utils.config_paths import (
        resolve_component_path,
        resolve_config_path,
    )

    source = (
        Path(__file__).resolve().parents[2]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/stack_blocks_two/task.policy.cobotmagic.yaml"
    )
    raw = safe_load_yaml(source.read_text())
    if export_resources:
        environment_file = resolve_config_path(
            raw["environment"]["component"], base_dir=source.parent
        )
        component = safe_load_yaml(environment_file.read_text())
        component.setdefault("env", {})["resource_export"] = {
            "func": f"{__name__}:_export_prepared_policy_resource"
        }
        selected = tmp_path / "environment.yaml"
        selected.write_text(yaml.safe_dump(component))
        raw["environment"]["component"] = str(selected)
    if inline:
        for field in ("program", "integration", "execution_policy"):
            selected = raw["task_program"][field]
            selected = selected["component"] if isinstance(selected, dict) else selected
            path = (
                resolve_component_path(
                    selected, category="execution_policies", base_dir=source.parent
                )
                if field == "execution_policy"
                else resolve_config_path(selected, base_dir=source.parent)
            )
            raw["task_program"][field] = {"inline": safe_load_yaml(path.read_text())}
    original = deepcopy(raw)
    expected = config_to_cfg(raw, source_path=source, _register_env=False)
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = run / "checkpoint.pt"
    checkpoint.write_bytes(b"snapshot fixture")
    environment = SimpleNamespace(
        cfg=expected, prepared_resource=b"generated policy asset", export_calls=0
    )
    trainer = SimpleNamespace(rank=0, env=environment)
    _configure_checkpoints(
        trainer,
        _config("ppo"),
        source.parent / "train.yaml",
        run,
        gym_config=source,
        gym_data=raw,
    )
    trainer._checkpoint_callback(
        {"latest_checkpoint_path": str(checkpoint), "best_checkpoint_path": None}
    )
    snapshot = RunManifest.load(run).configs["gym"]
    if export_resources:
        assert environment.export_calls == 1
        assert (
            snapshot.parent / "prepared-resource.bin"
        ).read_bytes() == environment.prepared_resource
        assert expected.resource_export is not None
    # A same-named invalid component must not shadow the original owner.
    (snapshot.parent / "env.policy.yaml").write_text("invalid: component")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    frozen = yaml.safe_load(snapshot.read_text())
    actual = config_to_cfg(frozen, source_path=snapshot, _register_env=False)
    assert actual.task_program_execution == "policy"
    assert actual.task_program_action_owners == expected.task_program_action_owners
    assert actual.task_program.program_id == expected.task_program.program_id
    assert actual.robot.uid == expected.robot.uid
    assert "embodiment" in frozen
    assert raw == original


def test_checkpoint_resume_ignores_non_semantic_episode_context_in_info(tmp_path):
    """Toggling or adding env.episode_context_in_info must keep checkpoints resumable."""
    run = tmp_path / "run"
    run.mkdir()
    pre_pr_gym = {"id": "FlatLocomotion-v1", "env": {"num_envs": 4}}
    trainer = _trainer(run / "checkpoints")
    _configure_checkpoints(
        trainer,
        _config("ppo"),
        "train.yaml",
        run,
        gym_config="env.yaml",
        gym_data=pre_pr_gym,
    )
    trainer.train(16)
    ckpt = trainer.save_checkpoint()

    for toggle in (False, True):
        updated_gym = {
            "id": "FlatLocomotion-v1",
            "env": {"num_envs": 4, "episode_context_in_info": toggle},
        }
        restored = _trainer(tmp_path / f"resume_{toggle}" / "checkpoints")
        _configure_checkpoints(
            restored,
            _config("ppo"),
            "train.yaml",
            tmp_path / f"resume_{toggle}",
            gym_config="env.yaml",
            gym_data=updated_gym,
        )
        restored.load_checkpoint(ckpt)
        assert restored.global_step == 16
        assert (
            "episode_context_in_info" not in restored._checkpoint_context["gym"]["env"]
        )

    # Also verify componentized / resource-exported runs whose frozen snapshot
    # differs from the source declaration and contains episode_context_in_info.
    from types import SimpleNamespace
    from embodichain.lab.gym.envs.managers.cfg import FunctorCfg

    def _export_snapshot_ext(_env, frozen_cfg, config_dir):
        (config_dir / "snapshot-ext.json").write_text('{"ok": true}')
        exported = deepcopy(frozen_cfg)
        exported.setdefault("env", {})["extensions"] = {
            "snapshot_ext": {"fpath": "snapshot-ext.json"}
        }
        return exported

    comp_run = tmp_path / "comp_run"
    comp_run.mkdir()
    from embodichain.utils.config_paths import resolve_config_path

    comp_root_path = (
        Path(__file__).resolve().parents[2]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/stack_blocks_two/task.policy.cobotmagic.yaml"
    )
    comp_raw = yaml.safe_load(comp_root_path.read_text())
    env_comp_file = resolve_config_path(
        comp_raw["environment"]["component"], base_dir=comp_root_path.parent
    )
    env_comp = yaml.safe_load(env_comp_file.read_text())
    env_comp.setdefault("env", {})["episode_context_in_info"] = False
    selected_env_comp = comp_run / "environment.yaml"
    selected_env_comp.write_text(yaml.safe_dump(env_comp))
    comp_raw = {
        "id": "FlatLocomotion-v1",
        "environment": {"component": str(selected_env_comp)},
    }

    comp_trainer = _trainer(comp_run / "checkpoints")
    comp_trainer.env.cfg = SimpleNamespace(
        resource_export=FunctorCfg(func=_export_snapshot_ext)
    )
    _configure_checkpoints(
        comp_trainer,
        _config("ppo"),
        comp_run / "train.yaml",
        comp_run,
        gym_config=comp_root_path,
        gym_data=comp_raw,
    )
    comp_trainer.train(16)
    comp_ckpt = comp_trainer.save_checkpoint()
    manifest = RunManifest.load(comp_run)
    frozen_snapshot = yaml.safe_load(manifest.configs["gym"].read_text())
    assert frozen_snapshot["env"]["episode_context_in_info"] is False
    assert "extensions" in frozen_snapshot["env"]

    for snapshot_toggle in (False, True):
        candidate_snapshot = deepcopy(frozen_snapshot)
        candidate_snapshot["env"]["episode_context_in_info"] = snapshot_toggle
        snap_restored = _trainer(
            tmp_path / f"snap_resume_{snapshot_toggle}" / "checkpoints"
        )
        _configure_checkpoints(
            snap_restored,
            _config("ppo"),
            manifest.configs["train"],
            tmp_path / f"snap_resume_{snapshot_toggle}",
            gym_config=manifest.configs["gym"],
            gym_data=candidate_snapshot,
        )
        snap_restored.load_checkpoint(comp_ckpt)
        assert snap_restored.global_step == 16

    tampered_snapshot = deepcopy(frozen_snapshot)
    tampered_snapshot["env"]["extensions"]["snapshot_ext"]["fpath"] = "tampered.json"
    bad_restored = _trainer(tmp_path / "snap_tampered" / "checkpoints")
    _configure_checkpoints(
        bad_restored,
        _config("ppo"),
        manifest.configs["train"],
        tmp_path / "snap_tampered",
        gym_config=manifest.configs["gym"],
        gym_data=tampered_snapshot,
    )
    with pytest.raises(ValueError, match="Incompatible checkpoint configuration"):
        bad_restored.load_checkpoint(comp_ckpt)


def test_checkpoint_resume_ignores_ppo_execution_toggles(tmp_path):
    """Toggling non-semantic PPOCfg compile_update or amp_dtype keeps checkpoints resumable."""
    trainer = _trainer(tmp_path / "run1")
    trainer.train(16)
    ckpt = trainer.save_checkpoint()

    restored = _trainer(tmp_path / "run2")
    restored.algorithm.cfg.compile_update = True
    restored.algorithm.cfg.amp_dtype = "bf16"
    restored.load_checkpoint(ckpt)
    assert restored.global_step == 16


@pytest.mark.parametrize("algorithm", ["ppo", "apg"])
@pytest.mark.parametrize("stop,steps", [(False, [32, 64, 80]), (True, [32])])
def test_checkpoint_decision_preserves_final_save_and_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    stop: bool,
    steps: list[int],
) -> None:
    monkeypatch.chdir(tmp_path)
    config = _config(algorithm)
    config["trainer"].update(iterations=5, save_frequency_updates=2)
    path = tmp_path / "train.json"
    path.write_text(json.dumps(config))
    seen = []

    def decide(checkpoint: Path, step: int) -> bool:
        run = RunManifest.load(checkpoint.parent.parent)
        assert run.checkpoints["latest"] == checkpoint
        assert torch.load(checkpoint, weights_only=True)["global_step"] == step
        seen.append(step)
        return stop

    result = train_from_config(str(path), stop_on_checkpoint=decide)
    assert seen == steps
    assert result["global_step"] == steps[-1]
