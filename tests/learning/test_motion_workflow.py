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


@pytest.mark.parametrize(
    ("robot", "recipe", "expected"),
    [("g1", "model_based", 5), ("h1", "model_based_full", 2)],
)
def test_cli_preserves_policy_update_target_and_workflow(
    tmp_path, monkeypatch, robot, recipe, expected
):
    """At 0.4 updates per collection, G1 needs five collections for two updates."""
    cfg = f"{_ROOT}/{robot}_motion/agents/{recipe}.yaml"
    dest = tmp_path / "run"
    if robot == "g1":
        from embodichain.extensions.tasks.locomotion.tracking._training import g1

        class Session:
            def __init__(self, config, folder, *, resume):
                assert resume is None
                assert (
                    config["trainer"]["num_envs"] == config["workflow"]["num_envs"] == 8
                )
                assert folder == dest

            def run(self, *, cap, target):
                return dict(cap=cap, target=target, method="rwm")

            def close(self):
                pass

        monkeypatch.setattr(g1, "MotionTraining", Session)
    else:
        from embodichain.extensions.tasks.locomotion.tracking._training import h1

        def launch(config, folder, *, updates, **kwargs):
            assert folder == dest and config["trainer"]["num_envs"] == 8
            return dict(
                cap=config["trainer"]["eval_cap"],
                target=updates,
                method=config["trainer"]["workflow"]["method"],
            )

        monkeypatch.setattr(h1, "train", launch)
    assert train_from_config(
        cfg, output=dest, updates=2, num_envs=8, eval_cap=32
    ) == dict(cap=32, target=expected, method="rwm")


def test_invalid_motion_budget_fails_before_allocation(tmp_path):
    run = tmp_path / "not-created"
    with pytest.raises(ValueError, match="budget"):
        train_from_config(
            f"{_ROOT}/g1_motion/agents/model_based.yaml", updates=81, output=run
        )
    with pytest.raises(ValueError, match="--wm-checkpoint"):
        train_from_config(
            f"{_ROOT}/g1_motion/agents/model_based_fixed_wm.yaml", output=run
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
    config = load_config(f"{_ROOT}/h1_motion/agents/model_based_full.yaml")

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
    config = load_config(f"{_ROOT}/g1_motion/agents/model_based.yaml")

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
    metrics.write_text('{"iteration": 1}' + ("\n" + tail if tail else ""))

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
    assert [(r.get("phase", "online"), r["iteration"]) for r in rows] == [
        ("online", 1),
        ("prefill", 1),
        ("online", 2),
    ]


@pytest.mark.parametrize("preset", ["env.newton.yaml", "env.dexuni.yaml"])
def test_g1_resume_sync_interval_respects_explicit_environment(tmp_path, preset):
    from embodichain.extensions.tasks.locomotion.tracking._training.g1 import _load_gym

    path = f"{_ROOT}/g1_motion/{preset}"
    saved = load_config(path)
    solver = saved["physics_config"]["solver_cfg"]
    options = solver.get("mujoco_options", solver)
    assert options["update_data_interval"] == 1
    custom = tmp_path / "explicit.json"
    custom.write_text(json.dumps(saved))

    options["update_data_interval"] = 0
    assert _load_gym(path, saved) == saved
    assert _load_gym(path, None) == load_config(custom)
    with pytest.raises(ValueError, match="update_data_interval.*saved=0.*current=1"):
        _load_gym(str(custom), saved)


def test_pretrained_h1_headless_control_steps(tmp_path, monkeypatch):
    """Dispatch a downloaded H1 run with a step cap and retain its Hub identity."""
    from embodichain.data.assets import policy_assets
    from embodichain.extensions.tasks.locomotion.tracking._training import (
        h1_runtime,
        evaluate_h1,
    )
    from embodichain.learning.rl.policy_evaluation.manifest import write_run_manifest

    model_id = "dexforce-h1-motion-rwm-newton"
    source = dict(
        model_id=model_id, revision="a" * 40, repo_id="DexForceAI/embodichain_model"
    )
    run = tmp_path / "bundle"
    run.mkdir()
    checkpoint = run / "checkpoint.pt"
    checkpoint.touch()
    recipe = load_config(f"{_ROOT}/h1_motion/agents/model_based_full.yaml")
    train = run / "train.json"
    train.write_text(json.dumps(recipe))
    write_run_manifest(run, train_config=train, latest_checkpoint=checkpoint)

    def download(name, *, cache_dir, revision):
        assert name == model_id and cache_dir == str(tmp_path)
        return run, source

    monkeypatch.setattr(policy_assets, "download_pretrained_policy", download)
    monkeypatch.setattr(
        h1_runtime, "make_env", lambda *a, **kw: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(h1_runtime, "load_policy", lambda env, path: path)
    monkeypatch.setattr(
        evaluate_h1, "evaluate", lambda env, policy, *, cap: dict(cap=cap)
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
