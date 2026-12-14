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

"""Check same-step reset, isolated rollout clocks and replay on real Gym scenes."""

from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

import pytest


@pytest.mark.subprocess_sim
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("kinematics", marks=pytest.mark.gpu),
        pytest.param("dynamics", marks=pytest.mark.gpu),
        "ndm",
    ],
)
def test_differentiable_gym_training(mode: str, tmp_path: Path) -> None:
    """Give NoRender its own process, independent of any existing renderer."""
    if mode == "dynamics":
        from dexsim.engine import newton_physics

        if not hasattr(newton_physics, "MuJoCoAdjointCfg"):
            pytest.skip("Requires a DexSim build with a MuJoCo adjoint.")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert result.returncode == 0 and "transition checks passed" in result.stdout, (
        result.stdout + result.stderr
    )


def _exercise(mode: str) -> None:
    import torch
    import yaml
    from embodichain.lab.gym.utils.registration import discover_task_packages, build_env
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.sim import SimulationManager
    from embodichain.learning.rl.train import train_from_config

    discover_task_packages()
    folder = (
        Path(__file__).resolve().parents[3]
        / "embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover"
    )
    suffix = ".fk" if mode == "kinematics" else ""
    config = yaml.safe_load((folder / f"env{suffix}.yaml").read_text())
    config.update(num_envs=2, max_episode_steps=3)
    env = build_env(config["id"], config_to_cfg(config))
    try:
        assert env.differentiation_spec.mode == mode
        env.reset(seed=11)
        clock = env.sim.spawn_result.get_simulation_step()
        action = torch.zeros((2, 3), device=env.device, requires_grad=True)
        env.step(action)
        env.reset(options={"reset_ids": [0]})
        obs, *_ = env.step(torch.zeros_like(action))
        (grad,) = torch.autograd.grad(obs[:, 0].sum(), action)
        assert grad[0].abs().sum() == 0 and grad[1, 0] > 0
        env.detach_state()
        final_action = torch.zeros_like(action, requires_grad=True)
        live, _, _, truncated, info = env.step(final_action)
        assert truncated.tolist() == [False, True]
        terminal = info["terminal_observation"]
        assert terminal.shape == live.shape == (2, 6)
        torch.testing.assert_close(terminal[0], live[0])
        assert env.elapsed_steps.tolist() == [2, 0]
        terminal[:, 0].sum().backward()
        assert (final_action.grad[:, 0] > 0).all()
        assert env.sim.spawn_result.get_simulation_step() == clock
    finally:
        env.close(exit_process=False)
    del env
    SimulationManager.flush_cleanup_queue()

    # The last block is shorter. Both a checkpoint boundary and a block
    # interior encounter a time limit during the rollout.
    config_path = Path.cwd() / "hover.yaml"
    config_path.write_text(yaml.safe_dump(config))
    recipe = yaml.safe_load((folder / f"agents/apg{suffix}.yaml").read_text())
    recipe["trainer"].update(
        gym_config=str(config_path),
        num_envs=2,
        iterations=1,
        update_horizon=7,
        segment_length=2,
    )
    recipe["policy"].update(
        name="actor_critic",
        critic={
            "type": "mlp",
            "network_cfg": {"hidden_sizes": [16], "activation": "tanh"},
        },
    )
    recipe["algorithm"]["name"] = "apg_actor_critic"
    recipe["algorithm"]["cfg"].update(critic_epochs=1, critic_minibatches=1)
    if mode == "dynamics":
        recipe["trainer"]["adversarial_dr"]["adv_warmup_updates"] = 0
    results = []
    for rollout_mode in ("complete", "checkpointed_bptt"):
        recipe["trainer"]["rollout_mode"] = rollout_mode
        recipe_path = Path.cwd() / "train.yaml"
        recipe_path.write_text(yaml.safe_dump(recipe))
        summary = train_from_config(str(recipe_path))
        assert summary["global_step"] == 14
        metrics = summary["last_train_metrics"]
        assert metrics["train/skipped_update"] == 0
        if mode == "dynamics":
            assert metrics["train/adv_dr/steps_taken"] == 1
        results.append(metrics)
        SimulationManager.flush_cleanup_queue()
    for field in ("train/loss", "train/grad_norm", "train/critic_loss"):
        assert results[0][field] == pytest.approx(results[1][field], rel=1e-4, abs=1e-6)


def _exercise_nerd(work: Path) -> None:
    """Check NeRD history and gradients on an actual Scene without pretrained assets."""
    import torch
    from embodichain.lab.differentiation import DifferentiationCfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        RenderCfg,
        NewtonPhysicsCfg,
        RobotCfg,
        JointDrivePropertiesCfg,
    )
    from embodichain.lab.gym.envs import EmbodiedEnvCfg
    from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
    from embodichain.extensions.solvers.physics.nerd._binding import NeRDBinding
    from embodichain.extensions.models.dynamics.nerd import (
        NeRDModel,
        NeRDModelCfg,
        export_model,
    )
    from dexsim.engine.newton_physics import ProviderNewtonSolverCfg
    from embodichain.extensions.solvers.physics.nerd.provider import NeRDProvider

    class Cartpole(DifferentiableEnv):
        def _map_action(self, state, action):
            return {"joint_f": action.flatten()}

        def _observe(self, state, task):
            return state.physical["joint_q"].reshape(self.num_envs, 2)

        def _evaluate_transition(self, previous, action, successor, task):
            r = self._observe(successor, task)[:, 0]
            done = torch.zeros_like(r, dtype=torch.bool)
            return r, done, done, task, {}

    path = work / "cartpole.urdf"
    link = """<link name="{}"><inertial><mass value="1"/><inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.02"/></inertial>
    <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
    <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>"""
    path.write_text(
        '<robot name="cartpole"><link name="base"/>'
        + link.format("cart")
        + link.format("pole")
        + """
    <joint name="slider_to_cart" type="prismatic"><parent link="base"/><child link="cart"/><axis xyz="1 0 0"/><limit effort="10" velocity="5" lower="-1" upper="1"/></joint>
    <joint name="cart_to_pole" type="revolute"><parent link="cart"/><child link="pole"/><axis xyz="0 1 0"/><limit effort="10" velocity="5" lower="-3.14" upper="3.14"/></joint></robot>"""
    )
    robot = RobotCfg(
        uid="cartpole",
        fpath=str(path),
        build_pk_chain=False,
        joint_drive_props=JointDrivePropertiesCfg(
            drive_type="none", stiffness=0.0, damping=0.0
        ),
    )
    dt = 1 / 60

    def make(solver):
        return SimulationManagerCfg(
            headless=True,
            render_cfg=RenderCfg(renderer="no-render"),
            enable_ground_plane=False,
            arena_space=0.0,
            num_envs=2,
            physics_cfg=NewtonPhysicsCfg(
                device="cpu",
                physics_dt=dt,
                num_substeps=1,
                requires_grad=True,
                collision_cfg=None,
                solver_cfg=solver,
            ),
        )

    # Derive the test export signature from the exact prepared robot.
    sim = SimulationManager(make({"solver_type": "semi_implicit"}))
    try:
        sim.add_robot(robot)
        sim.prepare()
        meta = NeRDBinding.from_metadata(
            dict(sim.spawn_result.dynamics_metadata()), "cartpole"
        ).metadata(dt)
    finally:
        sim.destroy(exit_process=False)
    SimulationManager.flush_cleanup_queue()
    torch.manual_seed(7)
    net = NeRDModel(
        NeRDModelCfg(
            input_dims={"states_embedding": 4, "joint_f": 2},
            output_dim=4,
            n_embd=12,
            n_head=3,
            n_layer=1,
            history_length=3,
            block_size=3,
            head_hidden_dims=(8,),
            attention_backend="math",
        )
    )
    export_model(work / "export", net, meta)
    solver = ProviderNewtonSolverCfg(
        provider_factory=NeRDProvider, options={"checkpoint": str(work / "export")}
    )
    env = Cartpole(
        EmbodiedEnvCfg(
            num_envs=2,
            sim_cfg=make(solver),
            robot=robot,
            sim_steps_per_control=1,
            differentiation=DifferentiationCfg(mode="ndm"),
        )
    )
    try:
        env.reset()
        action = torch.full((2, 2), 0.1, requires_grad=True)
        env.step(action)
        env.reset(options={"reset_ids": [0]})
        assert env._state.valid_history_lengths.tolist() == [0, 1]
        env.step(torch.zeros_like(action))[1].sum().backward()

        assert action.grad[0].abs().sum() == 0 and action.grad[1].abs().sum() > 0

    finally:
        env.close(exit_process=False)


if __name__ == "__main__":
    if sys.argv[1] == "ndm":
        _exercise_nerd(Path.cwd())
    else:
        _exercise(sys.argv[1])
    print("transition checks passed")
