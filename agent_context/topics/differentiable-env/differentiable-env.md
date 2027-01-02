# Differentiable environments

[User guide and examples](../../../docs/source/overview/rl/model_based.md)
describe the two environment construction paths. Training consumes `DifferentiableEnvProtocol` and the optional immutable
`DifferentiationSpec` in `embodichain/learning/rl/env.py`. Keep Tensor
tasks independent of the Gym hierarchy. `embodichain/lab/differentiation.py`
defines `DifferentiationCfg` and `DiffPhysicsParamSpec` and re-exports
`DifferentiationSpec`. Keep these imports independent of Gym and simulation.
`embodichain/lab/sim/diff/_mujoco_parameters.py` binds the declared parameters
to functional MuJoCo dynamics. `embodichain/lab/sim/cfg/physics.py` aligns
explicit adjoint constraint capacities during solver configuration.
Transition source, episode lifecycle and temporal gradient strategy are
independent. Validate capabilities before collection.

## Functional Gym path

Registered `DifferentiableEnv(EmbodiedEnv)` tasks accept `env.differentiation`
through `config_to_cfg`. Use `physics: newton`, `requires_grad: true`, headless
NoRender and an explicit solver. The Gym host owns reset, observation, step,
and close. It calls `_setup_differentiation()` once after binding the functional
transition (and before the initial preview reset) so subclasses can cache
indices from `self.dynamics_view`
(`embodichain.lab.sim.diff.DifferentiableDynamicsView`) without reaching into
private DexSim/MuJoCo solver handles. It then invokes task hooks
`_initial_physical_state` (optional), `_initial_task_state`, `_map_action`,
`_observe` and `_evaluate_transition` on functional tensors, plus
`_functional_state_from_mujoco` for MuJoCo-coordinate resets. Setting
`graph_capture_mode = True` switches `_functional_step` to branchless on-device
`torch.where` auto-resets and skips host RNG copies so CUDA Graph mode
(`TruncatedBPTTStrategy(use_cuda_graph=True)` built on
`embodichain/utils/cuda_graph.py`) can capture full rollouts. Do not run live
controller writes, ordinary manager terms, native sensors, recording or a
second `sim.update` in a functional trajectory.

The Scene binding in `lab/sim/diff/_transition.py` selects:

- `kinematics` uses `semi_implicit` for model preparation and owned Warp FK
  for the control step. No native integration runs.
- `dynamics` uses the CUDA DexUni `composed` kernel with the pure MuJoCo
  adjoint. DexUniCHA requires gradients disabled. Bind actuated models either
  with `env.differentiation.controlled_joints` (preferred: resolves each named
  joint's native position actuator and zeroes paired velocity-damping slots
  automatically) or with the complete `env.differentiation.actuator_names`
  list (mutually exclusive). Named parameters patch only selected rows.
  External body wrenches are explicit step inputs (helper:
  `self.dynamics_view.body_wrench_tensor(body, wrench)`).
- `ndm` uses a functional effort provider such as NeRD. Match the export
  time step, set `num_substeps=1` and disable the external collision
  pipeline. Provider history and valid lengths belong to the state.

`Scene.functional_step(publish=False)` handles the solver substeps in one
physics interval. Repeat for `sim_steps_per_control` without advancing the
Manager clock. The control is held across those intervals by default. A task
class that sets `_interval_control = True` implements `_map_interval_action`
instead of `_map_action`: it runs once per interval with the interval state
and carried task memory for controls that change inside a control step. A
managed dynamics task may also opt in with `_camera_observations = True` and
call `_camera_observation(state)` to render configured sensors into detached
observations (refusing CUDA Graph capture). Validate Scene and topology
identity on every access, plus
provider identity when the SDK exposes it. NeRD uses the Scene step and
reset methods. Only DexUni adjoint access requires `Scene.functional_dynamics`.
Reset selected rows by Spawn replica name, never by the raw Scene arena
index. Preserve the full terminal observation before same-step replacement.
Keep unselected state and gradients intact. New tasks must explicitly
qualify deterministic checkpoint replay, including RNG and task memory.

See `extensions/src/embodichain/extensions/tasks/classic_control/differentiable_hover.py`,
`extensions/src/embodichain/extensions/tasks/manipulation/force_slide.py`, and
`extensions/src/embodichain/extensions/tasks/locomotion/velocity/diff_quadruped.py`
as official demonstration tasks, and
`extensions/src/embodichain/extensions/benchmarks/model_based_rl/` (CLI:
`embodichain benchmark model-based-rl`) for the standardized Model-Based RL
benchmark suite and its 23 benchmark-owned `dynamics` tasks across all five
families (`balance_flight`: `diff_cartpole`, `diff_cartpole_camera`,
`diff_cartpole_showcase`, `diff_double_pendulum`, `diff_fourbar_pole`,
`diff_arl_hover`, `diff_arl_nav`; `locomotion`: `diff_ant`, `diff_humanoid`;
`articulated_manipulation`: `diff_openarm_drawer`, `diff_franka_drawer`,
`diff_so101_keyboard`; `free_object_manipulation`: `diff_inhand_cube`,
`diff_bimanual_flip`, `diff_allegro_reorient`, `diff_shadow_reorient`,
`diff_shadow_reorient_camera`, `diff_shadow_handover`, `diff_kuka_allegro_lift`,
`diff_kuka_allegro_lift_camera`, `diff_kuka_allegro_reorient`,
`diff_kuka_allegro_reorient_camera`; `assembly`: `diff_peg_insert`), registered
via `embodichain.init` so `embodichain train-rl` works without cluttering
`portfolio.yaml`. Pure-FO `agents/shac.yaml` recipes (`algorithm.name: apg_actor_critic`)
are kept strictly separate from Hybrid FO+ZO `agents/hybrid.yaml`
(`algorithm.name: hybrid_apg`, `METHOD_REGISTRY["hybrid"]`), and dense reward
shaping variants (`env.dense.yaml` + `*.dense.yaml`) remain
opt-in alongside stock `env.yaml` and `env.isaaclab_reward.yaml`. For full learning curves use `--curve-every-updates N` with
the default fixed budget. Only `--early-stop` or a `val_threshold_stop` suite
stops on validation success. Keep held-out seeds separate. CUDA DexUni's `pure_mujoco` adjoint uses
native MuJoCo contacts with dense or CSR sparse Jacobians, Newton and
implicitfast. Both friction cones support condim 1/3/4/6. Named gravity
axes are scalars. Preserve per-world validity flags and mask invalid
seeds. Imported connect/weld/joint equalities do not enable live dynamic
weld edits in gradient mode. See the
[DexUni adjoint guide](../../../docs/source/overview/sim/sim_manager/physics/newton/dexuni.md#differentiable-rigid-dynamics-mujoco-adjoint)
for the complete parameter and coverage boundary.

## Lightweight path

[SuperMimic](../robot-world-model/robot-world-model.md) samples replay
starts and predicts fixed horizons. It uses soft continuation and valid
reference masks without emitting episode ends. Choose complete or
checkpointed APG Actor-Critic. Evaluate completed episodes in the physical
task. [NeRD](../neural-dynamics/neural-dynamics.md) also offers standalone
same-step environments with explicit model history. Neither needs a World.
An external reset source without restorable state disables NeRD replay.

## Legacy callback path

Omitting `env.differentiation` retains the original Warp callbacks.
The caller owns backward and deferred reset. Automatic BPTT collection
rejects this lifecycle.

The resolution path is:

    DifferentiableEnv.step(action)
      → _functional_state_tensors()
      → NewtonStepFunc.apply(action, sim_state, *state_tensors)
      → _apply_action_kernel(action_wp, *state_wps, tape=tape)
      → _make_kinematic_step_fn()()
      → _read_outputs(final_state)
      → Warp tape backward → action.grad and optional functional-state grads

## Invariants

- The configured physics backend must be `NewtonPhysicsCfg`.
- `NewtonPhysicsCfg.requires_grad` must be `True`.
- Default physics and other backends fail during `DifferentiableEnv`
  construction.
- The legacy path always supplies a named kinematics callback; its bridge
  contract has no dynamics mode, solver substeps, or control buffer.
- This callback path never invokes the configured Newton solver or collision
  pipeline.
- Newton gradient configuration still selects the semi-implicit solver, but
  the callback never advances it.
- Gradient mode disables Newton CUDA graph capture.
- `NewtonStepFunc.apply(action, sim_state, *state_tensors)` accepts optional
  functional state tensors. They are appended to the action-kernel arguments
  as Warp arrays and receive gradients in backward, which lets downstream
  tasks retain a complete recurrent closed-loop graph without storing tensors
  in the metadata-only `sim_state` mapping.
- `DifferentiableEnv.step(action)` obtains those tensors from
  `_functional_state_tensors()` and forwards them through the same bridge.

## Subclass contract

Task authors implement three required hooks and may override one state hook:

- `_functional_state_tensors()` optionally returns recurrent PyTorch state in
  the order expected by the action hook. The default returns an empty tuple.
  `_read_outputs` must expose a next-state tensor through `_order` and
  `_grad_track` before retaining that same tensor for the following step.
- `_apply_action_kernel(action_wp, *state_wps, tape=tape)` launches Warp work
  that maps the PyTorch action and functional-state bridge arrays into
  task-owned kinematic state. `tape` is keyword-only.
- `_make_kinematic_step_fn()` returns a zero-argument callback such as
  `newton.eval_fk(...)`. The callback returns the state consumed by the output
  hook.
- `_read_outputs(final_state)` returns `obs`, `reward`, `terminated`, and
  `truncated`, plus `_order` and `_grad_track` metadata used by
  `NewtonStepFunc`.

There is no public `_apply_dynamics_action_kernel` or
`differentiable_step_mode` extension point. Dynamics use the separate functional path.

## Autograd and reset rules

Action, kinematics, and gradient-producing output kernels must execute while
the Warp tape is open. Each tracked output names its backing Warp array in
`_grad_track`; an output mapped to `None` does not seed Warp backward.

A terminal step tracked through either the action or functional state returns
the terminal observation and exposes
`requires_reset_after_backward` plus `deferred_reset_ids` in `info`. Reset
those rows only after backward. A no-grad terminal step resets them
synchronously.

## Franka reference task

`embodichain.extensions.tasks.special.franka_reach_apg.FrankaReachApgEnv` is the canonical
example. Its path is:

    action → new_joint_q → newton.eval_fk → body_q → reward kernel → action.grad

The task snapshots live joint positions before opening the tape and writes the
detached next joint state back after the bridge returns. It does not exercise
Newton dynamics.

## Validation

Use `embodichain benchmark model-based-rl plot --input PATH/results.json`
to compare recorded checkpoint success by training transitions and time.
Plotting needs Matplotlib and reads the saved report without starting a simulator.

- `tests/gym/envs/test_differentiable_embodied_env.py` for legacy callbacks
- `tests/gym/envs/test_differentiable_gym.py` for real functional scenes
- `tests/gym/envs/tasks/test_motion_model.py` and `tests/learning/test_nerd_env.py`
  for learned transitions
- `tests/learning/test_bptt_advanced_strategies.py` for replay and AHAC

## Related topics

- env-framework
- rl-learning
