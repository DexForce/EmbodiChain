# differentiable-env

> Topic: Newton-backed kinematic environments for analytic policy gradient
> (APG) through the Warp-tape ↔ PyTorch-autograd bridge.

## Public entry point

Use
`embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv`.
It inherits `EmbodiedEnv`, preserves its scene lifecycle, and replaces the
normal physics step with a task-defined kinematics callback recorded on a
Warp tape.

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
- `DifferentiableEnv` always supplies a named kinematics callback; its bridge
  contract has no dynamics mode, solver substeps, or control buffer.
- The environment never invokes the configured Newton solver or collision
  pipeline.
- Newton gradient configuration still selects the semi-implicit solver, but
  `DifferentiableEnv` never advances it.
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
`differentiable_step_mode` extension point. Differentiable dynamics are a
future feature, not a `DifferentiableEnv` capability.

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

## Dynamics boundary

The public differentiable package exposes no solver stepper, trajectory, or
gradient-rollout API. Add those capabilities as a separate future design when
Newton dynamics are ready for end-to-end validation.

Model-based training is a separate consumer of the existing
`DifferentiableEnvProtocol` and shared collector/trainer, including RWM and the
NeRD lightweight reference factories. It does not add a dynamics mode to this
Warp environment or route model prediction through SimulationManager. The
private `sim.diff._newton_fk` adapter supplies first-order q/qd gradients for
finalized Newton models using independently owned Warp storage. It preserves
native layout/COM conventions and does not step physics; reusable tensor FK/IK
APIs remain in `compute.kinematics` and `learning.layers`.

The private `sim.diff._newton_contacts` adapter evaluates geometry for
sphere–sphere and sphere–box pairs selected by Newton's primitive collision
query. It returns body-local points and surface offsets, world normals and
signed gaps, with first-order body-pose gradients on the active contact branch.
The caller owns collision selection and consumes the geometry within its solver.
Its opt-in sphere–convex-hull path uses an exterior point–hull GJK query to
select a feature from the sphere center. Its derivative follows the projection
onto the selected feature in the hull frame. Rows without a valid exterior
feature use the support mask to signal fallback to the caller.

The private `sim.diff._newton_convex_contacts` prototype replays validated
GJK simplexes or MPR portals for selected convex-hull pairs. It uses optional
Newton tracing callbacks to capture the support vertices. Single contacts
use the native kinematics gap adjoint. Multi-point replay is off by default,
including when the native CUDA module is installed. Enable it per call with
`include_manifold=True` or set `EMBODICHAIN_CONTACT_MANIFOLD=1`. Explicit
arguments take precedence. On CUDA, `sim.diff._newton_manifold` matches
repeated pairs to clipped vertices or edge crossings. DexSim's
`manifold_vjp` propagates both world points, normal and gap for those rows.
The method mask distinguishes single contacts, clipped rows and native
tangent-plane fallback.
The [GS-World convex contact example](../../../examples/sim/gs_world/convex_contact_gradients/README.md)
provides the pinned Newton trace patch and focused validation commands.

The private `sim.diff._newton_soft_contacts` adapter differentiates Newton's
selected particle–static-cylinder rows. It preserves
the reported world point and normal and returns first-order particle-position
adjoints. The [cloth guide example](../../../examples/sim/gs_world/cloth_over_rod/README.md)
assembles the NDM runtime and the goal-image comparison.

`sim.diff._contact_vjp` selects DexSim's standalone CUDA adjoints when
available. CPU, earlier SDKs and barrel cylinders use Warp replay.
`EMBODICHAIN_CONTACT_VJP=warp` selects the reference route and `cuda`
requires the corresponding binding on CUDA. Newton owns forward queries
and single-point gap gradients. Explicit manifold replay requires native
CUDA support and routes each matched row's gap through DexSim only.

## Source of truth

- `embodichain/lab/gym/envs/differentiable_env.py`
- `embodichain/lab/sim/cfg/simulation.py`
- `embodichain/lab/sim/diff/`
- `embodichain/extensions/tasks/special/franka_reach_apg.py`

## Focused validation

- `tests/gym/envs/test_differentiable_embodied_env.py`
- `tests/sim/test_sim_manager_cfg.py`

## Related topics

- env-framework
- rl-learning
