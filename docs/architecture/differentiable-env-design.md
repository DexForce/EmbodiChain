# Differentiable environments and model rollouts

## Choosing an entry point

[`DifferentiableEnvProtocol`](../../embodichain/learning/rl/env.py) is the
training boundary. A registered task that needs a prepared Newton scene
inherits [`DifferentiableEnv`](../../embodichain/lab/gym/envs/differentiable_env.py).
A model environment can implement the same protocol with tensors and borrowed
resources. It does not need a second World, a robot façade or a renderer.

```mermaid
flowchart TD
    Trainer["DifferentiableTrainer + BPTT strategy"] --> Collector
    Collector --> Protocol["DifferentiableEnvProtocol"]
    Protocol --> Gym["gym_config · DifferentiableEnv"]
    Protocol --> Light["learning_env · registered factory"]
    Gym --> FK["Kinematics · owned FK tensors"]
    Gym --> Scene["Scene.functional_step"]
    Scene --> Physics["Dynamics · DexUni MuJoCo"]
    Scene --> NeRD["NDM · NeRDTransition"]
    Light --> NeRD
    Light --> RWM["NDM · MotionModelEnv + RWM"]
```

Select one training environment per trainer. An online workflow can own
additional physical collection and evaluation environments. The transition
source, the lifetime of an episode and the gradient strategy are independent.

| Source of the next state | Inputs and integration | Example |
|---|---|---|
| `kinematics` | The task computes new Newton coordinates and velocities. FK evaluates poses once per control. | Hover with velocity commands |
| `dynamics` | A differentiable solver integrates controls, collisions and contact response. The first supported provider is CUDA DexUni `pure_mujoco`. | Hover with external forces |
| `ndm` | A neural dynamics model predicts the successor from state, control, context and optional history. | SuperMimic RWM or NeRD, including the NeRD functional Scene provider |

Classification follows the source of the prediction. RWM uses FK features and
NeRD can run as a Newton solver. Both are learned transitions.

## Run the same task through two transitions

Use an environment containing a DexSim build with the native MuJoCo
adjoint and CUDA for the dynamics recipe. The agent files select 16 worlds,
ten APG updates, one action per 20 ms and no renderer. The dynamics recipe
also perturbs the mass with Grad-AdvDR. No additional robot download is needed.
Headless `eval-policy <run>` inherits the saved renderer unless overridden.

```bash
TASK=embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover
python -m embodichain train-rl --config "$TASK/agents/apg.fk.yaml"
python -m embodichain train-rl --config "$TASK/agents/apg.yaml"
```

[Hover](../../embodichain/extensions/tasks/classic_control/differentiable_hover.py)
uses a free single-body robot. Its observation is target-relative position and
linear velocity. The actions have different physical meanings in the two
deployments. FK specifies velocity. Dynamics specifies residual force around
nominal gravity compensation. Keep the mapping and time step with the policy
when evaluating or resuming.

## Implement a Scene task

Use `@register_env(..., supports_rl=True)` and the standard task layout.
Declare `physics: newton` once, in the environment component or the inline
Gym deployment. Keep solver settings in `physics_config`. Select the transition
under `env.differentiation`. The complete [FK](../../embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover/env.fk.yaml)
and [dynamics](../../embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover/env.yaml)
deployments show the required fields.

```yaml
physics: newton
physics_config:
  requires_grad: true
  physics_dt: 0.01
  num_substeps: 2
  solver_cfg:
    solver_type: dexuni
    adjoint:
      enabled: true
      precision: fp32_refined
env:
  sim_steps_per_control: 2
  differentiation:
    mode: dynamics
    params:
      - {group: body_mass, entity: 0, name: mass, bounds: [0.9, 1.1]}
```

The environment owns `reset`, `step` and `close`. Declare the action space
in `_setup_robot`. The following hooks run on explicit state.

| Hook | Contract |
|---|---|
| `_initial_task_state(ids, rng)` | Return batched memory in selection order. Use the supplied generator. Preview uses a separate stream. |
| `_map_action(state, action)` | Return full solver inputs by name. Preserve action and state gradients. |
| `_evaluate_transition(previous, action, successor, task)` | Return floating reward, boolean termination and truncation vectors, successor task memory and info. |
| `_observe(state, task)` | Return a batch tensor or TensorDict. Compute it without sampling, mutation or live simulation reads. |

[Scene binding](../../embodichain/lab/sim/diff/_transition.py) happens after
preparation and before the first observation. It checks topology revision,
world count and provider identity when exposed by the SDK. Recreate the environment after a rebuild.
Treat input state as read-only. Keep all recurrent tensors in physical state,
provider history or task memory. A transition must not overwrite tensors that
a later backward call may need.

- **FK** uses `semi_implicit` to prepare a model and the independent
  `_newton_fk` bridge to evaluate flat `joint_q` and `joint_qd`. Position
  and velocity layouts can have different widths.
- **DexUni** uses `target` and/or `wrench`. For actuated models specify the
  full `actuator_names` list in task output order. The binding reorders target
  columns. Joint names and actuator names can differ. The functional state
  owns the Newton tensors and MuJoCo history. Use the SDK contact view for
  differentiable terminal contact forces. The analytic adjoint does not
  require Newton model gradient buffers.
- **Scene NDM** requires a functional effort provider with `joint_f` input,
  `collision_cfg: null` and one solver substep. For [NeRD](../../examples/learning/nerd/DEPLOYMENT.md)
  use a matching export, zero joint drive gains, the exported prediction
  interval and a matching physical signature. The flat effort layout and
  valid history lengths belong to the provider. Learned contact features
  do not imply native force reports.

The dynamics and NDM paths call `Scene.functional_step(publish=False)` once
per physics interval. The SDK implements its configured solver substeps.
For K intervals of length h and S solver substeps, one control takes K × h
and uses K × S integrations of length h / S. Do not call `sim.update` for
the same transition. The trajectory is isolated from live state, renderer
and Manager clocks. Only when S = 1 can the current integration provide
`contact_impulse` by accumulating normal forces over all intervals.

### Reset and gradient boundaries

The first reset initializes every row. A subsequent reset can select unique
`reset_ids`. The Scene adapter uses the replicated arena names, excluding
global arenas. It resets physical state and history together. Only selected
rows receive fresh detached state. Their terminal losses remain connected
and unselected rows keep their recurrent graphs.

A same-step task returns terminal rewards and flags with the next initial
observation for completed rows. When rows finish, the critic receives
`info["terminal_observation"]` as a complete graph-connected batch captured
before reset. Time limits bootstrap from that batch. Hard termination
suppresses bootstrap. The ordinary Gym compact terminal format is unchanged.

`detach_state()` cuts recurrent gradients for the whole batch, preserving
values, episode counters and RNG position. It never resets an episode.
Omitting `env.differentiation` preserves the original Warp callback contract,
including manual reset after backward for tracked terminal steps. This legacy
path cannot be passed directly to the automatic differentiable collector.

## Model-only environments and SuperMimic

The [G1 workflow](../../examples/learning/motion_tracking/train.py) collects
detached physical transitions before auto-reset. Replay supplies complete
eight-step windows for supervised model fitting and trajectory starts for
policy updates in the full recipe. The workflow injects the model, motion
library, task and start provider into `MotionTrackingModelRL`.

During a 32-step imagined rollout, freeze model weights and statistics while
preserving derivatives through predicted states, rewards, continuation and
the final critic value. Complete policy backward before updating the model.
The independent physical task owns episode evaluation. Do not use an
episode-count evaluator on a model that never emits done.

[NeRD's tensor environment](../../examples/learning/nerd/_support/_model_env.py)
instead replaces completed rows immediately. Its standalone factory does not
create a World. The same network can also be evaluated through a Scene.
The two hosts share [NeRDTransition](../../embodichain/extensions/models/dynamics/nerd/transition.py)
and use different resource and control adapters.

## Training, replay and recovery

[`DifferentiationSpec`](../../embodichain/lab/differentiation.py) declares
the bound mode, lifecycle, step period, recurrent and terminal capabilities,
replay support, physics parameters and signals. Existing lightweight
implementations without this optional declaration retain the original
structural protocol. The trainer validates declared capabilities before
collecting. The algorithm owns the return and the strategy owns time.

| `trainer.rollout_mode` | Boundary | Requirements |
|---|---|---|
| `complete` / `full_bptt` | One independent trajectory per microbatch | Full history. Scheduled tasks provide their own horizon. Stop counting after first done per row. |
| `segmented` / `truncated_bptt` | Continue after each detach | Same-step row reset. APG Actor-Critic implements short-horizon bootstrapping. |
| `checkpointed_bptt` / `checkpointed` | No-grad sweep and reverse block replay | Restore connected boundary tensors, reset RNG and history without side effects. |
| `adaptive_truncated_bptt` / `ahac` | Event cuts and feedback on segment length | Continuous trajectories. Explicit thresholds require a matching signal. |

Configure strategy arguments in `trainer.bptt_options`. Use
`trainer.adversarial_dr` for bounded per-world physical parameters.
`DiffMuJoCoParamBinding` patches selected rows over the current SDK parameter
mapping. A shared parameter (`batched=False`) takes one scalar or one
two-component value, optionally with a leading singleton dimension. Both
persistent and per-step overrides enforce this shape. Other rows and groups
retain gradients. The controller holds the
same external leaves across a complete update. Network weights, physical
parameters and policy parameters have independent owners.

For `fixed_horizon` use a complete or checkpointed strategy. Soft survival
and reference validity require APG Actor-Critic. A later invalid reference
frame does not start another episode. Model replay restores the original
reference window, observations and generator instead of sampling another
Replay start.

Tasks must opt in to Scene checkpoint replay via `_supports_replay`. Real
collection commits episode changes once. Backward replay uses the same reset
template and private RNG without updating the external episode ledger.
Each block also saves the policy's registered buffers, including BatchNorm
statistics and spectral normalization vectors. Reverse replay restores each
block's initial buffers and reinstates the first sweep's final values on exit.
The storage cost is one buffer snapshot per block plus the final snapshot.
Hidden mutable state outside the replay contract remains unsupported.

Both training routes interpret `iterations` as an absolute attempt budget.
Only full and checkpointed rollouts accumulate multiple horizons per update.
`global_step` counts samples and `num_updates` counts attempts, with successful
and skipped updates reported separately. Invalid action adjoints are zeroed
when clipping is enabled. If all rows are discarded and the policy has no
remaining gradient, the optimizer and scheduler stay unchanged. AHAC shrinks
the segment cap even for partially invalid batches and cuts on nonfinite
contact readings when contact thresholding is enabled.

Disk checkpoints restore optimizer and strategy progress, including the
AHAC segment cap and Grad-AdvDR RNG, then start a fresh rollout. Controller
state is checked before the model is modified. Older schema-v2 NeRD and
MotionModelEnv files without strategy metadata are checked against their
historical transition contracts. Loading warns about unverifiable timing
and replay support. Historical skips default to zero.

## Scope and verification

- Headless, isolated Newton rigid scenes only. Reject incompatible live
  controls, recording, sensor and ordinary manager terms. Differentiable
  Gym training does not support distributed execution or trainer events.
- The pinned DexSim `0.7.0rc1` supports Scene-based NeRD via functional
  stepping and row resets. It lacks the native MuJoCo adjoint.
  Run `python -m scripts.ci.check_mujoco_adjoint` with an adjoint-capable
  build and CUDA. Skips fail this check. CI runs it after the pinned profile
  when `DEXSIM_ADJOINT_WHEEL_PY311` names a compatible wheel URL with a
  `#sha256=` digest. Installation is isolated from the default SDK.
- A build with the DexUni adjoint is required for physics gradients. On
  builds that lower fixed articulated roots to mocap, the adjoint rejects
  those roots. Do not change the base type or remove constraints to bypass
  model validation. The free-body example does not qualify fixed-base arms.
- MuJoCo Warp constraint rows must share a stride across worlds. The binding
  aligns `njmax` to 16 rows. Size the contact and constraint capacities for
  the scene. Tests compare batched gradients with finite differences.
- See the [three-mode Gym tests](../../tests/gym/envs/test_differentiable_gym.py),
  [SuperMimic tests](../../tests/gym/envs/tasks/test_motion_model.py),
  [NeRD tests](../../tests/learning/test_nerd_env.py) and
  [BPTT parity tests](../../tests/learning/test_bptt_advanced_strategies.py).
  The NeRD Scene test exports a small random network against a prepared
  Cartpole geometry. It checks integration and gradients, not policy quality.
