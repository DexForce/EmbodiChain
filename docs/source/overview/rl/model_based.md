# Differentiable and Model-Based RL with APG

Analytic Policy Gradients (APG) and APG Actor-Critic differentiate task return
through a rollout so policy updates capture how an action influences later
states, actions, and rewards. EmbodiChain exposes one training interface
({class}`~embodichain.learning.rl.DifferentiableEnvProtocol`,
{class}`~embodichain.learning.rl.collector.DifferentiableCollector`, and
{class}`~embodichain.learning.rl.DifferentiableTrainer`) across simulator-backed
differentiable Gym tasks and lightweight tensor or neural-model environments.

## Choosing a host and transition

Choose the **environment host**, the **state transition**, and the **temporal
gradient strategy** independently:

```mermaid
flowchart TD
    Trainer["DifferentiableTrainer + BPTTStrategy"] --> Collector["DifferentiableCollector"]
    Collector --> Protocol["DifferentiableEnvProtocol"]
    Protocol --> Gym["gym_config · DifferentiableEnv"]
    Protocol --> Light["learning_env · registered factory"]
    Gym --> FK["Kinematics · owned FK tensors"]
    Gym --> Scene["Scene.functional_step"]
    Scene --> Physics["Dynamics · DexUni MuJoCo adjoint"]
    Scene --> NeRD["NDM · NeRDTransition"]
    Light --> NeRD
    Light --> RWM["NDM · MotionModelEnv + RWM"]
    Light --> Analytic["Kinematics / analytic equations"]
```

- Use **`trainer.gym_config`** with a registered
  {class}`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv` task
  when the task needs a prepared Newton scene.
- Use **`trainer.learning_env`** with a registered factory when the task runs
  directly on PyTorch tensors or borrowed model/replay resources without
  creating a second World, robot façade, or renderer.
- Select one training environment per trainer. Online model-based workflows
  (such as SuperMimic) may still own separate physical environments for replay
  collection and closed-loop evaluation.

| Transition (`mode`) | How the next state is computed | Examples |
| --- | --- | --- |
| `kinematics` | The task computes updated coordinates and velocities (owned Newton FK tensors or analytic equations). | DifferentiableHover FK, PointMass, legacy Franka Warp callbacks |
| `dynamics` | A differentiable physics solver integrates controls, collisions, and contact response. First supported provider: CUDA DexUni `pure_mujoco` analytic adjoint. | DifferentiableHover Dynamics, CartPole parameter/contact gradients |
| `ndm` | A learned neural dynamics model predicts the successor from state, control, context, and optional history. | SuperMimic RWM (`MotionModelEnv`), standalone NeRD, Scene-hosted NeRD |

For reusable differentiable FK, IK, and trajectory retiming layers, see
{doc}`/overview/learning/differentiable_kinematics`. For Newton solver and
device qualification, see
[the Newton differentiable route](../sim/sim_manager/physics/newton/runtime_qualification.md#differentiable-route).
For aligning and fitting dynamics models from offline or replay transitions,
see {ref}`learning-dynamics-models`.

(rl-apg-variants)=
## APG algorithms and BPTT strategies

Algorithms own the return objective and value estimation; temporal strategies
({class}`~embodichain.learning.rl.BPTTStrategy`) own rollout unrolling,
truncation boundaries, and gradient memory. Both algorithms consume the shared
{class}`~embodichain.learning.rl.DifferentiableRolloutChunk` payload.

| Algorithm | Actor objective | Policy |
| --- | --- | --- |
| **APG** (`apg`) | Discounted rewards over the rollout (plus optional entropy bonus). | `actor_only` |
| **APG Actor-Critic** (`apg_actor_critic`) | Discounted rewards plus a frozen-critic value estimate at episode truncation or chunk boundaries. | Disjoint actor and scalar critic |

APG Actor-Critic keeps the final reward at a hard termination and zeroes its
bootstrap value. Time-limit truncations bootstrap from the full pre-reset
observation (`info["terminal_observation"]`). Critic parameters and
statistics stay frozen during actor collection and backpropagation while
gradients flow through critic inputs; a separate critic optimizer fits detached
TD(lambda) targets after actor backward.

| `trainer.rollout_mode` (aliases) | Temporal boundary | Requirements & typical use |
| --- | --- | --- |
| `complete` (`full_bptt`) | Independent full-horizon trajectories per microbatch (`gradient_accumulation_steps`). | Stops accumulating rewards after each row's first `done`. Scheduled environments supply per-rollout horizons. |
| `segmented` (`truncated_bptt`, default) | Fixed `segment_length` windows separated by `detach_state()` up to `update_horizon`. | Requires `same_step` auto-reset. Paired with `apg_actor_critic`, this yields SHAC (Short-Horizon Actor-Critic). |
| `checkpointed_bptt` (`checkpointed`) | Two-pass exact full-horizon BPTT: a no-grad forward sweep storing block boundaries, followed by reverse-order differentiable replay. | Requires {class}`~embodichain.learning.rl.CheckpointedDifferentiableEnvProtocol` (and `_supports_replay = True` on Scene tasks). Caps graph/tape memory at `O(segment_length)` while matching `complete` gradients. |
| `adaptive_truncated_bptt` (`ahac`) | Online event/contact cutting plus closed-loop horizon control between `min_segment_length` and `segment_length`. | Continuous `same_step` trajectories. Cuts immediately on truthy `cut_info_key` or `contact_metric_key` exceeding `contact_threshold` (or non-finite), and shrinks the active cap after skipped updates, non-finite adjoints, or excessive clipping. Paired with `apg_actor_critic`, this yields AHAC. |

Pass strategy-specific keyword arguments under `trainer.bptt_options` (for
example `min_segment_length`, `contact_threshold`, `contact_metric_key`,
`shrink_factor`, `growth_step`, or `max_clipped_fraction` for `ahac`).

### Budgets, gradient safety, and replay state

- **Update budgets.** Both `trainer.gym_config` and `trainer.learning_env`
  treat `trainer.iterations` as an absolute attempted-update budget unless
  `trainer.total_timesteps` is explicitly set. `global_step` counts collected
  samples; `num_updates`, `num_successful_updates`, and `num_skipped_updates`
  are reported separately.
- **Action-adjoint stabilization.** Setting `trainer.action_adjoint_max_norm`
  installs a per-environment row-local norm hook: finite rows clip
  independently while non-finite rows are zeroed. If clipping drops every row
  and no actor gradient remains, both APG variants skip the optimizer and
  scheduler step so Adam momentum does not drift.
- **Checkpointed replay state.** During `checkpointed_bptt`, each block
  snapshots the environment's connected continuous state, discrete counters,
  private reset generator, and the policy's registered module buffers
  (preserving BatchNorm running statistics and spectral normalization vectors),
  then restores the first sweep's final buffers on exit. Built-in
  {class}`~embodichain.learning.rl.RunningObservationNormalizer` statistics are
  accumulated in `O(obs_dim)` streaming moments during Pass 1. With CUDA
  Graphs, each parameter's first gradient is copied once per update so later
  blocks can safely reuse the graph's output buffers. Hidden
  mutable state outside the replay contract is unsupported.

See the {doc}`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
and {doc}`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
for programmatic entry points, custom strategy registration
(`register_bptt_strategy`), and `DifferentiableRolloutChunk` fields.

(rl-grad-advdr)=
## Differentiable MuJoCo and Grad-AdvDR

For differentiable DexUni `pure_mujoco` physics,
{class}`~embodichain.learning.rl.DiffMuJoCoCfg` configures the native CUDA
analytic adjoint (presets `for_rl`, `for_fast_rl`, `for_verification`),
backward solve precision (`fp64`, `fp32_refined`, `fp32`, `mixed`), whole
`trainable_param_groups`, and named bounded overrides
({class}`~embodichain.learning.rl.DiffPhysicsParamSpec`).

- Named overrides patch only the selected rows over the live native parameter
  mapping via {class}`~embodichain.learning.rl.DiffMuJoCoParamBinding`, so
  untouched rows and parameter groups retain their gradients.
- Shared parameters (`batched=False`) accept scalar or 2-element tensors
  (optionally with a leading singleton dimension) on both persistent and
  per-step override paths.
- Enabled adjoints automatically align `mujoco_options["njmax"]` up to a
  multiple of 16 so dense constraint arrays share a uniform per-world stride.
  Size `njmax` explicitly for complex scenes exceeding the default budget of
  64 contacts and 128 additional constraint rows per world.

Enable **Gradient-based Adversarial Domain Randomization (Grad-AdvDR)** on any
environment implementing
{class}`~embodichain.learning.rl.DifferentiablePhysicsParamsProtocol` via
`trainer.adversarial_dr` ({class}`~embodichain.learning.rl.AdversarialDRCfg`
and {class}`~embodichain.learning.rl.GradAdvDRController`):

- Splits parallel worlds into an adversarial cohort (`adv_frac`) that applies
  projected gradient ascent (`update_mode: sign` or `normalized`) on the policy
  loss within physical bounds `[lo, hi]`, and a uniform anchor cohort refreshed
  every update to prevent forgetting.
- Supports warmup (`adv_warmup_updates`), update stride (`adv_interval`),
  periodic cohort reseeding (`adv_reseed_every_adv`, `adv_reseed_frac`),
  isolated seeded RNG (`seed`), and automatic skipping whenever the policy
  update is skipped or parameter gradients are non-finite.

(rl-differentiable-scene-tasks)=
## Implementing a differentiable Gym Scene task

Register a subclass of
{class}`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv` with
`@register_env(..., supports_rl=True)` using the standard task layout. Declare
`physics: newton` once, place solver settings in `physics_config`, and select
the functional transition under `env.differentiation`
({class}`~embodichain.lab.differentiation.DifferentiationCfg`):

```yaml
id: DifferentiableHover-v0
physics: newton
headless: true
renderer: no-render
device: cuda:0
num_envs: 16
max_episode_steps: 64
physics_config:
  physics_dt: 0.01
  num_substeps: 2
  requires_grad: true
  solver_cfg:
    solver_type: dexuni
    request_body_acceleration: false
    adjoint:
      enabled: true
      precision: fp32_refined
env:
  sim_steps_per_control: 2
  record_episode_outcomes: false
  episode_context_in_info: false
  differentiation:
    mode: dynamics
    params:
      - {group: body_mass, entity: 0, name: mass, bounds: [0.9, 1.1]}
```

`DifferentiableEnv` owns `reset`, `step`, `detach_state`, and `close`. Declare
`self.single_action_space` in `_setup_robot` and implement four pure hooks on
read-only functional tensors:

| Hook | Responsibility |
| --- | --- |
| `_initial_task_state(ids, rng)` | Return batched task memory for the selected `ids` in selection order using the supplied generator. |
| `_map_action(state, action)` | Map policy actions to named solver inputs while preserving action and state gradients. |
| `_observe(state, task)` | Compute the observation tensor or `TensorDict` purely from functional state without sampling, mutation, or live simulation reads. |
| `_evaluate_transition(previous, action, successor, task)` | Return `(reward, terminated, truncated, next_task_state, info)` with device-local float rewards and boolean flags of shape `[num_envs]`. |

Mode-specific input contracts:

- **`kinematics`**: Requires `solver_type: semi_implicit`. `_map_action`
  returns flattened Newton `{"joint_q": ..., "joint_qd": ...}`; FK runs once
  per control via the owned Warp bridge without stepping dynamics.
- **`dynamics`**: Requires CUDA DexUni with an enabled `adjoint`.
  `_map_action` returns `target` and/or `wrench`. For actuated models, declare
  the complete `env.differentiation.actuator_names` list in task column order
  so the binding reorders targets onto native actuator indices.
- **`ndm`**: Requires a functional effort provider exposing `joint_f` (such as
  NeRD), `num_substeps: 1`, and `collision_cfg: null`. `_map_action` returns
  `{"joint_f": ...}`. Match the model export's physical layout and time step.

### Stepping, resets, and lifecycle contracts

- **Isolated functional stepping.** Dynamics and NDM modes call
  `Scene.functional_step(..., publish=False)` once per physics interval for
  `sim_steps_per_control` intervals; the SDK executes its configured
  `num_substeps` inside each interval. Never call `sim.update()` inside a
  functional transition. Normal contact impulses (`info["contact_impulse"]`)
  are aggregated across intervals when `mode == "dynamics"` and
  `num_substeps == 1`.
- **Same-step selective reset.** Finished rows reset inside `step()` via Spawn
  replica names while preserving unselected rows' autograd graphs and exposing
  the full pre-reset graph-connected batch in `info["terminal_observation"]`.
  `detach_state()` severs recurrent gradients across the batch without
  resetting episodes or counters.
- **Checkpoint replay opt-in.** Scene tasks opt into `checkpointed_bptt` by
  setting `_supports_replay = True` once `_initial_task_state`, `_observe`, and
  all task state are verified deterministic under `capture_checkpoint_state` /
  `restore_checkpoint_state`.
- **Capability declarations.** Every bound environment exposes an optional
  immutable {class}`~embodichain.lab.differentiation.DifferentiationSpec`
  (`mode`, `lifecycle`, `step_dt`, `recurrent_grad`, `terminal_batch`,
  `checkpoint_replay`, `physics_params`, `signals`). `DifferentiableTrainer`
  validates compatibility with the selected algorithm, BPTT strategy, and
  Grad-AdvDR before collecting.
- **Model-only lifecycles.** Fixed-horizon imagination environments (such as
  SuperMimic `MotionModelEnv`) declare `lifecycle="fixed_horizon"`, keep
  reference validity (`valid`, `next_valid`) and soft `continuation` masks
  without emitting episode ends, and require `complete` or `checkpointed_bptt`
  with `apg_actor_critic`. Standalone NeRD (`NeRDModelEnv`) uses
  `lifecycle="same_step"` and disables checkpoint replay when configured with
  an external non-restorable reset source.
- **Legacy Warp callbacks.** Omitting `env.differentiation` on a
  `DifferentiableEnv` subclass preserves the original Warp-tape callback
  contract (`FrankaReachApgEnv`) with `lifecycle="deferred"` (manual reset
  after backward); the automatic `DifferentiableCollector` /
  `DifferentiableTrainer` rejects this lifecycle.

(rl-differentiable-checkpoints-scope)=
## Checkpoints, scope, and qualification

- **Checkpoints & resume.** Schema-v2 differentiable checkpoints save and
  strictly validate policy, optimizers, normalizer, BPTT strategy config/state
  (including AHAC's active segment cap), `DifferentiationSpec`, and
  Grad-AdvDR state + resolved parameter bounds + RNG before mutating live
  state. Legacy pre-strategy v2 checkpoints for NeRD and `MotionModelEnv` match
  their historical transition contracts and warn about unverifiable `step_dt`
  and `checkpoint_replay`.
- **Current Scene scope.** Managed functional Gym training requires headless
  `NoRender` isolated Newton rigid scenes (`arena_collision_policy: isolated`)
  without sensors, ordinary manager terms (`actions`, `events`, `rewards`,
  `observations`, `dataset`), recording, distributed training, or trainer
  events.
- **SDK and fixed-root boundaries.** The pinned DexSim `0.7.0` supports both
  Scene-hosted NeRD and the native MuJoCo adjoint. For `dynamics`, use CUDA
  and DexUni's default `composed` kernel. DexUniCHA requires gradients disabled.
  Run `python -m scripts.ci.check_mujoco_adjoint` to verify the adjoint locally.
  Skipped cases fail this check. The adjoint rejects articulated fixed roots
  lowered to mocap bodies. The free-body `DifferentiableHover` example
  validates the free-body path only.

(rl-apg-pointmass)=
## Examples and evaluation

| Example | Host & transition | What to run |
| --- | --- | --- |
| **DifferentiableHover** | Gym `DifferentiableEnv` (`kinematics` FK velocity and `dynamics` DexUni force + Grad-AdvDR). | Launch `apg.fk.yaml` or `apg.yaml` in {ref}`Differentiable Gym launch <rl-training-launch>`. No extra robot assets required. |
| **PointMass** | Lightweight `learning_env` (analytic equations). | Compare `apg.yaml`, `apg_actor_critic.yaml`, and `ppo.yaml` on the same dynamics in {ref}`PointMass recipes <rl-training-launch>`. |
| **NeRD CartPole** | Lightweight `learning_env` or Scene `ndm` provider (`NeRDTransition`). | Set the recipe checkpoint to a matching export and run `learning/nerd train-policy` as shown in the {doc}`NeRD guide </resources/models/neural_dynamics/nerd>`. |
| **G1 + RWM** | Lightweight `learning_env` (`MotionModelEnv` + online RWM, `fixed_horizon`). | [SuperMimic on Unitree G1](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md) walks through replay collection, world-model fitting, APG Actor-Critic updates, and physical evaluation. |

(rl-apg-evaluation)=

- **Model prediction.** Replay recorded controls open loop from the same
  initial states and compare predicted versus measured trajectories across
  rollout horizons.
- **Policy performance.** Evaluate saved policies closed loop in an independent
  `same_step` environment. For differentiable Gym runs, headless
  `embodichain eval-policy --run <run>` inherits the saved Gym renderer
  (`no-render`) unless overridden. Fixed-horizon model environments must be
  evaluated in their corresponding physical task rather than an episode-count
  evaluator.

The G1 recipe provides `evaluate_world_model.py` for model prediction and
`evaluate_online.py` for closed-loop policy evaluation. The
[NeRD policy benchmark](https://github.com/DexForce/EmbodiChain/blob/main/scripts/benchmark/rl/nerd_policy.md)
also evaluates trained policies against matched analytical physics.
