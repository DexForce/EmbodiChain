# Differentiable and Model-Based RL with APG

Analytic Policy Gradients (APG) and APG Actor-Critic differentiate task return
through a rollout so policy updates capture how an action influences later
states, actions, and rewards. EmbodiChain exposes one training interface
({class}`~embodichain.learning.rl.env.DifferentiableEnvProtocol`,
{class}`~embodichain.learning.rl.collector.DifferentiableCollector`, and
{class}`~embodichain.learning.rl.differentiable_trainer.DifferentiableTrainer`) across simulator-backed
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
| `dynamics` | A differentiable physics solver integrates controls, collisions, and contact response. First supported provider: CUDA DexUni `pure_mujoco` analytic adjoint. | DifferentiableHover Dynamics, ForceSlide-v1, DiffQuadrupedTrack-v1, DiffPegInsert-v1, DiffDexInHandCube-v1, DiffBimanualFlip-v1, DiffCartPole-v1, DiffOpenArmDrawer-v1 |
| `ndm` | A learned neural dynamics model predicts the successor from state, control, context, and optional history. | G1 / DexForce H1 RWM (`MotionModelEnv`), standalone NeRD, Scene-hosted NeRD |

### Unified model-based & differentiable RL capability matrix

All model-based and differentiable RL workflows in EmbodiChain share the same
algorithm layer (`APG`, `APGActorCritic`), BPTT strategy abstraction
(`complete`, `segmented` / SHAC eager & CUDA Graph, `checkpointed_bptt`,
`adaptive_truncated_bptt` / AHAC), and unified `embodichain train-rl` /
`embodichain eval-policy` entry points:

| Stack / Domain | Host & Transition | Analytic Gradients | Key Acceleration & Robustness | Official Entry Points |
| --- | --- | --- | --- | --- |
| **Humanoid Online RWM** (Unitree G1, DexForce H1) | `learning_env` (`MotionModelEnv`, `ndm`, `fixed_horizon`) | Through frozen learned world model | Online replay + `wm_cuda_graph` world-model fitting | Motion tracking recipes (`model_based_full`) |
| **Neural Rigid Dynamics (NeRD)** (CartPole, Ant) | `learning_env` or Gym `DifferentiableEnv` (`ndm`, `same_step`) | Through exported neural dynamics model | Checkpointed BPTT; matched analytical benchmark | `learning/nerd train-policy`, `scripts/benchmark/rl/nerd_policy.py` |
| **Differentiable Kinematics** (Hover FK, PointMass, Franka) | Gym `DifferentiableEnv` (`kinematics`) or `learning_env` | Through Newton Warp FK or analytic equations | Fast prototyping & exact gradient verification | `differentiable_hover/agents/apg.fk.yaml`, PointMass recipes |
| **Differentiable Rigid-Body Physics** (`ForceSlide-v1`, `DiffQuadrupedTrack-v1`, `DiffPegInsert-v1`, `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffCartPole-v1`, `DiffOpenArmDrawer-v1`, `DifferentiableHover-v0`) | Gym `DifferentiableEnv` (`dynamics`, `same_step`, CUDA DexUni `pure_mujoco` adjoint) | Through articulated joint drives, frictional contact forces, and physics parameters | `TruncatedBPTTStrategy(use_cuda_graph=True)` (~2.4x–2.5x speedup), AHAC contact cutting, `Grad-AdvDR` minimax physics DR, paired `PPO` baselines | `embodichain train-rl`, `scripts/benchmark/rl/differentiable_rl.py` |

For reusable differentiable FK, IK, and trajectory retiming layers, see
{doc}`/overview/learning/differentiable_kinematics`. For Newton solver and
device qualification, see
[the Newton differentiable route](../sim/sim_manager/physics/newton/runtime_qualification.md#differentiable-route).
For aligning and fitting dynamics models from offline or replay transitions,
see {ref}`learning-dynamics-models`.

(rl-apg-variants)=
## Online motion tracking

The [training CLI](../../guides/cli.md#motion-tracking-workflows) resolves a
tracking workflow before constructing a generic Gym or learning environment.
G1 and H1 use the same `OnlineModelBasedSchedule`, measured transition replay,
supervised world-model fitting and `DifferentiableTrainer.update_once()`.
The world model stays frozen while policy gradients pass through imagined states.
H1 physical collection uses the CUDA MuJoCo Warp model built by DexUni.
It advances a separate data buffer without recording simulator gradients.

| Recipe | Native iteration | Default budget | Policy transition |
|---|---|---|---|
| G1 `model_based_full` | One vector collection | 60,000 collections, 24,000 policy updates | 32 imagined steps |
| H1 `model_based_full` | One policy update | 10,000 policy updates | 32 imagined steps |

Read the `online` records in `metrics.jsonl` for `iteration`, `update`,
`physical_steps`, `imagined_steps`, `wm_updates` and `training_s`.
The transition totals include all parallel environments. Physical steps
include prefill and any G1 refill after resumption. Training time covers the
online update loop, excluding prefill, offline warmup, evaluation and saving.
`result.json` summarizes the run. `eval_XXXXXX.json` uses the policy update
count and retains each robot's task metrics. Compare evaluation reports by
completion, coverage and mean normalized return within one task. The reward
definitions and contact models differ across robots.

(rl-motion-preview)=
### Reference preview and body velocity rewards

For G1 and H1, edit a copy of the Gym YAML selected by the recipe. Set
these options under `env.extensions.motion_tracking`. Each is independent.
The packaged defaults use offsets 1 through 10 (20–200 ms at 50 Hz) and
`align_body_velocity_heading: false`. The following optional settings
include the current frame and extend the preview to 900 ms.

```yaml
future_offsets: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
align_body_velocity_heading: true
```

Use strictly increasing nonnegative integer offsets. Each clip holds its
last frame when an offset extends past the end. H1 requires ten entries
to match its fixed observation width. Control still targets the next frame.
G1 also accepts these options under `workflow.task_options` in the RWM
recipe. Direct options override G1's nested `task` settings.

Heading alignment rotates reference body linear and angular velocities by
the difference between the robot and reference headings before computing
the tracking reward. It leaves the world-space root errors and actor inputs
unchanged. The H1 benchmark return keeps its original world-space velocity
terms for comparability. The task return (`g1_style_return`) follows the
configured reward. Evaluation restores the checkpoint's preview and reward
frame. Keep these settings unchanged when resuming training. Legacy G1 PPO
Gym snapshots without `reference_displacement` retain robot-relative goals.

### Measuring drift

RWM evaluations report world-space errors in metres, including for actors
that do not observe measured XYZ. Compare the same clips and sampling times.

| Per-clip field | Meaning | Aggregate over available clips |
|---|---|---|
| `root_xy_rmse_m`, `root_z_rmse_m` | Horizontal and vertical root RMSE | Mean |
| `xy_drift_30s_m`, `xy_drift_60s_m`, `xy_drift_120s_m` | Horizontal distance from the reference at that instant | Median |
| `xy_disp_rmse_500ms_m`, `xy_disp_rmse_2s_m`, `xy_disp_rmse_5s_m` | RMSE of actual minus reference horizontal displacement over each sliding window | Mean |

H1 includes frame zero in pose RMSE. G1 scores usable successor frames.
Both use frame zero as the time origin and the start of the first displacement
window. Missing measurements are `null`. Each aggregate has a `_count` suffix
on a companion field reporting its sample count. Always inspect the count
and coverage, since early failure can hide late drift.
`complete_under_50cm` counts complete clips with 3D root RMSE at most 0.50 m.
H1 repeated evaluations also report `stable_complete_under_50cm` across all
runs and `pooled_drift` across all available clip/run pairs. Completion alone
does not imply accurate tracking.

### CUDA Graph replay for online world-model fitting

The H1 `model_based_full` preset enables `trainer.workflow.wm_cuda_graph`.
Set it to `false` to run the ordinary supervised update. G1 keeps its
existing compilation settings by default. To opt in for G1, set
`workflow.wm_cuda_graph` to `true`. With graph replay enabled on CUDA,
the world-model loss bypasses `compile_mode`. Other compiled stages keep
their settings. Recipes without the flag retain their previous behavior.

The first two world-model updates warm up the model. The third captures
and replays the forward loss and parameter gradients for complete windows
of fixed batch size and horizon. Each call still advances the optimizer
once. Sampling, normalization, gradient clipping, finite checks and Adam
run outside the graph. Policy updates still differentiate through the
frozen model. CPU fitting and incomplete windows use the ordinary path.

The flag can change on resume. A checkpoint stores model parameters,
normalization statistics and optimizer state. The next training process
warms up and captures its own graph. When comparing throughput, exclude
the initial warmup and capture after each launch or resume.

G1 and H1 save `latest.pt` and the run manifest before evaluating an online
update, even when periodic saves are disabled. If evaluation fails, the
error propagates and the previous best policy stays available. To continue
training, resume from `latest.pt` with a higher target. Recovery discards an
incomplete final metrics record before appending new events.

Both packaged G1 presets use `update_data_interval: 1` for new runs. On
resume they inherit the saved interval before building the simulator. A
custom environment file must match the saved value. Set it under
`physics_config.solver_cfg` for MuJoCo Warp or
`physics_config.solver_cfg.mujoco_options` for DexUni. Interval zero requires
[complete-world resets](../sim/sim_articulation.md#newton-articulation-resets).

## APG algorithms and BPTT strategies

Algorithms own the return objective and value estimation; temporal strategies
({class}`~embodichain.learning.rl.bptt.BPTTStrategy`) own rollout unrolling,
truncation boundaries, and gradient memory. Both algorithms consume the shared
{class}`~embodichain.learning.rl.bptt.DifferentiableRolloutChunk` payload.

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
| `segmented` (`truncated_bptt`, default) | Fixed `segment_length` windows separated by `detach_state()` up to `update_horizon`. | Requires `same_step` auto-reset. Paired with `apg_actor_critic`, this yields SHAC (Short-Horizon Actor-Critic). Set `trainer.use_cuda_graph: true` (or `TruncatedBPTTStrategy(use_cuda_graph=True)`) to capture the `segment_length` rollout + frozen-critic bootstrap + backward pass (and optional critic TD(lambda) Adam loop) into CUDA Graphs via {mod}`embodichain.utils.cuda_graph` (requires CUDA, `update_horizon == segment_length`, `checkpoint_replay=True`, 1-D `Box` observations, and `adversarial_dr` disabled; checkpoints remain interchangeable with eager `segmented`). |
| `checkpointed_bptt` (`checkpointed`) | Two-pass exact full-horizon BPTT: a no-grad forward sweep storing block boundaries, followed by reverse-order differentiable replay. | Requires {class}`~embodichain.learning.rl.env.CheckpointedDifferentiableEnvProtocol` (and `_supports_replay = True` on Scene tasks). Caps graph/tape memory at `O(segment_length)` while matching `complete` gradients. |
| `adaptive_truncated_bptt` (`ahac`) | Online event/contact cutting plus closed-loop horizon control between `min_segment_length` and `segment_length`. | Continuous `same_step` trajectories. Cuts immediately on truthy `cut_info_key` or `contact_metric_key` exceeding `contact_threshold` (or non-finite), and shrinks the active cap after skipped updates, non-finite adjoints, or excessive clipping. Paired with `apg_actor_critic`, this yields AHAC. |

Pass strategy-specific keyword arguments under `trainer.bptt_options`:

| Option (`trainer.bptt_options`) | Default | Effect (`adaptive_truncated_bptt` / `ahac`) |
| --- | --- | --- |
| `min_segment_length` | `1` | Lower bound on both online event cuts and gradient-feedback shrinking. |
| `cut_info_key` | `"bptt_cut"` | Optional boolean/scalar `info` key triggering an immediate chunk cut once `min_segment_length` steps have elapsed. |
| `contact_metric_key` | `"contact_impulse"` | Per-step scalar or tensor `info` key checked against `contact_threshold` (must appear in `DifferentiationSpec.signals` when a threshold is set). |
| `contact_threshold` | `null` | Non-negative threshold; exceeding it or producing a non-finite metric cuts the active chunk. |
| `shrink_factor` | `0.5` | Multiplicative cap reduction applied on skipped updates, non-finite adjoints, or clipping above `max_clipped_fraction`. |
| `growth_step` | `1` | Additive recovery step toward `trainer.segment_length` after a clean update. |
| `max_clipped_fraction` | `0.25` | Action-adjoint clipped-row fraction above which AHAC shrinks its segment cap. |

Choose the strategy by rollout memory and dynamics stiffness:

- Start with `segmented` (SHAC with `apg_actor_critic`) for continuous `same_step` tasks with smooth gradients; enable `trainer.use_cuda_graph: true` on CUDA checkpointed tasks to remove per-step Python/autograd dispatch overhead (optional `bptt_options`: `warmup_steps`, `capture_critic_update`, `track_episode_stats`).
- Use `complete` for short fixed horizons or scheduled variable-horizon tasks where the full graph fits in memory.
- Use `checkpointed_bptt` when you need exact full-horizon gradients with `O(segment_length)` peak graph memory on a replay-capable environment.
- Use `ahac` (`adaptive_truncated_bptt`) for contact-rich `same_step` tasks where stiff impacts or sporadic non-finite adjoints require online chunk cuts and automatic horizon backoff.

```yaml
# Exact full-horizon BPTT in O(segment_length) graph memory
trainer:
  rollout_mode: checkpointed_bptt
  segment_length: 8
  update_horizon: 64
  gradient_accumulation_steps: 1
```

```yaml
# Adaptive-horizon actor-critic (AHAC) with contact cutting
trainer:
  rollout_mode: ahac
  segment_length: 16
  update_horizon: 32
  action_adjoint_max_norm: 10.0
  bptt_options:
    min_segment_length: 2
    contact_metric_key: contact_impulse
    contact_threshold: 5.0
    shrink_factor: 0.5
    growth_step: 1
    max_clipped_fraction: 0.25
```

### Masking, weighting, and return normalization

- **Plain `APG` (`apg`)**: In `complete` and `checkpointed_bptt` modes,
  `done` stops subsequent reward and entropy accumulation for each row. A
  `valid=False` mask zeroes only that step's reward while still advancing the
  discount power. Soft `continuation` and `next_valid` weighting belong to
  `apg_actor_critic`.
- **`APGActorCritic` (`apg_actor_critic`)**: Multiplies per-step rewards and
  terminal bootstraps by running survival weights driven by `valid`, `next_valid`,
  hard termination `~terminated`, and differentiable soft `continuation`. Hard
  termination keeps its final reward and zeroes its bootstrap; time-limit
  truncation bootstraps from `info["terminal_observation"]`. Critic regression
  uses detached inputs, TD(lambda) targets, and positive-weight rows only.
  Setting `target_critic_alpha` makes a slowly updated copy of the critic supply
  the actor bootstrap and the regression targets (`alpha * target + (1 - alpha) *
  critic` after each critic fit); `schedule_critic_learning_rate` scales the
  critic learning rate by the actor scheduler's decay. Both are off by default
  and need an eager rollout: a trainer with `use_cuda_graph` rejects them.
- **AHAC chunk scaling**: When `ahac` cuts a rollout of length `H = update_horizon`
  into variable chunks for `apg_actor_critic`, all chunks share
  `return_horizon=H` (with `accumulation_scale=1.0`) so shrinking the cap or
  cutting on contacts preserves uniform per-step policy-gradient and entropy
  weighting across chunks without amplifying gradients or underweighting short
  contact-cut segments, while `objective_log_scale` keeps the reported
  bootstrapped objective step-weighted.

### Budgets, gradient safety, and replay state

- **Update budgets.** Both `trainer.gym_config` and `trainer.learning_env`
  treat `trainer.iterations` as an absolute attempted-update budget unless
  `trainer.total_timesteps` is explicitly set. `global_step` counts collected
  samples; `num_updates`, `num_successful_updates`, and `num_skipped_updates`
  are reported separately.
- **Action-adjoint stabilization.** Setting `trainer.action_adjoint_max_norm`
  installs a per-environment row-local norm hook: finite rows clip
  independently while non-finite rows are zeroed. Both the threshold and the
  reported `action_adjoint_preclip_mean_norm` /
  `action_adjoint_preclip_max_norm` metrics are evaluated in unscaled
  per-environment return units (decoupled from `num_envs`, `normalize_return`
  horizon averaging, and `gradient_accumulation_steps`) across eager, CUDA
  Graph, checkpointed, and AHAC modes, so a task-calibrated threshold transfers
  unchanged across batch sizes and horizons. Start around `1.0`–`10.0`
  depending on per-step reward scale and check `action_adjoint_preclip_mean_norm`
  and `action_adjoint_clipped_fraction`. If clipping drops every row and no
  actor gradient remains, both APG variants skip the optimizer and scheduler
  step so Adam momentum does not drift.
  `trainer.action_adjoint_clip_quantile` (eager rollouts only) additionally
  bounds each row by that quantile of the batch's usable row norms, so the limit
  follows the gradient scale of the task; the smaller of the two limits applies.
- **Checkpointed replay state.** During `checkpointed_bptt`, each block
  snapshots the environment's connected continuous state, discrete counters,
  private reset generator, and the policy's registered module buffers
  (preserving BatchNorm running statistics and spectral normalization vectors),
  then restores the first sweep's final buffers on exit. Built-in
  {class}`~embodichain.learning.rl.normalization.RunningObservationNormalizer` statistics are
  accumulated in `O(obs_dim)` streaming moments during Pass 1. With CUDA
  Graphs, each policy parameter's and active Grad-AdvDR physics leaf's first
  gradient is copied once per update so later blocks can safely reuse the
  graph's output buffers. Hidden mutable state outside the replay contract is
  unsupported.

See the {doc}`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
and {doc}`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
for programmatic entry points and `DifferentiableRolloutChunk` fields. To plug
in a custom temporal strategy, subclass
{class}`~embodichain.learning.rl.bptt.BPTTStrategy` (implementing `canonical_mode`,
`steps_per_update`, `checkpoint_trainer_config`, `run_update`, and optional
`validate_config` / `validate_env` / `state_dict` / `validate_state_dict` /
`load_state_dict` hooks) and register it with
{func}`~embodichain.learning.rl.bptt.register_bptt_strategy`.

(rl-grad-advdr)=
## Differentiable MuJoCo and Grad-AdvDR

DexUni provides a native C++/CUDA analytic adjoint for rigid-only `pure_mujoco`
scenes. Configure solver and adjoint options under
`physics_config.solver_cfg.adjoint` (accepting a DexSim `MuJoCoAdjointCfg`
instance—with presets `for_rl`, `for_fast_rl`, and `for_verification`—or its
field mapping; see {ref}`dexuni-mujoco-adjoint` for the complete parameter
table), and bind named differentiable physics parameters through
`env.differentiation.params`
({class}`~embodichain.lab.differentiation.DiffPhysicsParamSpec`).

Supported physics parameter groups
({data}`~embodichain.lab.differentiation.DIFF_MUJOCO_PARAM_KEYS`):

- **Scalar per entity (1D):** `body_mass`, `dof_damping`, `actuator_kp`,
  `actuator_kv`, `geom_friction`.
- **2-element per entity (2D):** `pair_friction`, `pair_solref`, `geom_solref`.

Key runtime contracts:

- Named overrides patch only the selected rows over the live native parameter
  mapping, so untouched rows and parameter groups retain their gradients.
- Shared parameters (`batched=False`) accept scalar or 2-element tensors
  (optionally with a leading singleton dimension) on both persistent and
  per-step override paths.
- `MuJoCoAdjointCfg` defaults to `mesh_contact_mode="manifold"` (analytic
  convex-hull contact VJP) and `unsupported_pair_policy="warn"`. Pass
  `mujoco_options={"enable_multiccd": True}` for non-plane convex mesh pairs so
  MuJoCo Warp generates multi-point contact manifolds.
- Enabled adjoints automatically align `mujoco_options["njmax"]` up to a
  multiple of 16 so dense constraint arrays share a uniform per-world stride,
  and disable Newton step CUDA Graph capture (`use_cuda_graph=False`) while
  letting the analytic adjoint own its forward graph. Size `njmax` explicitly
  for complex scenes exceeding the default budget of 64 contacts and 128
  additional constraint rows per world.
- **Validity diagnostics & zero-seed safety.** `FunctionalSolverState.history`
  exposes substep-aggregated `"adjoint_valid"` (`bool[num_envs]`) and
  `"adjoint_invalid_reason"` (`int32[num_envs]` bitmask, decoded via
  `dexsim.engine.newton_physics.decode_adjoint_invalid_reason`);
  `DifferentiableContactView` exposes the same fields (`adjoint_valid`,
  `invalid_reason`). Invalid worlds stay finite in forward stepping and are
  zero-seed safe during backward (masking invalid rows to zero keeps shared
  policy/parameter gradients finite).

To train against difficult combinations of physical parameters, give each
target parameter per-world values (`batched=True`) and finite bounds. Enable
`trainer.adversarial_dr` in the agent recipe. The controller uses the
gradients from the selected BPTT strategy to move a subset of worlds toward
higher policy loss. See the {doc}`Grad-AdvDR guide <adversarial_dr>` for the
update rule, configuration defaults, custom environments, and a comparison
with uniform randomization.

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
`self.single_action_space` in `_setup_robot`, optionally cache joint/body
handles from `self.dynamics_view`
({class}`~embodichain.lab.sim.diff.DifferentiableDynamicsView`) inside
`_setup_differentiation()`, and implement four pure hooks on read-only
functional tensors:

| Hook | Responsibility |
| --- | --- |
| `_setup_differentiation()` | Optional lifecycle hook invoked once after the functional transition is bound and before the initial preview reset. Use it to query `self.dynamics_view` (joint/body addresses, actuator limits, wrench slots, world origins) and allocate task buffers without accessing private solver objects. |
| `_initial_physical_state(ids, rng, base)` | Optional hook returning a full-batch detached `FunctionalSolverState` for randomized initial physical coordinates (use `self.dynamics_view.empty_mujoco_state()` and `_functional_state_from_mujoco` in `dynamics` mode). Returning `None` resets to `base`. |
| `_initial_task_state(ids, rng)` | Return batched task memory for the selected `ids` in selection order using the supplied generator. |
| `_map_action(state, action)` | Map policy actions to named solver inputs while preserving action and state gradients (e.g. `{"target": q_target}` with `controlled_joints`, or `{"wrench": self.dynamics_view.body_wrench_tensor(slot, w)}`). |
| `_map_interval_action(state, action, task, interval)` | Optional replacement for `_map_action`, used when the task class sets `_interval_control = True`. Called at the start of every physics interval with that interval's state, it returns the interval control and the task memory carried to the next interval. Use it for controls that change inside one control step, such as actuator dynamics. |
| `_observe(state, task)` | Compute the observation tensor or `TensorDict` purely from functional state (`self.dynamics_view.qpos(state)`, `qvel(state)`, `body_poses(...)`, `contacts(state)`) without sampling, mutation, or live simulation reads. |
| `_camera_observation(state)` | Helper, not a hook: for a task class that sets `_camera_observations = True`, in a deployment that configures sensors, render `state` with the scene renderer and return the sensor data (`{sensor: {"color", "depth", ...}}`) for use inside `_observe`. Images are detached. |
| `_evaluate_transition(previous, action, successor, task)` | Return `(reward, terminated, truncated, next_task_state, info)` with device-local float rewards and boolean flags of shape `[num_envs]`. |
| `_differentiation_signals()` | Optional hook returning extra per-transition `info` signal names exposed on `DifferentiationSpec.signals` (defaults to `{"contact_impulse"}` for `dynamics` with `num_substeps=1`). |

Minimal managed task skeleton (see
[differentiable_hover.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/classic_control/differentiable_hover.py),
[force_slide.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/force_slide.py),
[diff_quadruped.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/locomotion/velocity/diff_quadruped.py),
[diff_peg_insert.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/diff_peg_insert.py),
[diff_inhand_cube.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/dexterous/diff_inhand_cube.py),
[diff_bimanual_flip.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/diff_bimanual_flip.py),
[diff_cartpole.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/classic_control/diff_cartpole.py),
[diff_openarm_drawer.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/diff_openarm_drawer.py),
[diff_double_pendulum.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/classic_control/diff_double_pendulum.py),
[diff_arl_hover.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/classic_control/diff_arl_hover.py),
[diff_ant.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/locomotion/diff_ant.py),
and
[diff_humanoid.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/locomotion/diff_humanoid.py)
for complete FK, classic-control, differentiable-contact manipulation,
dexterous in-hand, bimanual, and 18-DOF locomotion references with paired `shac`
(`use_cuda_graph: true` by default), `ahac`, `ppo`, and `grad_advdr` configs
runnable through `embodichain train-rl`):

```python
import gymnasium as gym
import numpy as np
import torch
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env


@register_env("MyDiffTask-v0", supports_rl=True, supports_handwritten_demo=False)
class MyDiffTaskEnv(DifferentiableEnv):
    _supports_replay = True  # Opt in once hooks are deterministic under replay.

    def _setup_robot(self, **kwargs):
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        return self.robot

    def _initial_task_state(self, ids, rng):
        origin = self._executor.initial.physical["body_q"][ids, :3]
        offset = torch.rand((ids.numel(), 3), device=self.device, generator=rng) - 0.5
        return {"target": origin + 0.5 * offset}

    def _map_action(self, state, action):
        force = torch.tensor([0.0, 0.0, 9.81], device=self.device) + 5.0 * action.clamp(-1, 1)
        return {"wrench": torch.cat((force, torch.zeros_like(force)), dim=-1).unsqueeze(1)}

    def _observe(self, state, task):
        return torch.cat((state.physical["body_q"][:, :3] - task["target"], state.physical["body_qd"][:, :3]), dim=-1)

    def _evaluate_transition(self, previous, action, successor, task):
        dist_sq = (successor.physical["body_q"][:, :3] - task["target"]).square().sum(-1)
        reward = -dist_sq - 0.001 * action.square().sum(-1)
        terminated = dist_sq.detach() > 2.25
        return reward, terminated, torch.zeros_like(terminated), task, {}
```

Mode-specific input contracts:

- **`kinematics`**: Requires `solver_type: semi_implicit`. `_map_action`
  returns flattened Newton `{"joint_q": ..., "joint_qd": ...}`; FK runs once
  per control via the owned Warp bridge without stepping dynamics.
- **`dynamics`**: Requires CUDA DexUni with an enabled `adjoint`.
  `_map_action` returns `target` and/or `wrench`. For position-driven
  articulations, declare `env.differentiation.controlled_joints` in policy
  action order so the binding resolves each joint's native position actuator
  and zeroes paired velocity-damping slots automatically (mutually exclusive
  with raw `env.differentiation.actuator_names`, which remains available for
  explicit full-width native actuator ordering). Use `self.dynamics_view`
  ({class}`~embodichain.lab.sim.diff.DifferentiableDynamicsView`) instead of
  reaching into private solver objects.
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
  `num_substeps == 1`. One control is held for all intervals unless the task
  opts into `_interval_control`, in which case `_map_interval_action` supplies
  the control of each interval and the task memory it returns for the last
  interval is passed to `_evaluate_transition`.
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
  immutable {class}`~embodichain.learning.rl.env.DifferentiationSpec`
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
### Camera observations from the scene renderer

A managed task normally runs on NoRender. A task class that sets
`_camera_observations = True` may also be deployed with `sensor:` entries and a
native renderer (`render_cfg.renderer: fast-rt`): `_observe` then calls
`self._camera_observation(state)`, which copies the detached state to the live
scene, publishes it to the renderer once, and returns the data of every
configured sensor. The images belong to the state passed in, whether it is a
successor, a reset state or the construction preview, and they carry no
gradient; the policy still receives the gradient of the return with respect to
its actions through the differentiable transition.

Three consequences follow for such a deployment:

- It cannot be captured in a CUDA graph, because a replayed graph would not
  render again. Setting `graph_capture_mode` raises before capture starts, so
  pair it with eager updates (`shac_eager`, `apg`, `ppo`).
- Leave `trainer.renderer` out of its agent configs. A trainer-level renderer
  replaces the whole `render_cfg` of the environment file.
- Use `denoising.offscreen: optix`, or more samples with denoising off, for
  observations. Both treat each frame on its own, so the same state always
  gives the same image. The default DLSS reconstruction blends in earlier
  frames, which leaves a trace of the previous pose after a reset or when two
  states are rendered in turn, and an undenoised one-sample frame is speckled.
- Each observation costs one render per call to `_camera_observation`. With
  `spp: 1` and two bounces, a 96x96 frame of 512 arenas took about 0.38 s on an
  A100, which has no ray-tracing hardware; a 120x120 frame of 4096 Shadow hand
  arenas took about 9 s. Lower `num_envs` of the camera agents on such a GPU.

A deployment of the same task without sensors is unchanged and stays on
NoRender, so a task can offer both.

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
- **SDK and adjoint boundaries.** The current DexSim backend supports both
  Scene-hosted NeRD and the native CUDA DexUni `pure_mujoco` analytic adjoint
  (`composed` kernel; DexUniCHA requires gradients disabled). Run
  `python -m scripts.ci.check_mujoco_adjoint` to verify the adjoint locally
  (skipped cases fail this check). The current adjoint covers dense rigid
  scenes (`nv <= 60`), native MuJoCo contacts (`update_data_interval=1`),
  `newton` + `implicitfast` + `pyramidal` cone, `condim` in `{1, 3}`, 11
  primitive collider pairs plus 6 convex mesh pairs (default
  `mesh_contact_mode="manifold"`; enable `enable_multiccd=True` for non-plane
  mesh pairs), and 8 trainable physics parameter groups. Per-world static mocap
  fixed-base roots (`nmocap > 0`) and per-world static body/geom poses are
  supported in updated DexSim builds (required by `DiffPegInsert-v1`,
  `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffCartPole-v1`,
  `DiffOpenArmDrawer-v1`, and `DiffCartDoublePendulum-v1`; DexSim `0.7.0`
  rejects `nmocap > 0`). Equalities
  (including mimic constraints), tendons,
  `dof_frictionloss`, passive springs, `gravcomp`, elliptic cones, `condim` in
  `{4, 6}`, and sparse `nv > 60` models remain unsupported.
  See {ref}`dexuni-mujoco-adjoint` for complete parameter and coverage details.

(rl-diff-mujoco-benchmark)=
## Standard differentiable RL benchmark & OOD robustness

Use `scripts/benchmark/rl/differentiable_rl.py` to run reproducible
head-to-head comparisons (`SHAC (CG)`, `SHAC (Eager)`, `AHAC`, `Grad-AdvDR`,
and `PPO`) strictly through the unified `train_from_config` and
`evaluate_episodes` pipeline. Each `(task, algorithm, seed)` run executes in an
isolated subprocess and saves `results.json` plus a Markdown `report.md`:

```bash
# Head-to-head ForceSlide-v1 with 5-regime physics-corner OOD evaluation
python -m scripts.benchmark.rl.differentiable_rl \
  --tasks force_slide \
  --algorithms shac shac_eager grad_advdr ppo \
  --seeds 0 \
  --eval-ood-corners \
  --output outputs/benchmarks/diff_rl_force_slide

# 18-DOF articulated quadruped velocity tracking (CG-SHAC vs Eager-SHAC vs PPO)
python -m scripts.benchmark.rl.differentiable_rl \
  --tasks diff_quadruped \
  --algorithms shac shac_eager ppo \
  --seeds 0 \
  --output outputs/benchmarks/diff_rl_quadruped
```

Reference measurements on an NVIDIA GeForce RTX 5090 (CUDA 13.0, PyTorch 2.11,
DexSim `0.7.0`, `num_envs=64`, `249,856` environment steps, 32 deterministic
evaluation episodes at `eval_seed=777`, `seed=0`):

| Task | Algorithm | Wall (s) | SPS | CG Speedup | Nominal Return (`latest` / `best`) | Nominal Success (`latest` / `best`) | Peak VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DiffQuadrupedTrack-v1` | `shac` (CG) | 63.3 | 3,949 | **2.37x** | **622.93** | **100.0%** | 57.1 |
| `DiffQuadrupedTrack-v1` | `shac_eager` | 149.8 | 1,668 | 1.00x | 629.65 | 100.0% | 47.3 |
| `DiffQuadrupedTrack-v1` | `ppo` | 99.2 | 2,520 | — | 348.57 | 3.1% | 34.6 |
| `ForceSlide-v1` | `shac` (CG) | 36.0 | 6,941 | **2.50x** | 178.78 / 166.11 | 0.0% / 0.0% (`seed=2`: 184.66 / 87.5%) | 46.4 |
| `ForceSlide-v1` | `shac_eager` | 90.0 | 2,777 | 1.00x | 172.37 / 193.18 | 90.6% / 84.4% | 43.8 |
| `ForceSlide-v1` | `grad_advdr` | 188.5 | 1,326 | — | **201.53 / 210.98** | **87.5% / 90.6%** | 43.8 |
| `ForceSlide-v1` | `ppo` | 40.8 | 6,126 | — | 132.73 / 131.84 | 0.0% / 0.0% | 32.6 |

With `--eval-ood-corners`, `ForceSlide-v1` evaluates every policy at the
nominal parameters (`box_mass=0.8`, `box_friction=0.05`) and all four
parameter-bound corners (`box_mass` in `{0.5, 1.2}`, `box_friction` in
`{0.02, 0.12}`) via `env.set_physics_params(...)` (`seed=0`, `best` checkpoint):

| Algorithm (`ForceSlide-v1`, `best`) | Nominal Return / Success | Mean-Corner Return / Success | Worst-Corner Return / Success | Worst Corner |
| --- | ---: | ---: | ---: | --- |
| `grad_advdr` | **210.98 / 90.6%** | **151.87 / 87.5%** | **72.71 / 81.2%** | `box_mass=1.2, box_friction=0.12` |
| `shac_eager` | 193.18 / 84.4% | 143.71 / 78.9% | 51.52 / 65.6% | `box_mass=1.2, box_friction=0.12` |
| `ppo` | 131.84 / 0.0% | 130.61 / 0.0% | 123.79 / 0.0% | `box_mass=0.5, box_friction=0.12` |

`Grad-AdvDR` improves worst-corner return from `51.52` to `72.71` (`+41%`) and
worst-corner success from `65.6%` to `81.2%` (`+15.6 pp`) over nominal-only
`shac_eager` while also improving nominal return (`210.98` vs `193.18`), whereas
`PPO` fails to solve the 6 N normal-force contact task (`0.0%` across all five
regimes) within the same 250k-step budget. On `DiffQuadrupedTrack-v1`, CUDA
Graph SHAC reaches `100.0%` success (`622.93` return) in `63.3 s`—both `2.37x`
faster than eager SHAC and `1.57x` faster in wall clock than PPO (`348.57`
return, `3.1%` success).

(rl-diff-training-runs)=
### Learning curves and run records

`scripts/benchmark/rl/training_runs/` measures a run while it trains instead
of at its end. `run_one` evaluates every checkpoint on 256 held-out start
states with `evaluate_episodes`, stops the training two checkpoints after the
first one that passes (at least 205 of 256 episodes succeed), repeats the last
evaluation with every body mass scaled, and writes one `run_record.json` per
`(task, method, seed)`:

```bash
python -m scripts.benchmark.rl.training_runs.run_one runs/cartpole/apg_s0 \
  --agent embodichain/extensions/tasks/configs/tasks/classic_control/diff_cartpole/agents/apg.yaml \
  --seed 0 --checkpoint-steps 524288

python -m scripts.benchmark.rl.training_runs.summarize_runs runs/*/*/run_record.json
python -m scripts.benchmark.rl.training_runs.metric_figures \
  --records runs/*/*/run_record.json --out figures
```

The records give the success rate against environment steps, against training
time and under scaled physics parameters as curves with a band over seeds, and
the steps and time to the first pass as a table with the range over seeds.
`measure_engine` adds the simulation throughput, the memory of a rollout and
its backward pass, and a finite-difference check of the gradient. The rules of
a run, the fields of the record and the source of every number are listed in
`scripts/benchmark/rl/training_runs/README.md`. For a task with a deployment
for evaluation, such as `env.eval.yaml` of the Kuka-Allegro tasks, pass it
with `--test-gym-config`.

(rl-apg-pointmass)=
## Isaac Lab task ports

Eighteen Isaac Lab v3 reinforcement-learning tasks are available as standard
`DifferentiableEnv` tasks. Each one is a single task that serves every method:
its `agents/` directory holds `ppo.yaml`, `apg.yaml`, `shac.yaml` (CUDA-graph
SHAC) and `shac_eager.yaml` where the method applies, all launched with
`embodichain train-rl --config <agent yaml>`.

| # | Isaac Lab task | Environment | Config directory under `configs/tasks/` |
|---|---|---|---|
| 1 | Cartpole | `DiffCartPole-v1` | `classic_control/diff_cartpole` |
| 2 | Cart double pendulum | `DiffCartDoublePendulum-v1` | `classic_control/diff_double_pendulum` |
| 3 | Ant | `DiffAnt-v1` | `locomotion/diff_ant` |
| 4 | Humanoid | `DiffHumanoid-v1` | `locomotion/diff_humanoid` |
| 5 | ARL multirotor hover | `DiffArlHover-v1` | `classic_control/diff_arl_hover` |
| 6 | Cartpole from camera | `DiffCartPoleCamera-v1` | `classic_control/diff_cartpole_camera` |
| 7 | ARL multirotor navigation | `DiffArlNav-v1` | `classic_control/diff_arl_nav` |
| 8 | Cartpole showcase | `DiffCartPoleShowcase-v1` | `classic_control/diff_cartpole_showcase` |
| 9 | Franka drawer | `DiffFrankaDrawer-v1` | `manipulation/diff_franka_drawer` |
| 10 | OpenArm drawer | `DiffOpenArmDrawer-v1` (`clamp` deployment, `env.clamp.yaml`, `agents/*.clamp.yaml`) | `manipulation/diff_openarm_drawer` |
| 11 | SO-101 keyboard | `DiffSo101Keyboard-v1` | `manipulation/diff_so101_keyboard` |
| 12 | Allegro cube reorientation | `DiffAllegroReorient-v1` | `manipulation/dexterous/diff_allegro_reorient` |
| 13 | Shadow hand reorientation | `DiffShadowReorient-v1` | `manipulation/dexterous/diff_shadow_reorient` |
| 14 | Shadow hand from camera | `DiffShadowReorientCamera-v1` | `manipulation/dexterous/diff_shadow_reorient_camera` |
| 15 | Shadow hand handover | `DiffShadowHandover-v1` | `manipulation/dexterous/diff_shadow_handover` |
| 16 | Kuka-Allegro lift | `DiffKukaAllegroLift-v1` | `manipulation/dexterous/diff_kuka_allegro_lift` |
| 17 | Kuka-Allegro reorientation | `DiffKukaAllegroReorient-v1` | `manipulation/dexterous/diff_kuka_allegro_reorient` |
| 18 | Kuka-Allegro from camera | `DiffKukaAllegroLiftCamera-v1`, `DiffKukaAllegroReorientCamera-v1` | `manipulation/dexterous/diff_kuka_allegro_lift_camera`, `manipulation/dexterous/diff_kuka_allegro_reorient_camera` |

Notes on what the standard form changes relative to the Isaac Lab settings:

- The drawer tasks count the drawer as opened only while both finger pads hold
  the handle bar. `DiffOpenArmDrawer-v1` keeps its original reward as the
  default deployment and offers this one as the opt-in `clamp` deployment.
- Isaac Lab limits joint speeds inside the solver. The standard transition has
  no per-substep state constraint, so the tasks run without that limit.
- The hand, Kuka and Franka tasks author effort limits on the drive actuators
  with `joint_drive_props.actuator_effort_limit`.
- Contacts of the in-hand tasks switch inside a finite-difference step, so the
  standard test checks their gradients for finiteness rather than against a
  two-point difference.
- The camera tasks draw their images in task code by default. The CartPole and
  Kuka-Allegro images are differentiable; the Shadow image carries no gradient.
  `DiffCartPoleCamera-v1`, `DiffShadowReorientCamera-v1`,
  `DiffKukaAllegroLiftCamera-v1` and `DiffKukaAllegroReorientCamera-v1` also
  have a `camera` deployment (`env.camera.yaml`, `agents/*.camera.yaml`) that
  reads the frames from the scene camera instead.
- The agent configs of the state-observation tasks train 4096 parallel
  environments (`trainer.num_envs`) and score 256 held-out environments. The
  CartPole PPO agent keeps its earlier recipe with only `num_envs` and the
  fields that depend on it changed. CUDA-graph SHAC of the Franka drawer, the
  OpenArm `clamp` deployment and the two Kuka-Allegro state tasks keeps 256,
  because the captured graph does not fit an 80 GB GPU at 4096. The image
  tasks, the OpenArm default deployment and the CartPole `shac` and `ahac`
  agents keep their earlier counts.
- `DiffCartDoublePendulum-v1` has a `bound_charge` deployment
  (`env.bound_charge.yaml`, `agents/apg.bound_charge.yaml`) for pure APG. A
  terminated episode loses the reward of its remaining steps, and the reward
  gradient alone does not show that loss: on the default deployment APG keeps
  the links up but runs the cart off the rail from the hard starts. The
  deployment charges each step for moving the cart towards the end of the rail
  or the first link towards horizontal and refunds a step back (`bound_charge`
  in `tasks/utils/smooth_reward.py`). In the discounted return of the learner
  an episode that ends on a bound then pays the reward of one balanced episode,
  discounted from its last step, and a detour that returns pays nothing. The
  plain sum of the charges is not that amount, so `discount` has to be the
  discount of the learner. Observation, action, reset, termination and success
  are unchanged.
- Each task reports the per-episode success that the standard score counts
  (`info["success"]` at the end of the episode); the task docstring states the
  criterion, since Isaac Lab defines none for most of these tasks. The walkers
  succeed when they reach the time limit at least 15 m further along x without
  falling, and the ARL hover when it ends within 0.5 m of its target.
- The walkers reset as the Isaac Lab v3.0.0 tasks do: every joint starts
  within 0.2 rad of the rest pose and 0.1 rad/s of rest, and an episode lasts
  16 s. Their observation leaves out the joint wrenches at the feet, which the
  differentiable state does not provide. The default reward weighs progress by
  2 and the joint power of the ant by 0.01, where the Isaac Lab reward has 1
  and 0.05.
- `DiffCartPoleShowcase-v1` is `DiffCartPole-v1` with the pole-first
  observation order of the Box-Box showcase preset. In Isaac Lab v3.0.0 the
  showcase inherits reset, reward and termination from the CartPole task.
- The default rewards are smooth versions of the Isaac Lab rewards: hard
  conditions become soft gates and a penalty grows before a termination bound
  is reached, so the reward has a gradient where the Isaac Lab reward is flat.
  The `isaaclab_reward` deployment of a task (`env.isaaclab_reward.yaml`,
  `agents/ppo.isaaclab_reward.yaml`) trains PPO on the Isaac Lab reward
  itself. It sets `env.extensions.isaaclab_reward`, which changes the reward
  only: observation, action, reset, termination and success stay those of the
  default deployment. `DiffArlHover-v1` and `DiffShadowHandover-v1` have no
  such deployment because their default reward is the Isaac Lab reward.
- The PPO agents of `DiffShadowReorient-v1` (`agents/ppo.yaml` and
  `agents/ppo.isaaclab_reward.yaml`) take the PPO settings of the Isaac Lab
  recipe of that task: a 512-512-256-128 network, an initial action std of
  1.0, a value coefficient of 1.0 and a target KL of 0.016. They also set
  `trainer.random_initial_episode_progress`, which starts the training
  environments at random points of their time limit as the training library
  of that recipe does. An update takes 32 steps of 4096 environments where the
  recipe takes 16 steps of 8192, the same number of samples per update and in
  total.
- `DiffFrankaDrawer-v1` has a `touch` deployment (`env.touch.yaml`,
  `agents/ppo.touch.yaml`) for PPO. It sets two opt-in terms of the clamp
  reward. `clamp_drawer.effort` charges the gap between the arm command and
  the arm position, which keeps the command inside the joint range.
  `clamp_drawer.touch` pays the opening terms only at the steps where both
  finger pads touch the handle, the contact the success measure counts. The
  hold measure of the reward is a function of the pad poses and stays near its
  full value with a pad a fraction of a millimetre off the bar, so a PPO
  policy whose command alternates between two values from one control step to
  the next lifts one pad off the bar on every other step without losing
  reward. The contact condition has no gradient. The agent uses observation
  normalization, 24-step rollouts, an initial action std of 0.5 and
  `trainer.random_initial_episode_progress`. Observation, action, reset,
  termination and success are unchanged.
- The Isaac Lab v3.0.0 reward of the Franka drawer charges arm joint speeds
  above 0.3 rad/s and belongs with the action of that task. The
  `isaaclab_reward` deployment of `DiffFrankaDrawer-v1` therefore also sets
  `env.extensions.isaaclab_action`: an arm action spans the middle 90% of each
  joint range, the arm target moves 1% of the way to it per control step, and
  the gripper is open or shut. The deployment also takes the drive and the
  16 s episode of the Isaac Lab task: the arm stiffness authored in its Franka
  asset (1000, 1000, 750, 750, 300, 300 and 300 N m/rad from base to wrist)
  with a damping of 80, and that asset's finger stiffness of 350 N/m and
  damping of 10 N s/m. The default deployment keeps the home posture plus the
  action as arm target, an arm stiffness of 80 and an 8 s episode.
- `DiffAllegroReorient-v1` adds a reward of 1 per control step while the cube
  stays in the hand. A cube at rest lies 3 to 9 cm from the anchor, where the
  distance term outweighs the orientation term, so without it an episode
  scores higher by dropping the cube at once than by holding it.
- The SO-101 keyboard agents use an unbounded policy mean
  (`last_activation: null`), as the Isaac Lab Gaussian policy does: the action
  is a joint-target offset of `0.02 * a`, and holding the arm against gravity
  takes `|a|` of about 1.5 at the elbow.
- A scene replicates the same bodies in every world, so each Kuka-Allegro world
  holds six of the sixteen Isaac Lab object shapes, uses one and parks the
  others. Score a trained policy on the `evaluation` deployment
  (`env.eval.yaml`).

## Examples and evaluation

| Example | Host & transition | What to run |
| --- | --- | --- |
| **Differentiable MuJoCo Suite** | Gym `DifferentiableEnv` (`dynamics` DexUni analytic adjoint): `ForceSlide-v1`, `DiffQuadrupedTrack-v1`, `DiffPegInsert-v1`, `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffCartPole-v1`, `DiffOpenArmDrawer-v1`, `DiffCartDoublePendulum-v1`, `DiffArlHover-v1`, `DiffAnt-v1`, `DiffHumanoid-v1`, and the other Isaac Lab ports listed under [Isaac Lab task ports](#isaac-lab-task-ports). | Launch paired `agents/{shac,ahac,ppo,grad_advdr}.yaml` via `embodichain train-rl --config ...` or run `scripts/benchmark/rl/differentiable_rl.py` (with `--eval-ood-corners` on `force_slide`). |
| **DifferentiableHover** | Gym `DifferentiableEnv` (`kinematics` FK velocity and `dynamics` DexUni force + Grad-AdvDR). | Launch `apg.fk.yaml` or `apg.yaml` in {ref}`Differentiable Gym launch <rl-training-launch>`. No extra robot assets required. |
| **PointMass** | Lightweight `learning_env` (analytic equations). | Compare `apg.yaml`, `apg_actor_critic.yaml`, and `ppo.yaml` on the same dynamics in {ref}`PointMass recipes <rl-training-launch>`. |
| **NeRD CartPole** | Lightweight `learning_env` or Scene `ndm` provider (`NeRDTransition`). | Set the recipe checkpoint to a matching export and run `learning/nerd train-policy` as shown in the {doc}`NeRD guide </resources/models/neural_dynamics/nerd>`. |
| **G1 / H1 + RWM** | Lightweight `learning_env` (`MotionModelEnv` + online RWM, `fixed_horizon`). | [SuperMimic on Unitree G1 / DexForce H1](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md) walks through replay collection, world-model fitting, APG Actor-Critic updates, and physical evaluation. |

The G1 and H1 tracking presets enable
`env.extensions.motion_tracking.reference_displacement`. Physical and
predicted rollouts both express future reference positions in the current
reference frame for the actor. The critic uses the robot frame. Orientation
targets remain relative to the robot in both paths. Set the option to
`false` for the original actor input that requires robot XYZ. RWM evaluation
and resume preserve that input for checkpoints saved before this option.

(rl-apg-evaluation)=

- **Model prediction.** Replay recorded controls open loop from the same
  initial states and compare predicted versus measured trajectories across
  rollout horizons.
- **Policy performance.** Evaluate saved policies closed loop in an independent
  `same_step` environment. For differentiable Gym runs, headless
  `embodichain eval-policy <run>` inherits the saved Gym renderer
  (`no-render`) unless overridden. Fixed-horizon model environments must be
  evaluated in their corresponding physical task rather than an episode-count
  evaluator.

The G1 recipe provides `evaluate_world_model.py` for model prediction and
`evaluate_online.py` for closed-loop policy evaluation. The
[NeRD policy benchmark](https://github.com/DexForce/EmbodiChain/blob/main/scripts/benchmark/rl/nerd_policy.md)
also evaluates trained policies against matched analytical physics.
