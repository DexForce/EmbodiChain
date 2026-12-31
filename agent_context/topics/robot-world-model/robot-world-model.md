# Robot world model

## Ownership and entry points

`embodichain.extensions.models.dynamics.rwm` is the canonical model package. Its `model.py`
owns body-frame state increments; `kinematic.py` owns `KinematicWorldModel`,
with heading-frame increments and full-body FK features. `robot_state.py` owns the
canonical state representation and SO(3) transforms. They have no simulation or example
dependency. Shared MLPs/normalizers stay in core `learning.models`; optimizer
updates, run artifacts and recovery stay in [SL](../supervised-learning/supervised-learning.md).

`supervised.py` owns the autoregressive objective and replay-window adaptation.
`predictor.py` retains graph-connected prediction state. `sl_recipe.py` exports
`build_rwm_trainer` for `train-sl`; the same symbol is exported from the model
family. `examples/learning/rwm/` owns controlled corpus generation and acceptance
through `embodichain run-example learning/rwm`; private support is not a model API.
The [RWM guide](../../../docs/source/resources/models/neural_dynamics/rwm.md) owns the
user-facing principles, tensor layout, prediction and replay examples.

`examples/learning/motion_tracking/fit_world_model.py` collects official G1 physical
transitions and fits the kinematic variant through the same `SupervisedLearner`.
Task/reference data remain outside the model package.

## State, graph and data boundaries

Canonical state is position, row-major body-to-world rotation, world linear and
angular velocity, then ordered joint positions and velocities. Both variants use
right-multiplied exponential rotation coordinates. The kinematic variant uses
heading axes for position/linear-velocity changes and each state's own body axes
for angular-velocity changes. Its input features share
`compute/kinematics/features.py` with tracking tasks.
Fixed control period, action semantics and joint order enter model/checkpoint
identity. Normalization changes only from explicitly selected measured training
transitions and is frozen during prediction differentiation.

The objective retains the full multi-step graph and excludes invalid suffix
padding before model/error arithmetic. Predictor reset allocates replacements,
preserving outstanding results and gradients through unselected rows. Freeze
model parameters and normalization for action/state differentiation, and finish
dependent backward work before changing weights. The objective supports explicit
feature weights and temporal mean/sum reduction; complete-window adaptation
rejects episode-crossing or unusable transitions before graph construction.

`embodichain/learning/dynamics/replay.py` owns the bounded device ring,
episode boundaries, window selection and sampler RNG. Append copies detached
physical transitions before reset. Sampling returns owned tensors. The RWM
`replay.py` adapter projects complete windows to model fields. Tracking declares
auxiliary fields, supplies the tilt preference mask and reconstructs observation
history. Use `history_complete` to reject overwritten history while allowing
real episode-start padding. Acquisition, reset and refill remain caller-owned.

## Validation

`tests/models/dynamics/rwm/` covers state transforms, replay ownership/boundaries,
NaN padding, state/action gradients, model identity and exact offline recovery.
The controlled three-seed fitting protocol and its unchanged acceptance gate
live in `examples/learning/rwm/README.md`; historical reports retain their
recorded source/data hashes. These runs qualify fitting/interfaces, not robot
policy performance.

## Online motion learning

`tracking/motion_tracking.py` registers `MotionTrackingRL-v1`. Pair one deployment
in `configs/tasks/locomotion/tracking/motion_tracking/` with one algorithm from
`presets.yaml`. Shared `agents/` templates use `trainer.gym_config: null`.
Bind them with `train-rl --gym-config`. The robot keys select Newton with MuJoCo Warp
(`env.mujoco_warp.yaml`). Keys ending in `_dexuni` select Newton with DexUni
(`env.dexuni.yaml`).
A deployment also selects a floating embodiment and a robot-owned
`robots/<vendor>/<model>/motion.yaml` layout plus a `tracking.yaml` profile. Read `robots/motion.py`
for drive tables, foot collision pads, joint order and optional signed symmetry.
The deployment also sets `motion_path`. `_deployment.py` resolves options. `_scene.py` configures managed actions.
`MotionTrackingEnv` owns the Gym lifecycle and pre-reset measurements.
PPO and model-based recipes use the same physical task registration.

The optional `workflow.corpus` binds the complete training split built by
`examples/data_pipeline/motion/prepare_mixture.py`. Dataset selection and
recording isolation live in `data_pipeline/datasets/motion/corpus.py`.
Use the public `MotionCorpus` splits and their defaults for training and
evaluation. `motion/sampling.py` records actual termination bins before reset. These
physical starts are independent of learning-window sampling. Only the
standalone evaluator selects a paired held-out split via `--generalization`.
The `lafan1` preset preserves original scoring and sampling. It and
`bones_seed` are train-only. The `mixed` preset and custom recipes with
a held-out split support independent evaluation.
Carry the resolved corpus alongside the gym configuration. Independent evaluation verifies both motion identities and the saved candidate and split fingerprint before scoring without LAFAN1 anchors. Group results by `MotionSplit.sources`.

`embodichain.extensions.models.policy.motion_tracking` owns the goal encoder/decoder actor
and scalar or histogram critic. The official task's `tracking/motion_model.py` composes shared
FK, reference queries and reward/continuation rules into a tensor-only environment.
Replay starts include clean history, previous actions, physical context and frame
progress. Clip suffixes use validity masks; a complete horizon retains gradients
until the trainer finishes backward, then `detach_state()` preserves values and
reference progress without drawing new noise.

`MotionModelEnv` declares `ndm` and `fixed_horizon`. Checkpoint replay
restores the same reference window, history, noisy actor and critic inputs
and private RNG. It never resamples Replay inside a reverse block.
See [differentiable environments](../differentiable-env/differentiable-env.md).

G1, H1 and RP1 use `MotionTrackingTask.goals` during collection and imagination.
With `env.extensions.motion_tracking.reference_displacement` enabled (default),
the actor sees future displacements in the current reference frame and
orientations relative to the robot. A heading preview expresses both in the
reference heading frame. Only the critic goal uses measured XYZ. For
`actor_body_errors`, `MotionTrackingTask.actor_features` derives local
link errors from measured history and the first preview frame. Keep clean
world-model features separate, including when batching both FK calls.
Self-contained checkpoints bind the policy to the observation settings and
deployment. Training and evaluation require the saved identity, configuration
and policy. Under `env.extensions.motion_tracking.task`, `future_offsets` and
`align_body_velocity_heading` control preview timing and the reward frame.
`evaluation/drift.py` owns the [drift metrics](../../../docs/source/overview/rl/model_based.md#measuring-drift)
used by the shared physical RWM evaluator.

The tracking package registers the `motion_tracking` workflow for `train-rl`
and `eval-policy`. Under `tracking/`, `_config.py` expands compact
selectors and validates all model-based recipes. The registry resolves a
unique `workflow.preset` without an explicit policy block. Prefill covers
both the deployed history and the world-model horizon. `trainer.gym_config` picks
the deployment. `trainer.num_envs` counts physical worlds and
`workflow.learning_batch` counts imagined starts. `collections`, `snapshot_every`,
`checkpoint_every` and `eval_every` all count collections. `workflow.py` maps
an absolute policy update request to a physical collection target.

`_training/session.py::TrackingSession` binds the measured and imagined
environments to the same task, reference and world model. Its
`TrackingCollector` publishes pre-reset successors. `TrackingCheckpoints` maps
learner-owned state to schema 8 or 9 and validates the corpus, optimizer
groups, counters and RNGs before loading. A relocated corpus retains its digest
and ordered clips. Preserve the imported model's source identities separately
when checking held-out data.
`_training/learning/method.py`
applies the method's model, mirroring, window selection, optimizer and decay
rules. All deployments honor profile `absolute_joints` unless full reference
residuals are enabled. `_storage/identity.py` binds controls to the robot.
`_storage/checkpoint.py` persists the resolved deployment. `evaluation/runner.py`
loads either format and records the training identity for curve comparisons.
`evaluation/physical.py` collects the same pre-reset successors for task and
contact scoring. `evaluation/protocol.py` reads the optional contact score, library
counts and anchor path from `env.extensions.motion_evaluation` independently
of the robot profile. It validates clip-local windows and owns turn scoring
and checkpoint ranking. Every deployment ranks by completion, coverage
and normalized task return. Optional `contact_return` only affects contact
qualification. `prepare_evaluation` removes training perturbations before
the physical evaluator and PPO instantiate the task. The evaluator detects signed turns with
`evaluation/protocol.py::signed_turn_windows`.
`learning.dynamics.OnlineModelBasedLoop` binds the tracking callbacks to
`OnlineModelBasedSchedule`. Only the schedule consumes fractional credit.
The fixed presets preserve schema 8 schedule keys. For custom schedules use
the cycle and batch coordinates for refresh timing and supply cumulative
elapsed seconds when a timed switch is active.
`_training/learning/online.py` applies the task's normalization cadence,
calls `RWMFitter`, freezes the world during `DifferentiableTrainer.update_once()`
and averages successful actor updates. Muon and EMA live in `learning.optim`. For CUDA fitting, `workflow.execution.fit_cuda_graph` selects
`_GraphWorldLearner` in `extensions.models.dynamics.rwm._graph_learner`. It captures the complete-window loss
and parameter gradients with `CUDAGraphCallable`. Capture uses its own cuBLAS
workspace because compiled policy recording can release eager workspaces
between model updates. The supervised learner
still owns clipping, finite checks and optimizer steps. Graph buffers are
process-local and reset on restore. `compile_fit` separates compiled prediction
and scoring within that graph. Structured models can use `actor_geometry`
to batch or compile full-horizon scoring while keeping the actor recurrent.
`_training/pipeline.py` coordinates the lagged actor and staged fits.
Checkpoints wait for published rows. A frozen tail is consumed only after
live refill. `_training/practice.py` owns the trailing snapshot window.
`wm_staged_batches` defines which batches see the previous replay snapshot.
`execution.overlap_collection` lets the fitter read that snapshot while
the main thread measures the new transition. Join before ring publication.
Under `compile_mode: null`,
`policy_cuda_graph` captures the complete imagination and backward pass in
`learning/rl/bptt.py` and minibatch fits in `apg_actor_critic.py`.
Keep start sampling, finite checks and SOAP basis changes outside capture.
`xmimic_v6` enables local dynamics, signed network projection, a 32-bin
critic, NorMuon and an update-based EMA. `_risk.py` indexes training
events for delayed physical rechecks. The short LAFAN1 recipe disables
the event index. `MotionModelEnv.prepare_differentiable_rollout` chooses
the horizon and batch from the restored rollout index. Invalidate graph
buffers on either shape change. Do not infer the optimizer, observation
layout or checkpoint schema from the preset name.
Use `optimizer_cuda_graph` independently for regular SOAP updates.
See the [model-based training guide](../../../docs/source/overview/rl/model_based.md#cuda-graph-replay-for-online-world-model-fitting).

`_training/loop.py` controls durable publication and evaluation order.
`_storage/metadata.py` owns run metrics. `_storage/checkpoint.py` maps the
participating learners, sampler, schedule, EMA and named RNG streams to
schema 8 for the fixed presets. `_storage/identity.py` projects a copy of
inactive settings for older readers. Active curriculum, clock and pipeline
components participate in schema 9. Ignore corpus path changes only when
comparing verified identities.
Keep both locators on disk for old readers.
Normalize pre-corpus
schema 8 metadata at the checkpoint boundary using the saved task path
and original sampler defaults. Default evaluation checks the saved motion
digest and clip order for both standalone archives and corpus runs.
Commit `latest.pt` and the manifest before online evaluation. Trim interrupted
metrics before any new phase records. All deployments refill measured replay.
Keep the synchronization interval fixed on resume. See
[solver-world resets](../simulation-system/lifecycle.md) for sparse MuJoCo inputs.
`agents/supermimic.yaml` selects the full recipe. The `model_based*.yaml`
variants cover functional, development and fixed-world-model checks.
The full recipe uses 60,000 collection iterations, no model-only warmup and
24,000 Actor / 240,000 WM / 480,000 Critic updates. Its default physical route is
selected by the deployment. `checkpoint_every: 0` retains final checkpoints only.
`--wm-checkpoint` initializes the fixed-model recipe from fitted or online WM
weights, while `--no-evaluate-final` separates successful training from evaluation.
Use `embodichain train-rl --config <recipe> --gym-config <deployment>`.

The full recipe enables `workflow.execution.compile_mode: reduce-overhead` for the actor, complete
WM objective, tensor-only model transition and reference-window FK. Sampling and episode bookkeeping
remain outside compiled regions. `compute/kinematics/matrix.py` shares fused compiled FP32/FP64 small-matrix
products across FK, model integration and task features. The tracking environment
and kinematic world model opt into Warp for supported eager FP32 CUDA trees.
The general tree defaults to Torch. Preserve the fallback for unsupported
joints, batches, compilation and higher derivatives. Tracking orientation error computes the squared shortest angle
directly from rotation trace and antisymmetric entries. The model environment has
no auto-reset and supplies next observations without a redundant terminal copy. Actor compilation
uses `nn.Module.compile`, preserving parameter ownership and checkpoint keys.
Ordinary partial resets use dynamic compilation when requested. With
`masked_reset`, tracking captures deterministic transition math and common
reset sizes before collection. Keep simulator writes and sampling outside
those graphs. Replay can omit Gym-only copies, but pre-reset states and
public observations must outlive the next replay. `TrackingSession.update`
opts into `model.first_order_updates()` for structured integration and
contact kernels. Leave higher-order computations outside that scope.
Baseline motion recipes use fused Adam on CUDA and ordinary Adam on CPU.
`_components.py` owns the typed `workflow.method` and `workflow.execution`
defaults and component checks. `_config.py` merges preset and recipe overrides.
Nested task defaults fill only missing deployment leaves. The input selector
`workflow.preset` becomes `workflow.source_preset` in the resolved configuration.
`_storage/identity.py` owns the effective learning settings and curve digest.
Resume checks these settings, the LR counter and ordered optimizer groups.
Execution switches are invocation-local. Positive priority and mirroring
fractions must round to at least one window each.
The structured
model in `dynamics/rwm/_structured.py` fits velocity-driven corrections from
the root/joint feature prefix. Its loss uses full increment statistics.
Under `_training/learning/`, `symmetry.py` owns reflection and actor projection,
`method.py` binds named optimizers and learning rates, and `sampling.py`
selects usable windows before reflection with one optional capture path.
`replay_cuda_graph` and `optimizer_cuda_graph` are independent of fitting.
`execution.py` reports fallback status. RWM and Muon request isolated
cuBLAS workspaces from `utils.cuda_graph.CUDAGraphCallable`. The `evaluation_weights` function in
`_storage/checkpoint.py` selects the evaluation actor and buffers. Both evaluators use
`_storage/checkpoint.py:load_evaluation_state`. EMA follows successful
projected actor updates. Ordinary collection uses live weights. Exam and screening actors are explicit. For paired ablations,
`session.py` isolates policy initialization, replay starts and exploration.
Restore those random streams with the training state.
The task applies the reference residual once, during conversion to joint
setpoints. Observation history uses the reference frame at each recorded
time. The `blinkmimic` preset selects BlinkMimic 2 and fixes friction
and torso offset per world. Encoder bias still resets per episode.
Full checkpoints include EMA state when enabled. `evaluate.py` and `screen.py`
can select `--actor live|ema` from a full checkpoint. Match the reported
source as well as the file digest. Timed EMA and model-budget switches
restore elapsed time independently of the export deadline. For XMimic v6
and BlinkMimic 2, keep physical evidence in `tracking/_curriculum.py`,
review and exam sampling in `_review.py` and `_exam.py`, and sparse
state storage in `_start_cache.py`. Keep model windows and actor starts
in separate `_training/learning/` stores. `_training/practice.py` owns
collection roles and the measured progress clock. Only measured transitions can
train the world model. On exam role changes, cut replay histories before
refilling at the first switch. Keep prefix screening separate from the persistent
nominal EMA stream in `_training/learning/deployment.py`. The latter supplies
actor starts only. Keep `_contact.py` labels and their imagined reward out of
physical scoring. `evaluation/screening.py` audits a frozen model
on the training split. Never use held-out outcomes as practice signals.
XMimic v6 and BlinkMimic 2 opt into `method.bound_critic`. The training session derives
the discounted value ceiling from the maximum imagined reward and APG discount.
Keep the target bounds separate from scalar regression and histogram support.
Use the [curriculum guide](../../../examples/learning/motion_tracking/curricula.md)
for the comparison protocol.
See the [G1 preset guide](../../../examples/learning/motion_tracking/README.md#compact-tracking).
The differentiable trainer releases consumed rollout snapshots after gradient
accumulation and normalization updates, before the next collection or Critic fit.
`episode_context_in_info` controls JSON provenance output independently of episode
validity checks. Both options are runtime settings outside checkpoint identity.

`evaluate.py` loads a checkpoint in a separate physical process and runs
all selected clips from their first frame, with deterministic actions, no observation
or reset noise and a full-clip horizon. Optional trajectories contain states and matching references, active masks,
joint and link names, the robot profile and the first reference frame. Replay
loads the profile’s asset and calibration. Per-clip failures and normalized full-clip return measure
convergence. The [online recipe guide](../../../examples/learning/motion_tracking/README.md)
owns commands and output semantics. `latest.pt` retains complete learning state;
`policy-NNNNNN.pt` retains evaluation weights at configured save/evaluation intervals.

Quality evaluation defaults to `--mode quality`; `--mode physics-regression`
requests Warp run-to-run determinism. `--max-steps` bounds a functional check and
marks the result as a partial-horizon evaluation. Evaluation records its own
hardware, software, precision and data provenance.

`evaluate_world_model.py` loads a frozen online checkpoint and collects fresh
physical episodes under policy or reference-PD control. `_world.py`
shares model construction, physical stepping and replay storage with training.
`evaluation/rollout.py:load_prediction` restores the frozen networks and
allocates only the requested evaluation buffer. It requires no training
sampler, optimizer or imagined environment. The example compares open-loop
predictions and a state-hold diagnostic at 1/8/16/32 steps, respecting episode
boundaries and retaining model/normalizer values. State, reward and termination
errors measure each prediction endpoint; the supervised training loss aggregates
weighted errors over its fitted window. Training results also expose actual Adam
step ranges and per-invocation first-call durations, including lazy initialization.

Use `retarget.py` for cross-robot and BVH reference conversion. See the
[offline data contract](../data-pipeline/data-pipeline.md#reference-motions)
and the [comparison guide](../../../examples/learning/motion_tracking/README.md#compare-g1-h1-and-rp1).

`examples/data_pipeline/motion/prepare_lafan1.py` downloads the pinned G1 retargeting
source and preserves original-data, retargeting-project and download-mirror
notices. The `UnitreeG1Motion` asset supplies geometry independently.
`download_pretrained.py` resolves a model revision once and downloads
the G1 (default) or H1 inference bundle from `DexForceAI/embodichain_model`.
The record stores the immutable revision. G1 includes the learned dynamics
model. The H1 policy lives under `policies/dexforce-h1-motion-rwm-dexuni`
and supports `eval-policy --pretrained`. H1 also ships an ONNX actor that takes
a local ten-frame window. See `h1_onnx.py` for joint order and memory handling.
`replay.py` consumes the self-contained evaluation NPZ and uses public
`RobotMarkers` and `SimulationManager.sync_render_state()` for FastRT playback
without physics steps. The visualization interfaces are supplied by #833.

The model-based schedule owns learning order and update credit. Device replay
owns measured episode sequences. Track `wm_only_cycles` separately from policy
updates. `wm_switch_cycle` changes the number of fits without changing collection
credit. Profile with `scripts/benchmark/learning/motion_tracking.py` in a
separate invocation from the time-limited run. The
[G1 workflow guide](../../../examples/learning/motion_tracking/README.md#train-from-scratch)
defines padding, masks and controls.
