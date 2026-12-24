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

`replay.py` owns fixed-byte-budget device storage. Append copies detached,
owned physical transitions before reset. Windows/history respect episode
boundaries and ring overwrite; sampling returns owned tensors. Declared auxiliary
fields preserve task progress and controls within the allocation budget. Use
`history_complete` to exclude starts whose required history was overwritten;
real episode-start padding remains complete. Acquisition, reset and optional
replay refill remain caller-owned.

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
`presets.yaml`. The two shared `agents/` templates use `trainer.gym_config: null`.
Bind them with `train-rl --gym-config`. G1 and RP1 share the physical `env.yaml` component.
The deployment chooses a robot-owned
`robots/<vendor>/<model>/tracking.yaml` profile and a state layout.
`_deployment.py` resolves shared options. `MotionTrackingEnv` owns the single
Gym lifecycle and pre-reset measurements. `_scene.py` configures managed actions
and `_packed.py` stores forward-only tensors in `PackedState`. Read
`robots/_motion.py` for drive calibration, joint order and signed symmetry.
PPO and model-based recipes use the same physical task registration.

`embodichain.extensions.models.policy.motion_tracking` owns the goal encoder/decoder actor
and scalar critic. The official task's `tracking/motion_model.py` composes shared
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
orientations relative to the robot. Only the critic goal uses measured XYZ.
Self-contained checkpoints bind the policy to the observation settings and
deployment. Training and evaluation require the saved identity, configuration
and policy. Shared options `future_offsets` and `align_body_velocity_heading`
control preview timing and the reward frame. At the last
clip frame H1 imagination retains reward and clears continuation.
`_training/evaluation/drift.py` owns the [drift metrics](../../../docs/source/overview/rl/model_based.md#measuring-drift)
used by the shared physical RWM evaluator.

The tracking package registers the `motion_tracking` workflow for `train-rl`
and `eval-policy`. Under `tracking/_training/`, `config.py` expands compact
selectors and validates all model-based recipes. `trainer.gym_config` picks
the deployment. `trainer.num_envs` counts physical worlds and
`workflow.learning_batch` counts imagined starts. `collections`, `snapshot_every`,
`checkpoint_every` and `eval_every` all count collections. `workflow.py` maps
an absolute policy update request to a physical collection target.

The recipe controls seeded network order, critic initialization and policy
update grouping through `learning/method.py`. `session.py` binds the networks.
Backends supply replay fields, frame continuity, imagination, evaluation
dispatch and simulation state. The RP1 scene uses `roboparty/rp1/tracking.yaml`
and the 28-joint library built by `retarget_rp1.py`. Scene selectors share
the SuperMimic block in `presets.yaml`. The robot profile owns the default
motion path. Diagnostic collection alone requests `policy_action`. Packed
deployment resolution caps the saved learning batch at the physical count.
`learning/method.py` applies the `presets.yaml` method's model, mirroring,
optimizer, window selection and decay rules. Both layouts honor profile
`absolute_joints` unless full reference residuals are enabled.
Both backends bind controls to the resolved profile in `backends/__init__.py`.
`storage/checkpoint.py` persists the resolved deployment. `evaluation/runner.py`
loads schema 5 artifacts, checks the selected robot and emits the training identity for curve comparisons. `evaluation/metrics.py` reduces usable successors through termination.
Both layouts record the initial pose and bind resolved challenge windows at deployment. `evaluation/protocol.py` reads the optional contact score, library
counts and anchor path from `env.extensions.motion_evaluation` independently
of the robot profile. It validates clip-local windows and owns turn scoring
and checkpoint ranking. The converter and evaluator share
`embodichain.data_pipeline.datasets.motion.signed_turn_windows`.
`learning/online.py` composes
`OnlineModelBasedSchedule`, supervised replay fitting and frozen-model
`DifferentiableTrainer.update_once()`. For CUDA fitting, `wm_cuda_graph` selects
`_GraphWorldLearner` in `learning/online.py`. It captures the complete-window loss
and parameter gradients with `CUDAGraphCallable`. Capture uses its own cuBLAS
workspace because compiled policy recording can release eager workspaces
between model updates. The supervised learner
still owns clipping, finite checks and optimizer steps. Graph buffers are
process-local and reset on restore. See the [model-based training guide](../../../docs/source/overview/rl/model_based.md#cuda-graph-replay-for-online-world-model-fitting).

`loop.py` and `storage/checkpoint.py` share logging,
policy snapshots, trainer state and run manifests across G1 and H1 RWM.
Commit `latest.pt` and the manifest before online evaluation. Trim interrupted
metrics before any new phase records. G1 refills measured replay. H1 restores
it. Packaged G1 presets use every-step synchronization. Keep the interval
fixed on resume. See [solver-world resets](../simulation-system/lifecycle.md) for sparse MuJoCo inputs.
The task's `agents/model_based*.yaml` configs distinguish functional tests,
four-clip development, complete 40-clip convergence and frozen-WM policy tests.
The full recipe uses 60,000 collection iterations, no model-only warmup and
24,000 Actor / 240,000 WM / 480,000 Critic updates. Its default physical route is
`env.g1.newton.yaml` with the `mujoco_warp` solver; `env.g1.dexuni.yaml` retains the
DexUni alternative. `checkpoint_every: 0` retains final checkpoints only.
`--wm-checkpoint` initializes the fixed-model recipe from fitted or online WM
weights, while `--no-evaluate-final` separates successful training from evaluation.
Use `embodichain train-rl --config <recipe>`.

The full recipe enables `compile_mode: reduce-overhead` for the actor, complete
WM objective, tensor-only model transition and reference-window FK. Sampling and episode bookkeeping
remain outside compiled regions. `compute/kinematics/matrix.py` shares fused compiled FP32/FP64 small-matrix
products across FK, model integration and task features; eager calls retain Torch
matrix kernels. Tracking orientation error computes the squared shortest angle
directly from rotation trace and antisymmetric entries. The model environment has
no auto-reset and supplies next observations without a redundant terminal copy. Actor compilation
uses `nn.Module.compile`, preserving parameter ownership and checkpoint keys.
Physical collection starts its own CUDA graph step before copying measured data
into Replay. Partial-reset features use dynamic compilation without CUDA graph
capture; full-batch task analytics retain the selected compilation mode.
Baseline motion recipes use fused Adam on CUDA and ordinary Adam on CPU.
Both compact methods store their algorithm settings under `workflow.mimic`.
The structured
model in `dynamics/rwm/_structured.py` fits velocity-driven corrections from
the root/joint feature prefix. Its loss uses full increment statistics.
Under `_training/learning/`, `symmetry.py` owns reflection and actor projection,
`optimizers.py` owns Muon and Adam, and `sampling.py` captures replay sampling.
Both sampling paths use the same transition validity and gather operations.
`mimic_cuda_graph` is independent of the model fitting switch.
The G1 task applies the reference residual once, during conversion to joint
setpoints. Observation history uses the reference frame at each recorded
time. Reset friction and bias independently of the per-world torso offset.
Policy snapshots export the EMA actor. Full checkpoints include both actors.
See the [G1 preset guide](../../../examples/learning/motion_tracking/README.md#compact-g1-tracking).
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
physical episodes under policy or reference-PD control. It compares open-loop
predictions and a state-hold diagnostic at 1/8/16/32 steps, respecting episode
boundaries and retaining model/normalizer values. State, reward and termination
errors measure each prediction endpoint; the supervised training loss aggregates
weighted errors over its fitted window. Training results also expose actual Adam
step ranges and per-invocation first-call durations, including lazy initialization.

The DexForce H1 example `retarget_h1.py` delegates to
`embodichain.extensions.robots.dexforce.h1.retargeting.retarget_g1_library`.
The converter and tracking environment share the 50 Hz state layout, joint order
and contact checks in the H1 robot package. `evaluation/packed.py` uses the
same `signed_turn_windows` function as the conversion report.
H1 uses forward-only MuJoCo Warp, packed state and same-step resets without
randomized model context. Both layouts use `train.py` and `evaluate.py`.
Packed training commits
at policy update boundaries. Compact online evaluations and numbered snapshots
use the same EMA actor after the first update. `learning/method.py` shares the mirror,
optimizers, EMA and complete-window selection. `mimic_cuda_graph` captures
fixed-size gathers and optimizer work, plus the H1 model rollout in
`backends/packed_imagination.py`. For budgets, timing and snapshot selection see the
[comparison guide](../../../examples/learning/motion_tracking/README.md#reproduce-the-g1-and-h1-comparison).
See the [H1 workflow](../../../examples/learning/motion_tracking/README.md#train-and-evaluate-dexforce-h1).

The motion example's `prepare_lafan1.py` downloads the pinned G1 retargeting
source and preserves original-data, retargeting-project and download-mirror
notices. `download_pretrained.py` resolves a model revision once and downloads
the G1 (default) or H1 inference bundle from `DexForceAI/embodichain_model`.
The record stores the immutable revision. G1 includes the learned dynamics
model. The H1 policy lives under `policies/dexforce-h1-motion-rwm-dexuni`
and supports `eval-policy --pretrained`. H1 also ships an ONNX actor that takes
a local ten-frame window. See `h1_onnx.py` for joint order and memory handling.
`replay.py` consumes the self-contained evaluation NPZ and uses public
`RobotMarkers` and `SimulationManager.sync_render_state()` for FastRT playback
without physics steps. The visualization interfaces are supplied by #833.

The model-based schedule owns learning order and update credit; device replay
owns measured episode sequences. The
[G1 workflow guide](../../../examples/learning/motion_tracking/README.md#transition-replay-and-training-schedule)
defines padding, masks and controls.
