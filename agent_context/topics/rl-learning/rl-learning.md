# Reinforcement learning

RL orchestration lives in `embodichain/learning/rl/`; shared MLPs, normalization
and layers live in `learning/models` and `learning/layers`. Package exports stay
lazy; simulator imports stay in native Gym construction and lifecycle paths so
lightweight learning environments remain independent. Runtime teardown calls
the outer environment's `close()`. Gym handles recorder and simulation teardown,
including partial construction. Training and evaluation share that boundary.

## Entry Points

| Request | Owner |
|---|---|
| Unified training CLI/config assembly | `embodichain/learning/rl/train.py`; `embodichain train-rl` |
| Environment protocols and registration | `embodichain/learning/rl/env.py` |
| Offline learning-environment contract checks | `embodichain/learning/rl/env_checker.py` |
| Algorithm type, rollout kind and registry | `embodichain/learning/rl/algo/` |
| Policy API, registry and observation groups | `embodichain/learning/rl/policies/` |
| Standard collection/storage | `embodichain/learning/rl/collector/`, `buffer/` |
| Standard trainer and optimizer scheduling | `embodichain/learning/rl/utils/trainer.py`, `embodichain/learning/optim/` (re-exported via `utils/{config,optimizer}.py`) |
| Differentiable collection/training | `embodichain/learning/rl/differentiable_trainer.py`, `bptt.py`, `_truncated_bptt_cuda_graph.py`, `collector/` |
| Completed-episode evaluation | `embodichain/learning/rl/evaluation.py` |
| Checkpoint, manifest and policy Viewer | `embodichain/learning/rl/checkpoint.py`, `policy_evaluation/` |
| Official deployment/agent settings | `extensions/src/embodichain/extensions/tasks/configs/tasks/<domain>/<task>/agents/` |

The module training entry remains a compatibility path. Concrete settings come
from the selected config/classes, not example recipes. [Training details](training.md)
own checkpoint/resume, distributed behavior, APG safety and extension steps.
[Data assets](../data-assets/data-assets.md#pretrained-policy-bundles) own downloaded
RUN/cache/revision identity before evaluation uses the same runtime/loader.

## Configuration Resolution

JSON/YAML `trainer`, `policy` and `algorithm` blocks resolve environment first,
then policy/networks and algorithm config, and finally trainer by `rollout_kind`.
Dimensions are checked against built batched spaces. Policies live under
`learning.rl.policies`; generic model builders are not RL policy registries.

## Environment Paths

`trainer.gym_config` discovers installed task packages/init hooks, decodes the
Gym config, applies explicit runtime overrides and builds a registered env.
The selected Gym path supplies the base directory for its components, including
when a packaged training recipe runs from outside the checkout. An explicit
Gym symlink supplies its own filename and component directory during launch
and when writing checkpoint configuration snapshots.
Omitted renderer preserves file selection. Recording/eval camera demand is
resolved before the first World. Ordinary simulator tasks use standard rollouts.
An explicitly configured `DifferentiableEnv` with `supports_rl=True` can
use both differentiable algorithms (APG, APG Actor-Critic with `segmented`
[eager or `use_cuda_graph: true` built on `embodichain/utils/cuda_graph.py`],
`complete`, `checkpointed_bptt`, or `adaptive_truncated_bptt`/`ahac`) and standard
on-policy baselines (PPO, GRPO via `SyncCollector`, without distributed mode
or trainer events) through this entry. Supported task IDs declare RL capability or
use a configuration-owned `rl_task` host; [Gym configuration](../env-framework/configuration.md)
owns that registration. Direct Python callers arrange required discovery.

`trainer.learning_env` selects a registered factory/name/config. Optional online
resources pass by reference and cannot duplicate scalar config keys. Custom
policies may own `from_config` validation. Lightweight environments implement
`LearningEnvProtocol`; differentiable ones also implement `detach_state`, and
scheduled APG supplies the next complete horizon/objective scale. Legacy vector
environment names remain aliases. This path currently rejects distributed mode
and environment profiling; see [differentiable environments](../differentiable-env/differentiable-env.md).

For analytic MuJoCo dynamics, configure `solver_cfg.adjoint` (`MuJoCoAdjointCfg`)
on [Newton physics](../simulation-system/physics-configuration.md) with
`requires_grad=True` and bind named physics parameters through
`env.differentiation.params` (`embodichain.lab.differentiation.DiffPhysicsParamSpec`).
Named overrides replace only their selected rows in DexSim's live trainable
groups (nine keys including per-axis gravity). `GradAdvDRController` in `adversarial_dr.py` uses
bounded per-world parameters.
`trainer.bptt_options` is forwarded to the selected strategy. Independent
model horizons require a compatible complete or checkpointed strategy.
Do not route fixed horizons to the asynchronous episode evaluator.
Single-device simulator and lightweight training accept a `stop_on_checkpoint`
callback in `train_from_config`. It runs after manifest publication, including
the final save. Both training loops honor the decision at the update boundary.

The [Sharpa](../../../examples/learning/sharpa_inhand/README.md) and
[Wuji](../../../examples/learning/wuji_inhand/README.md) in-hand examples combine
native physics collection with world-model APG updates; they do not use the
simulator's `DifferentiableEnv` or differentiate contact physics.
Their READMEs own physical setup, resource profiles and checkpoint qualification;
native physics differences preclude strict upstream parity claims.

A registered policy family can supply a task-owned workflow with
`embodichain/learning/rl/_workflows.py`. Only recipes with an explicit
`workflow` or `trainer.workflow` block take this path before generic
environment assembly. The same provider scores motion runs in `eval-policy`.
See the [online motion workflow](../robot-world-model/robot-world-model.md#online-motion-learning).

## Rollout and Trainer Routing

| Kind | Trainer / payload | Algorithms |
|---|---|---|
| STANDARD | Trainer + SyncCollector + TensorDict RolloutBuffer | PPO, GRPO |
| DIFFERENTIABLE | DifferentiableTrainer + graph-connected segments | APG, APGActorCritic |

The standard store reserves a bootstrap slot beyond its transition count and
admits one unconsumed rollout. Actor/critic groups may differ; collection and
evaluation retain the declared ordering and statistics. PPO preserves old
Gaussian parameters for KL. Throughput uses transitions collected by the current
train call, separately from restored cumulative counters. [Execution and storage
boundaries](training.md#execution-and-storage-boundaries) own training-field
selection and batched metric reporting.

Differentiable collection does not detach into the standard buffer. Segmented
TBPTT and complete rollouts have different graph lifetimes; [update
semantics](training.md#update-semantics) own horizon, reset and normalization
boundaries. `detach_state()` neither resets nor resamples a task. Semantic
mask/type fields remain unnormalized. Actor-critic parameters are disjoint;
time truncation needs the full pre-reset terminal-observation batch, while hard
termination suppresses bootstrap. [Gradient details](training.md#actor-critic-gradients)
own critic normalization and empty-sample behavior.

`DifferentiableTrainer.update_once` exposes one collection/update boundary for
online workflows; its caller owns evaluation and persistence. Native locomotion
keeps task-owned actions/rewards and catalog-owned assets/defaults. Contact
accumulation and selected reset remain [sensor-owned](../sensor-system/contact-history.md).

## Native policy Viewer

`eval-policy --viewer` adapts the original task's reset/step/action/observation
path and owns its camera lifetime. Headless evaluation may use NoRender; Viewer
switches a saved NoRender config to Hybrid unless an explicit native renderer
is selected. Viewer with explicit NoRender rejects before simulation.

Native headless evaluation records the host's terminal outcomes for selected
episodes beside run/checkpoint identities. Viewer summaries include that
snapshot when available; both use host step results and retain scalar metrics.

Task camera presets/target poses stay task-owned. `_viewer_camera.py` handles
framing and tracking/free-view transitions through queued native operations, so
immediate readback may still be the previous rendered pose. Preserve manual
orbit/zoom and recorder view. Use
`tests/learning/rl/policy_evaluation/test_viewer.py` plus native qualification for
camera changes; the [evaluation guide](../../../docs/source/guides/policy_evaluation.md)
owns user controls.

`eval-policy --web` uses the same task adapter with a read-only native WebRTC
viewport. It requires an explicit finite positive episode, control-step or
duration budget so completion reaches report writing. Paused termination is
rejected because Web has no resume input; use auto-reset termination. External
Motion Policy Kit profiles do not expose Web configuration and are rejected.

Web camera operations remain on the World creator thread; recording timing belongs to
[visualization configuration](../sim-visualization/configuration.md).

## Composable actors and auxiliary objectives

`ActorCritic` accepts ordinary actor/critic modules and optional named
`AuxiliaryTask` objectives. An actor's `forward_with_features` supplies action
means and graph-connected features in one pass; ordinary actors retain their
existing forward path. The policy registers objective heads/buffers, aggregates
training-field declarations, evaluates losses and exports inference-only actors.
Shared actor/critic observations remain valid. `ContactPrediction` owns contact
labels, decoder and cross-entropy, including its actor-label isolation check.

Configuration selects `actor.type: temporal` with `TemporalActorCfg` fields in
`actor.network_cfg`, an ordinary MLP critic, and optional
`auxiliary_tasks.<name>.type: contact_prediction` declarations. Temporal networks
and history storage live in `policies/temporal.py`; objectives live in
`policies/auxiliary.py`. The temporal actor accepts only `official_v1`: current
followed by chronological history including current, with the matching input
normalizer. Environment observation producers use that same layout. There is no
separate proprioceptive policy adapter or historical encoder/history branch.
Component contracts record semantic settings, including parameterless objectives,
so equal neural tensor shapes cannot silently change training semantics on
resume. [Checkpoint validation](training.md#checkpoints-and-resume) owns schema
and configuration compatibility.

Named training fields travel with the observation that produced each action.
Collectors preserve declared feature axes after combining configured observation
groups. Scalar leaves contribute one feature per environment, including within
nested groups. Logical actor/critic parameter
groups retain overlap so APG can reject shared trunks; PPO deduplicates shared
parameters at gradient clipping.
PPO's optional auxiliary decoder loss recomputes the latent in each minibatch
so encoder gradients remain connected. Actor export excludes critic and contact
decoder; inference alignment does not qualify task learning or simulator
throughput.

Blind-assembly producers and manager functors live in the official task
extension's `manipulation/assembly/functors.py`. The generic observation package
does not own assembly state or task rules. All three families use current-first
encoder/FK features; history storage remains a reusable policy component.
[Assembly ownership](../assembly-assets/assembly-assets.md) identifies shared
geometry, gravity, resource snapshots and declarative task defaults. Examples
under `examples/learning/blind_assembly/` own actor export and native preview.

## Episode evaluation and saved resources

Auto-reset preserves completed-row observations and IDs for timeout bootstrap;
only true timeouts request terminal value inference. Complete pre-reset batches
preserve batch-dependent critics; inputs and values use their rollout storage
dtypes, and module training modes are restored afterward. GRPO does not request
those values. True termination
suppresses bootstrap. Legacy environments retain their fallback.
Evaluation defaults to first completion order; `balanced` allocates per-arena
quotas before stepping. `on_episode` retains owned environment terminal reports;
`on_scored_episode` emits one scalar record per scored completion after quota
filtering. The native headless CLI retains both quota selection and terminal
reports. Evaluation uses an independent environment and restores policy mode.

Training snapshots freeze physical components relative to the declaring
config before moving them into a run. `EmbodiedEnvCfg.resource_export` packages
materialized task resources from the unwrapped environment and an owned frozen
mapping. Explicit local physical-resource paths resolve from the saved config.
Task Program snapshots retain embodiment skill metadata and bind physical and
semantic resource references before relocation. A program component selector
keeps its overrides and uses an absolute path to the original program file.
Policy Task Programs also run their configured resource exporters. Checkpoints
bind the original declaration to the exact exported snapshot checksum,
including manager term order. Saved
Gym configs can resume without relaxing checks on changed parameters.
Resource-packaging failures are
synchronized across ranks before resume or training starts.

Reward-composed simulator environments validate the shaping discount against the
resolved algorithm gamma before World construction. Saved Gym configurations pin
template revisions and resolved goal thresholds; reload rejects an incompatible
installed profile. `compute.rewards.aggregate_reward_sequence` aggregates only an
executed episode prefix, preserving time-limit bootstrap. Observation/action
codecs and VA/VLA token losses remain model/collector-owned. The
[manager contract](../manager-functor/manager-functor.md#composed-skill-rewards)
owns measurement and potential lifecycle.

## Invariants and validation

Rollout kind, collector, payload and trainer must agree. APG requires graph-
preserving actions/rewards and row-local adjoint handling. GRPO env counts must
satisfy grouping. Evaluation counts completed asynchronous episodes in an
independent env. Distributed simulator training assigns one device per rank;
only rank zero owns external logging/checkpoints.

Use `tests/learning/` for routing, algorithms, buffers, gradients and checkpoint
contracts; run native/distributed suites only for those resource boundaries.
Missing names point to registries/discovery, disappearing gradients to early
detachment, and reset/terminal issues to the selected environment protocol.

## Rough terrain and dexterous manipulation tasks

`locomotion/velocity/g1_rough.py` registers the 37-action G1 task (`UnitreeG1RoughRL-v1`).
Its terrain curriculum comes from `G1RoughTerrains` and its robot comes from
`UnitreeG1Rough`, independently of the 29-joint G1 flat archive. Its catalog
exposes a single `default` deployment (`env.yaml` + `agents/ppo.yaml`) running
`physics: newton` with `solver_type: dexuni` and Newton heightfield contacts.

`manipulation/dexterous/` registers five USD-native `EmbodiedEnv` tasks
(`ShadowPenFixedRL-v1`, `ShadowPenContinuousRL-v1`, `LeapCubeFaceTurnRL-v1`,
`LeapCubeReorientRL-v1`, `LeapCubeRotateZAxisRL-v1`) backed by
`DexterousManipulationEnv`. Runtime scene loading uses `SimulationManager.add_usd()`
and public `Robot`/`Articulation`/`RigidObject` facades with zero MJCF dependency;
each task catalog exposes a single `default` deployment (`env.yaml` +
`agents/ppo.yaml`) running `physics: newton` with `solver_type: dexuni` (GPU
MJWarp CUDA).
