# Environment execution and demonstration lifecycle

Read this when the request needs these details. [Topic overview](env-framework.md).

### BaseEnv (`base_env.py`)

- Owns: `SimulationManager`, `Robot`, sensors dict, action/observation spaces.
- Implements the full `step()` / `reset()` loop (see Lifecycle below).
- Defines hook points subclasses override:
  - `_setup_robot()` — load robot, set `single_action_space`. **Must** return `Robot`.
  - `_prepare_scene()` — add scene assets.
  - `_setup_sensors()` → `Dict[str, BaseSensor]`.
  - `_init_sim_state()` — one-time post-scene init.
  - `_initialize_episode(env_ids)` — per-episode reset / randomization.
  - `_update_sim_state()` — called each step after physics.
  - `evaluate()` → `{"success": ..., "fail": ...}`.
  - `get_reward(obs, action, info)` → `torch.Tensor`.
  - `_preprocess_action(action)` / `_postprocess_action(action)`.
  - `_hook_after_sim_step(obs, action, rewards, dones, info)`.

### EmbodiedEnv (`embodied_env.py`)

- Adds declarative config fields: `robot`, `sensor`, `light`, `background`,
  `rigid_object`, `rigid_object_group`, `articulation`, manager configs
  (`events`, `observations`, `rewards`, `actions`, `dataset`), `extensions`.
- Owns `expert_trajectory.joint_command_mode`: position-only by default or
  position-plus-velocity for expert execution and persistence.
- Creates managers in `_init_sim_state()` from config.
- Overrides `_extend_obs()` to run `ObservationManager.compute()`.
- `EnvCfg.record_episode_outcomes` defaults to full structured reports. A tensor-only
  rollout can set it to `False` to skip sealing reports while keeping terminal
  observations, masks and row IDs. Dataset, trajectory, camera and Task Program
  recorders and explicitly bound shared rollout buffers (`set_rollout_buffer()`)
  require full reports. Standard RL collectors own their training storage and
  lend action history via `_action_history_scope()`, so they support
  `record_episode_outcomes=False`.
- Overrides `_extend_reward()` to run `RewardManager.compute()` and add to
  base reward.
- Uses `_before_episode_reset()` to save/discard old records before physical reset,
  `_initialize_episode()` for reset events and managers, and `_after_episode_reset()`
  to seed the authoritative first recording frame.
- Overrides `_update_sim_state()` to run event-manager `interval` mode.
- Writes expert or explicitly bound legacy RL buffers via `_hook_after_sim_step()`.
  Standard RL collection owns its training storage and only lends action history;
  see [RL storage boundaries](../rl-learning/training.md#execution-and-storage-boundaries).
- Owns per-row demonstration metadata and dense segment acceptance, attempt,
  and causal-continuity annotations.
- `extensions` dict entries are set as attributes on both cfg and env instance.

### Task language (`demo.py`, `embodied_env.py`)

`EmbodiedEnvCfg.task_instruction` owns handwritten and direct-control goals;
Task Programs own the root `instruction` in their program. The common executor
resolves explicit episode language first, then the selected program, task
configuration, and legacy recorder configuration. Resolution reads legacy config
without constructing DatasetManager, so online generation retains compatibility.
Conflicting legacy recorders need an authoritative task-level description.

The executor freezes `DemoEpisodeResult.instruction` and its source before
planning and restores outer snapshot state even on hook/planning exceptions.
Recorded metadata preserves an unknown dynamic-program snapshot rather than
borrowing the static program's goal. Segment fallback labels use the resolved
episode goal and record their fallback source; they are not fine-grained labels.
The [data pipeline](../data-pipeline/data-pipeline.md) owns disk mappings and
stable online language IDs. Language intent does not establish physical success.

### Action boundary (`types.py`, `embodied_env.py`)

- Raw policy actions are flat floating tensors. `ActionManager.process_action()`
  validates and slices them in configuration order; `_step_action()` then calls
  `ActionManager.apply_action()` once before physics.
- `ControllerAction` wraps a controller-ready qpos/qvel/qf command.
  `EmbodiedEnv` keeps the envelope through preprocessing so `_step_action()` can
  bypass `ActionManager` and apply it through the direct controller boundary.
- `_prepare_controller_action()` validates controller batch, keys, active/full
  joint width, floating dtype, and device. Policy tensors use the manager's
  flat shape/device validation instead.
- Task Program runtime commands, waits, and abort-safe holds use
  `ControllerAction`; they retain the ordinary Gym lifecycle without becoming
  policy actions.
- Descriptor-driven policy recording and policy-width trajectory recording do
  not accept `ControllerAction`; mixing those fixed layouts fails before action
  processing. Expert recording continues to use `ExpertActionSpec`. The position-only
  `expert_trajectory.use_action_manager` opt-in converts joint targets through the
  policy terms while retaining exact FK targets. With
  `rollout_action_semantics="policy_request"`, it instead records the converted
  ActionManager request and trace independently of expert joint width; unmanaged
  direct controller commands remain rejected by this recording contract.
- For raw-policy vector demos with staggered completion, ActionManager masks
  inactive rows after processing: selected qpos resources hold measured values,
  while qvel/qf resources receive zero commands.
- A structured controller `TensorDict` may carry auxiliary fields such as
  `ik_success`, but it must contain at least one supported control key.
- Explicit controller actions and position-velocity expert actions are encoded
  only after validation and demo row masking, so recorded targets match the
  commands actually sent to the controller. A missing qvel in position-velocity
  mode is an error before physics advances.

### Task Program completion (`embodied_env.py`, `task_program/bridge.py`)

- `EmbodiedEnvCfg.task_program` remains opt-in. A registered task may attach
  an `TaskProgramAdapterFactory` to its `EnvSpec`; `EmbodiedEnv` binds the
  exact adapter after `BaseEnv` has initialized the live scene and robot.
- A standard simulation adapter factory exposes its immutable registration, so
  `EnvSpec` derives the catalog used by `config_to_cfg()` preflight from the
  same declaration that later creates the live adapter.
- `create_demo_segments(task_program=...)` accepts a config or trusted
  `CompiledTaskProgram` for one episode, allowing an MLLM frontend to use the same
  bridge without mutating the environment's static config.
- `create_demo_segments()` retains the active `TaskProgramDemoBridge` while its lazy
  segments execute.
- For an enabled program, `is_task_success()` returns all false until the bridge
  iterator completes normally. The bridge's row-local acceptance mask combines
  runtime, post-policy, and validator results. When the deployment selects
  `evaluation.final_acceptance`, each query also checks the selected predicates
  against fresh physical observations.
- Demo completion seals each row's execution, measured outcome, acceptance and
  termination under `episode_outcome`. Segment entries include cached runtime,
  post-policy and validator decisions when available. The same report is
  sealed from RL's cached state at the done transition and is exposed through
  step info's `terminal_outcomes`. Reset consumes selected reports before
  clearing rows and returns them with receipts in `reset_episode_outcomes`.
  A manually driven completed bridge is sealed before saving. An aborted
  deployment-gated attempt cannot seal success from a Gym flag. Reset a
  sealed gated row before retrying it. A preplanned segment iterable can use
  a fresh bound bridge for its attempt.
- An explicitly configured RL `evaluation_condition` uses the shared
  `RuleSession` for temporal roots. Only transition computation consumes a
  slot. Pending windows remain nonterminal, and row resets restart their
  windows without clearing peer evidence.
- `DemoSegmentResult.successes` is the persisted segment acceptance authority.
  `DemoExecutionCfg` keeps continuous episodes as the default and can instead
  make each eligible natural segment an independent dataset fragment. This
  mode does not restore state or resume after failure.
- `execute_demo_episode(on_segment_completed=...)` observes each finalized result
  after segment recording and before the next lazy segment, including ordinary
  failure and cancellation boundaries. The optional callback must not step or
  reset the environment; its exceptions propagate without changing acceptance.
- Environments without a Task Program keep the ordinary `BaseEnv.is_task_success()`
  behavior and task-specific overrides.

### Configured manipulation RL outcomes

`EmbodiedEnvCfg.rl_task` optionally enables RL outcomes on `EmbodiedEnv`.
Its RL-only loop calls `TerminationManager.compute()` once after physics and
interval events, supplying this transition's time-limit mask before observations
and rewards. Explicit Task Program policy mode first acquires the canonical
observation, then `_after_observation` advances shared progress and computes
termination before info/rewards read the caches. Reset captures never advance
progress; the [policy stage contract](../task-programs/execution.md#policy-stage-progress)
owns declaration and evidence restrictions. `BaseEnv._get_termination_flags()` lets the configured host return
those cached Gym flags; recording does not finalize or recompute acceptance.
Queries return owned tensors and never sample stateful conditions. No declared
success terms means no default success; invalid evidence fails only its own rows.
Failure or truncation excludes accepted success while retaining raw physical
truth. `ignore_terminations` suppresses Gym termination flags without changing
measured acceptance or disabling time limits. Legacy environments and expert Task
Program execution keep their existing info-based termination and success rules.

Reset consumes old buffers first, then clears selected condition rows and
captures virtual targets after reset events and trusted preparation. Explicit
mid-episode exports derive labels from the configured outcome rather than the
previous reset-time success cache. Trajectories retain initial virtual
targets in episode metadata; single-row dynamic replay restores them after
physical state and before observations/recording initialization. Missing context
is an error. Replay exhaustion is a playback boundary, not new measured evidence.

### Segment terminal progress (`demo.py`, `run_task.py`)

Every demo path reaches the same terminal `tqdm` wrapper through
`execute_demo_episode()`. A `DemoSegment` can declare an exact
`progress_total_steps` without materializing its lazy action iterable; the
executor exposes that total through `__len__` only to the progress wrapper.
Task Program bridges and handwritten trajectory tasks must set it only when
the emitted action count is fixed. Dynamic recovery, feedback settling, or
data-dependent waits retain an unknown total rather than reporting a false
percentage. Segment metadata `segment_count` selects the `segment N/M` label
for both execution styles; legacy action-list tasks receive
`segment_count=1` automatically.

---

## EmbodiedEnv Lifecycle

### Construction (`__init__`)

```
EmbodiedEnv.__init__(cfg)
  ├── bind extensions → cfg + self
  ├── init manager slots to None
  ├── super().__init__(cfg)  →  BaseEnv.__init__
  │     ├── set seed, compute frequencies
  │     ├── EmbodiedEnv._setup_scene()
  │     │     ├── filter functors and resolve ground visibility
  │     │     └── BaseEnv._setup_scene()
  │     │           ├── resolve render demand → create SimulationManager
  │     │           ├── _setup_robot() → Robot + single_action_space
  │     │           ├── _prepare_scene() → lights, background, objects
  │     │           └── _setup_sensors() → sensors dict
  │     ├── SimulationManager.prepare() (backend-neutral readiness boundary)
  │     ├── open window (if not headless)
  │     └── _init_sim_state()
  │           ├── create EventManager   (if cfg.events)
  │           │     └── apply "startup" mode
  │           ├── create ObservationManager (if cfg.observations)
  │           ├── create RewardManager      (if cfg.rewards)
  │           └── create ActionManager      (if cfg.actions)
  │                 └── override single_action_space
  ├── create DatasetManager (if cfg.dataset and not filter_dataset_saving)
  └── init rollout buffer (if cfg.init_rollout_buffer)
```

### `reset(seed, options)`

```
reset(options)
  ├── validate selections and episode_prepare callback
  ├── _task_success_before_reset() → capture old task outcome
  ├── _before_episode_reset() → existing save policy × EpisodeContext eligibility
  ├── begin selected context episodes only after old buffers are consumed
  ├── sim.reset_objects_state(env_ids, excluded_uids)
  ├── _initialize_episode() → event/manager reset
  ├── episode_prepare() → optional trusted host preparation
  ├── physical objective reset → final observation → _after_episode_reset()
  └── complete initialization → return observations and context info

```

### `step(action)`

```
step(action)
  ├── _preprocess_action(action)
  │     ├── flat policy action → ActionManager.process_action()
  │     └── ControllerAction → validate and preserve envelope
  ├── _step_action(action)
  │     ├── policy → ActionManager.apply_action()
  │     └── ControllerAction → direct qpos/qvel/qf application
  ├── sim.update(dt, sim_steps_per_control)
  ├── _update_sim_state()            # event_manager "interval" mode
  ├── _update_physical_objective()   # optional, once per control step
  ├── get_obs()
  │     ├── robot.get_proprioception()[:, active_joint_ids]
  │     ├── _get_sensor_obs()
  │     └── _extend_obs()            # ObservationManager.compute()
  ├── _after_observation()            # policy Task Program progress + termination
  ├── get_info() → evaluate()
  ├── get_reward() + _extend_reward()  # RewardManager.compute()
  ├── _postprocess_action(action)     # BaseEnv no-op; no action post mode
  ├── elapsed_steps += 1
  ├── compute terminateds (success | fail), truncateds (time limit)
  ├── _hook_after_sim_step()         # expert / explicitly bound legacy writes
  └── auto-reset done envs → reset(reset_ids)
```

Before auto-reset, `BaseEnv.step()` preserves reward and termination tensors
even when task implementations return reset-owned views. Terminal observations
describe the completed rows, while returned live observations describe reset
states. Collector action-history scopes activate the same lazy episode identity
metadata as explicit buffers; metadata survives the scope for later outcomes.

---

### On-demand policy observations

Install `StepObservationWrapper` outside the Gym wrappers and call
`request_step_observation("proprio")` before a control step to receive just
the batched `robot` subtree. The request expires on step or reset. The last
action in a policy chunk should use the default full observation for the next
query. PushCube declares that its task hooks can advance on robot state.
Recording, active observation/reward terms and unknown consumers still get
full frames. Truncated rows retain full observations for bootstrapping.

## Manager Integration

Managers are **optional** — set the corresponding `EmbodiedEnvCfg` field to
wire one in. Each manager follows the Functor/FunctorCfg pattern (see
`manager-functor` topic).

| Manager | Config field | Created in | Called during |
|---|---|---|---|
| `EventManager` | `cfg.events` | `_init_sim_state()` | startup, reset, interval (each step) |
| `ObservationManager` | `cfg.observations` | `_init_sim_state()` | `_extend_obs()` on every `get_obs()` |
| `RewardManager` | `cfg.rewards` | `_init_sim_state()` | `_extend_reward()` on every step |
| `ActionManager` | `cfg.actions` | `_init_sim_state()` | overrides `single_action_space` |
| `DatasetManager` | `cfg.dataset` | `__init__` (after super) | `_before_episode_reset()`; see the reset lifecycle above |

### Event manager modes

- `startup` — runs once after `_init_sim_state()`.
- `reset` — runs in `_initialize_episode()` for the reset env_ids.
- `interval` — runs every step in `_update_sim_state()`.

### Functor filter

`cfg.filter_visual_rand = True` strips all visual randomization functors
from the event config before the event manager is created.

---

## Wrappers

| Wrapper | Location | Purpose |
|---|---|---|
| `NoFailWrapper` | `envs/wrapper/no_fail.py` | Forces `is_task_success() → True` |
| `TimeLimitWrapper` | `utils/registration.py` | Batched truncation via `elapsed_steps >= max_episode_steps` |
| `ReplayWrapper` | `envs/wrapper/replay.py` | Replays a recorded trajectory: `kinematic` (physics off, set states), `dynamic` (feed recorded actions, physics on), `control` (interactive scrubber via `go_to_step`) |

---

## Recording & Replay

### Independent measured objectives

`EmbodiedEnv.physical_objective` is optional. Its per-row ordered milestone
history advances once after interval events, while final-region truth can become
false again. `get_info()["physical_objective"]` clones tensor snapshots;
`get_demo_episode_metadata()` includes a JSON-compatible row snapshot. Querying
either does not advance progress. Reset clears only selected rows after existing
recording consumption and episode reset logic. These results never overwrite
`compute_task_state()`, `is_task_success()`, segment validation or dataset decisions.
Stable pose/velocity does not prove gripper detachment.

`embodichain.lab.scripts.evaluate_task_objective` runs one explicit deployment
through the expert bridge and dynamic replay, recording independent outcomes,
resolved config/component snapshots and actual initial pose variation. It does
not orchestrate multiple experiments or qualify kinematic playback.

`EmbodiedEnv` can record per-object kinematic trajectories and replay them later.

- **Recording**: set `cfg.record_trajectory = True`. the existing host rollout writer
  fills the shared store's raw observation group and metadata. Policy and raw
  cursors keep their accepted-versus-diagnostic semantics; there is no independent
  history instance or write lifecycle. Standard state fields use observation functors; the host
  does not perform a separate physics read in its write hook. Full robot state,
  articulations, selected rigid objects and cable segments share that acquisition
  and retain their existing action schema.
  `cfg.trajectory_uids` restricts non-robot replay fields. Raw channels, T+1
  timing and lifetime queries are owned by the
  [recording contract](env-framework.md#expert-trajectory-contract).
- **Persistence**: `env.save_trajectory(path, env_ids=None)` retains legacy
  `states`, `actions` and `meta` (`lengths`), adding `terminal_states` and versioned
  `raw_observations`. A measured deployment final acceptance includes a separate
  `final_acceptance_observations` capture tied to the episode row and seal revision.
  The capture may occur after the last recorded control step. Auto-save
  participates in an explicitly committed reset. `close()` discards uncommitted
  data and finalizes writes. Persistence failures propagate through the durability
  barrier. Defaults and paths live in `EmbodiedEnvCfg`/`save_trajectory`.
- **Replay**: `ReplayWrapper(env, trajectory, mode)` wraps any `EmbodiedEnv`.
  The private `gym/utils/_replay.py` owner supplies command sampling and row-local
  cursors to both recorded replay and authored native-position replay. Authored
  NPZ inputs contain commands, not fabricated recorded cloth states. Their
  physical declaration is loaded once before scene preparation; native controls
  register before `SimulationManager.prepare()`, then joint columns bind once
  after native metadata is ready. The Task Program reads this bound snapshot.
  Native replay requires resolved cadence compatibility and position-only targets;
  extra velocity/effort commands fail before consumption. Holds freeze native time.
  Episode metadata retains the source digest, joint orders and cadence.
  `kinematic` disables physics and writes recorded states (obs only, exact
  reproduction); `dynamic` feeds raw-policy actions through `env.step` so the
  `ActionManager` re-applies the transform. An expert trajectory with
  `action_kind: expert` validates its schema, joint layout and cadence and
  decodes `ControllerAction`; the legacy `expert_controller` marker remains
  accepted. Objective-enabled dynamic replay requires one row and a full reset.
  `control` exposes `go_to_step(step)` for O(1) scrubbing. The replay env must
  use the same robot/objects/`actions` config as the recording env. For a deployment
  with `evaluation.final_acceptance`, `ReplayWrapper.final_acceptance` recomputes
  each row's physical predicates from its sealed capture before stepping. It
  combines them with the recorded execution eligibility and program completion.
  Live final queries, sealing and replay use the same CPU evaluation backend
  for threshold parity. Process constraints stay on the control device.
  A mismatch in rules, evidence identity or physical descriptors yields
  `unavailable` for the affected report. Legacy trajectories without the
  capture report `not_recorded`. A seal created before physical evaluation
  reports `not_run`.
  Use `evaluate_recorded_rules` to evaluate a compiled graph directly from a
  trusted trajectory in bounded chunks. It can use a recorded segment
  occurrence to select the matching control slots and acquisition revisions.
  Qualified fluid recordings carry bounded particle-state sidecars. Kinematic
  and control replay restore complete particle states at each recorded boundary;
  dynamic replay restores only the initial particle state and recomputes later
  fluid motion from recorded actions.
  External expert recordings may declare `meta.state_joint_names` for the full
  state columns. Replay verifies the exact robot and active joint sets, then
  maps state qpos/qvel and explicit expert commands into native order. Missing,
  duplicate or mismatched joints reject before stepping. Legacy files without
  this field retain numeric-layout checks; raw policy actions cannot be remapped
  as joint commands. Legacy fitted replay packages remain readable through this path.
- **Native fitted sequences**: `run-task --skill-sequence skills.yaml` is a separate
  direct AtomicSkillEngine host in `toolkits/skill_fitting/_execution.py`. It uses
  the plain physical Gym deployment, replans native goals from live state and
  submits ControllerAction through `env.step`; only source DemoSkill gaps use PT.
  It cannot combine with replay or Task Program ownership. A matching
  `--expansion-profile` delegates fixed-scene B=1 spatial variants to
  `toolkits/skill_fitting/_sequence_expansion.py`; DemoSkill paths stay unchanged.
  Execution
  completion/observed heights are recorded separately from physical success.
  The portable input/output contract is owned by
  [Atomic Skills](../atomic-actions/atomic-actions.md).
- **Policy projection**: explicit `rollout_buffer` bindings retain policy observations,
  including sampled noise, and its existing obs/action/reward alignment for
  LeRobot/RL. It shares the acquisition boundary with raw history, rather than
  being used as a substitute for physical state. Learner-owned rollout storage
  keeps its own cursor and layout. Internally allocated expert policy observations
  include the terminal T+1 slot in the backing store; the public T-transition
  view and existing dataset action/annotation alignment stay compatible.
- **Cable observations**: `states.cables[uid].segment_state_w` and the matching
  raw observation field share the T+1 rollout storage. `get_entity_state` describes
  world segment position, XYZW orientation, COM linear velocity and angular
  velocity, preserving each cable's segment topology and row validity. The field
  records observations, not solver history. `ReplayWrapper` accepts dynamic
  replay only when every recorded initial state matches the full reset; it
  rejects scrubbing, partial reset and broadcasting world-space cable states.
  Cable artifacts store `meta.arena_origins_w` in exported row order. Replay
  translates captured reset positions into the source world frame for comparison,
  allowing a per-environment export to replay at a different arena origin.
  Raw observations, orientations and velocities retain their original meaning.
  Older files without origin metadata require matching world placement.
  `trajectory_state.restore_trajectory_state()` rejects cable entries before
  any write. Use action replay to validate a new episode, not a visible-state
  restore as a history-preserving checkpoint.
- **Fixed action layout**: an ActionManager-backed trajectory uses the batched
  policy action space; a controller/expert trajectory uses the private
  `ExpertActionSpec` layout. One trajectory cannot mix these schemas.
- **CLI**: `run-task --replay --replay_trajectory <path> --replay_mode {kinematic,dynamic,control}`.
  Automatic `kinematic` / `dynamic` replay runs without wall-clock pacing and
  closes the viewer on completion. For persistent inspection use `control`:
  `--headless --viser` exposes a frame slider, and `--no-headless` without
  `--viser` opens the native window even when the file sets `headless: true`.
  Control replay starts paused; terminal `a` plays at the control interval,
  `n` / `p` step, a number plus Enter seeks, `r` resets, and `q` exits.

---

### Generic recording eligibility

`EpisodeContext` has three component interfaces: `check`, `filter_recordable`
and `snapshot`. Construction is uninitialized. Checks are synchronous owner-thread
scopes; pending checks survive internal resets and exceptions latch rejection in
current buffers. Only the host's successful buffer-consumption boundary opens a
new episode; demo annotation replacement and reseeding do not. Context snapshots
are strict JSON copies for async writers. Neither eligibility nor geometry evidence
changes task success. Save/discard failure leaves the old episode and scene intact;
initialization/first-frame failure blocks the selected new rows.

Row selections are owned snapshots. Operations that need Python row bookkeeping
reuse that host selection for validation instead of uploading and reading it back
again. Context snapshots transfer selected eligibility/initialization states
together; custom `filter_recordable` overrides retain their eligibility rule.

`commit_env_ids` retains dataset-only selection, including with `save_data=False`.
All normal output selections also intersect context eligibility. Explicit
`purpose="diagnostic"` trajectory/camera exports retain failure evidence separately
and are never dataset commits. Closing only drains committed writes and discards
live buffers. Camera recordings use independent row buffers and files, with owned
context sidecars; asynchronous jobs do not wait for another row or a mosaic.

## Recording cost during RL rollouts

`EmbodiedEnv` allocates raw/controller action histories on the first recording
sample. Demo provenance is created when recording metadata is requested;
episode initialization refreshes it once it has been used. Ordinary RL resets
do not enumerate empty recording histories on the host. Metadata snapshots
retain deep-copy and episode-context ownership.
Recording eligibility is captured before save callbacks run; camera
functors are still resolved after those callbacks. Dataset commits filter their
own row subset, including explicit commits with `save_data=False`.
