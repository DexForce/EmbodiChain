# CLI Reference

EmbodiChain provides a unified CLI through the ``embodichain`` console
command. ``python -m embodichain <command>`` is an equivalent fallback.
Run ``embodichain --help`` to list commands or
``embodichain <command> --help`` for complete command arguments.

---

## Run an example

Browse the [examples index](https://github.com/DexForce/EmbodiChain/blob/main/examples/README.md) for setup notes and runnable scripts.

```bash
embodichain run-example --list --featured
embodichain run-example --list
embodichain run-example sim/task_program/recovery push --help
```

`--featured` requires `--list` and prints the curated paths in `examples/featured.yaml` order,
starting with the four core workflows including `learning/dagger/streaming`
({doc}`/tutorial/advanced/streaming`). To compare locally,
run `embodichain run-example learning/dagger/streaming --output panda-run --open`.
The dashboard remains readable after the processes exit.

Plain `--list` scans all public script paths, including supporting modules.
Neither option imports example code. Select a path with or without `.py`, or a
directory containing `__main__.py`. Options after the path belong to that example.
Relative inputs and outputs use your current directory. Some examples require
the official extensions, additional assets or a rendering GPU.

## Installation diagnostics

Run `embodichain doctor` to see the active SDK and extension paths and versions.
See the {ref}`installation guide <official-task-environments>` for paired
installations and upgrades.

---

## MCP

Use `embodichain mcp --session ID` to read configured robot joints from an existing DexSim World. See the [stdio connection guide](mcp.rst).

## Task Program CLI

`embodichain task-program` provides offline tools for inspecting, visualizing,
scaffolding, splitting, migrating, discovering components, and exporting JSON
Schemas without starting a simulator:

| Subcommand | Purpose |
|---|---|
| `inspect <deployment...>` | Validate one or more runnable deployments offline, trace owners (`--explain`), check readiness (`--check-readiness`), or render a flow graph (`--graph ascii\|mermaid`, `--strict-contracts`, `--json`) |
| `init <output_dir>` | Scaffold a minimal, preflight-verified Task Program bundle (`--name`, `--env`, `--embodiment`, `--policy`, `--physics`, `--single-file`, `--with-schema`, `--force`) |
| `split <deployment>` | Split a single-file inline prototype into standard `task_program/{program,integration}.yaml` component files with exact fingerprint parity (`--output-dir`, `--force`) |
| `migrate <paths...>` | Losslessly migrate legacy Task Program YAMLs to concise P0/P1/P2 syntax with automatic fingerprint parity verification and rollback (`--write`, `--check`, `--json`) |
| `list-components` | List official named embodiments, execution policies, expansion policies, and call shorthands (`--kind all\|embodiments\|execution_policies\|expansion_policies\|calls`, `--json`) |
| `schema` | Export Draft 2020-12 JSON Schema(s) (`--kind program\|integration\|execution_policy\|deployment\|all`, `--output PATH`) for IDE autocompletion and offline validation |

```bash
# Inspect an official deployment, render its flow graph, and check grasp-cache readiness
embodichain task-program inspect \
  embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml \
  --explain --graph ascii --check-readiness

# List official named embodiments, execution policies, and call shorthands
embodichain task-program list-components

# Scaffold a single-file prototype, then split it for multi-robot reuse
embodichain task-program init ./my_pick_place \
  --embodiment franka_panda --policy open_loop --single-file
embodichain task-program split ./my_pick_place/task.franka_panda.yaml

# Preview or apply lossless migration to concise syntax
embodichain task-program migrate ./my_pick_place --write

# Export all Draft 2020-12 JSON Schemas for editor autocompletion
embodichain task-program schema --kind all --output schemas/task_program
```

`inspect --explain` adds compiled calls, scene bindings, effective parameter
values, and their sources (distinguishing authored values, smart defaults, and
deployment overrides). `--graph ascii|mermaid` prints the compiled segment and
call topology. `--check-readiness` reports whether sampled grasp caches are
required and prints the exact `precompute-grasp-cache` command.
`--strict-contracts` requires complete segment contracts. `--json` returns one
report containing `deployments` and `errors`. The command processes every input
and exits with status 1 if any deployment fails. Static checks do not measure
physical success.

---

## Asset Download

List and download simulation assets (robots, objects, scenes, etc.).

```bash
# List all available assets
embodichain data list

# List assets in a category
embodichain data list --category robot

# Download a specific asset
embodichain data download --name CobotMagicArm

# Download all assets in a category
embodichain data download --category robot

# Download everything
embodichain data download --all
```

---

## Asset Engine

For a Blender project or self-contained GLB, use
[`embodichain gensim asset from-blender`](../overview/generative_sim/asset_engine.md#blender-to-simready-usd)
to group named parts and publish one audited physical USD asset.

Prepare one existing mesh directory with the
[Asset Engine](../overview/generative_sim/asset_engine.md).

```bash
# Run the full SimReady pipeline on a single asset directory
embodichain asset-engine \
    --input_dir /path/to/raw_mesh_folder \
    --output_root /path/to/output_folder \
    --category YourCategory
```

Select the source preparation strategy in
``embodichain/gen_sim/asset_engine/configs/gen_config.json`` via
``ingest.source_preparation.mode``. Supported modes are ``blender`` and
``trimesh``; the shipped configuration selects ``trimesh``. Blender cleanup in
the later geometry stage is enabled separately by default, so this mode does
not make the full workflow independent of Blender.

### Arguments

| Argument | Default | Description |
|---|---|---|
| ``--input_dir`` | *(required)* | Directory containing the raw asset files |
| ``--output_root`` | *(required)* | Directory where processed assets are written |
| ``--category`` | *(required)* | Category hint passed into the pipeline |

Each run creates a UUID directory under ``--output_root`` and an entry in
``registry.json``. Mesh processing writes canonical source files under
``asset_source/``, final GLB/OBJ files under ``asset_simready/``, and a USD package
under ``asset_usd/``. With the default format configuration, a top-level ``.urdf``
or ``.usd`` selects direct-copy mode and returns before these processing stages.
See the [pipeline guide](../overview/generative_sim/asset_engine.md) for model
settings, format selection, metadata, and preview commands.

---

(cli-task-engine)=
## Task Engine

Plan a canonical Semantic Call graph from a scene photograph and a complete
instruction, then inspect it in an offline HTML viewer:

```bash
embodichain task-engine \
    --image /path/to/tabletop.jpg \
    --instruction "Pick up the red cup and place it on the tray." \
    --task-id cup_on_tray \
    --output outputs/task_engine/cup_on_tray
```

| Argument | Default | Description |
|---|---|---|
| `--image` | *(required)* | Existing PNG/JPEG photograph |
| `--instruction` | *(required)* | Complete task instruction |
| `--output` | *(required)* | Fresh output directory; existing directories are rejected |
| `--task-id` | `image_task` | Shared task identity |

Configure the shared GenSim model settings before running. The result includes
candidates, TaskSpec, image evidence, a call-catalog snapshot, the semantic graph,
validation and pending bindings, a run manifest, and `semantic_task_graph.html`.
Its execution status is `not_run`; scene/robot binding and physical acceptance
belong to a later integration. See [Task Engine](../overview/generative_sim/task_engine.md)
for configuration, artifact meanings, Python use, and the execution handoff.

---

(cli-expansion)=
## Expansion Engine

Use `embodichain expansion` to [collect and verify offline demonstrations](../overview/generative_sim/expansion_engine.rst).
The job specifies a deployment, a sampling strategy and a collection budget.
Run these commands from a checkout. Use an unused output directory for a new run.

```bash
JOB=examples/expansion/engine/job.default.yaml
embodichain expansion preflight --job "$JOB"
embodichain expansion run --job "$JOB"
embodichain expansion inspect --output /tmp/embodichain-expansion/default
```

| Command | Purpose |
| --- | --- |
| `preflight --job FILE` | Resolve capacity, backend, quota and resume support before opening a World. |
| `run --job FILE` | Start a new cohort or rolling collection. |
| `inspect --output DIR` | Verify a cohort output directory or a rolling operator's `dataset/<operator>` directory. |
| `preview --input DIR --open` | Replay existing results. Use `--job FILE --plan-only` to prepare a preview plan instead. |
| `resume --job FILE` | Reconcile a cohort job and continue collection. |
| `resume --output DIR --stage export` | Retry export from confirmed cohort artifacts without running physics again. |

A bounded collection that misses its target exits with status 2. Check
[execution and validation](../overview/generative_sim/expansion/execution.md)
for the difference between collection and export status. For a deployment
with its own `expansion` block, use `embodichain run-task --gym-config TASK`.

---

(cli-preview-asset)=
## Preview Asset

Load one or more USD, mesh, or URDF assets without writing a simulation script:

```bash
embodichain preview-asset --asset_path /path/to/robot.urdf --viser
```

Run `embodichain preview-asset --help` for the authoritative option list. See
{doc}`preview_asset` for visualization modes, multi-asset placement, Viser
joint controls, the interactive terminal, and worked examples.

---

(cli-preview-robot)=
## Preview Robot

List exact robot and variant IDs, then preview the selected configuration:

```bash
embodichain list-robot
embodichain preview-robot --robot FrankaPanda
embodichain preview-robot --robot DexforceW1 --variant v025/DH_PGC --viser
```

The native window uses I to activate or toggle configured control-part IK
Gizmos. Viser supports Gizmo dragging, joint controls, and pose reset.
See {doc}`preview_robot` for robot files, overrides, and bounded headless runs.

---

(cli-preview-material)=
## Preview Material

Query default presets, open a native material preview or export rendered images:

```bash
embodichain preview-material --list
embodichain preview-material --material GlassClear
embodichain preview-material --all --headless --gallery --output outputs/materials
```

OfflineRT (`--renderer rt`) is the default. Other renderers reject incompatible
requests; `--all --compatible-only` explicitly selects and reports supported
presets. See {doc}`preview_material` for JSON overrides, output metadata,
direct-native comparisons and renderer requirements.

---

(cli-list-tasks)=
## List Tasks

Discover installed tasks and show their environment IDs and supported expert
demo or RL capabilities:

```bash
embodichain list-task
embodichain list-task --category manipulation
embodichain show-task embodichain.extensions.tasks:repeated_pick_place
```

`show-task` displays a logical task's named deployments, launch commands and
available validation records. `list-task --export-html task-gallery.html`
exports the same catalog as a static gallery. For simulator-free discovery,
pass `--config-root PACKAGE=PATH` with a `configs/tasks` directory.
See {doc}`task_catalog` for catalog authoring and gallery export.

---

(cli-list-robots)=
## List Robots

Discover installed robot families and their supported configurations:

```bash
embodichain list-robot
embodichain list-robot --with-policies
python -m embodichain list-robot
embodichain list-robot --help
```

The command reads lightweight catalog metadata without constructing robot
configurations, initializing simulation, or downloading assets.

| Column | Meaning |
|---|---|
| `Robot ID` | Registered family ID, such as `FrankaPanda`, `URRobot`, or `DexforceW1` |
| `Variants` | Supported models or configuration profiles; `*` marks the default |
| `Control DOF` | Unique independent joints in the default control parts; mimic followers are excluded and overlapping groups count once |
| `Control Parts` | Default group names and joint counts; `eef (1+1m)` means one independent joint and one mimic follower |
| `Mimic Joints` | Follower joint names from the default URDF, including passive followers outside the control parts |
| `Class` | Explicit vendor, morphology, and arm count metadata |
| `Policies` | Count of registered runnable policies for this robot (`*` marks that a default policy exists) |

Pass `--with-policies` to filter the table to robots with at least one
registered runnable policy.

`-` means unavailable metadata. `None` in the mimic column means that the
catalog declares no mimic joints. A count marked `total` includes all joints
in that part when mimic membership is unknown.

UR models share one family row. Dual-arm variants show the DOFs of each base
robot, and W1 variants show body releases and hand combinations. Equivalent
profiles are grouped together. Long values wrap to fit the terminal, and
the table width is bounded between 80 and 120 columns.
`NO_COLOR=1 embodichain list-robot` disables terminal colors.

See {doc}`robot_catalog` for variant selection, DOF examples, third-party
catalog registration, and the current import paths, and
{doc}`/features/policy_playground` to inspect or launch policies for a listed
robot.

---

(cli-playground)=
## Playground, Policy, Scene & Demo Catalogs

Discover, inspect, prepare, validate, and run bound robot policies, reusable
SimReady scenes, and saved demo presets through the unified Playground CLI
(`embodichain list-policy` aliases `embodichain playground list`;
`embodichain list-scene` aliases `embodichain playground scene list`):

```bash
# List all registered runnable policies or filter by robot / capability
embodichain playground list
embodichain list-policy --robot UnitreeG1
embodichain playground list --session-ready --json

# Inspect robot binding, timing, DexPilot capability schema, and cache status
embodichain playground info g1-flat-ppo-newton

# Pre-download and verify local weights
embodichain playground prepare g1-flat-ppo-newton
embodichain playground prepare --robot ANYmalC

# Run in interactive viewer (default), WebRTC (--web), or --headless mode
embodichain playground run g1-flat-ppo-newton
embodichain playground run --robot ANYmalC
embodichain playground run anymal-c-newton-velocity --headless --command 0.8 0.0 0.0 --control-steps 200
embodichain playground run --config my_robot_policy.yaml

# Load a specific carrying scene or the scene paired with a MicroDuck actor
embodichain playground run rp1-partymimic-sparse5 --scenario step-up --headless
embodichain playground run --robot MicroDuck --scenario roulade

# List, inspect, prepare, validate, export, and run reusable scenes
embodichain list-scene
embodichain playground scene list --interactive --json
embodichain playground scene info robocasa-kitchen --no-cache-check
embodichain playground scene prepare industrial-assembly-workbench
embodichain playground scene validate industrial-assembly-workbench \
  --runtime --num-envs 4 --check-expansion --check-gym --check-gensim-export --offline
embodichain playground scene export-gensim industrial-assembly-workbench --output ./exports/assembly
embodichain playground run --scene locomotion-terrain-course \
  --scene-params '{"terrain_type":"curriculum_grid"}' --headless --simulate --steps 40 --check-reset
embodichain playground run --gensim ./exports/assembly --headless --simulate --steps 40

# List, inspect, and run saved demo presets
embodichain playground demo list
embodichain playground demo info rp1-carry-step
embodichain playground run --demo industrial-assembly-preview --headless --offline
```

Cold `playground list`, `list-policy`, `list-scene`, `playground scene list`,
`playground demo list`, and `info --no-cache-check` read pure catalog metadata
without importing PyTorch, DexSim, or simulation modules. See
{doc}`/features/policy_playground` for built-in policies, scenes, demos, and
CLI launch options, and {doc}`policy_playground` for Python/YAML composition,
registration, and DexPilot MCP integration.

---

(cli-run-taskironment)=
## Run Task

Launch a Gymnasium environment for data generation, interactive preview, or trajectory replay.
``embodichain run-task`` is the sole task execution command.

For an end-to-end explanation of mode selection, preview, the differences
between dataset/video/trajectory recording, and all three replay modes, see
{doc}`run_task`.

Task environments are **auto-discovered**: any installed package that declares
an ``embodichain.tasks`` entry point is imported at startup, registering its
environments via ``@register_env``. The optional ``embodichain-extensions`` distribution
registers ``embodichain.extensions.tasks``. Install it using the
{ref}`official task instructions <official-task-environments>`. Logical task
config paths resolve from the extension checkout or installed wheel. The task to
launch is selected by the ``"id"`` field of the gym config. Pass a runnable
config (for example ``task.ur5.yaml``), not a pure reusable environment
component that has only ``environment_id``. A componentized task may select one
backend with ``environment.component`` or expose ``environment.default`` and
``environment.newton`` variants in the same deployment.

```bash
# Run an environment with a gym config file
embodichain run-task --gym_config path/to/config.yaml

# Run with multiple environments on GPU
embodichain run-task \
    --gym_config config.yaml \
    --num_envs 4 \
    --device cuda \
    --gpu_id 0

# Preview mode for interactive development
embodichain run-task --gym_config config.yaml --preview

# Headless execution
embodichain run-task --gym_config config.yaml --headless

# Headless browser visualization
embodichain run-task --gym_config config.yaml --viser

# Publish selected environments at controlled rates
embodichain run-task --gym_config config.yaml \
    --viser \
    --viser-env-ids 0 2 \
    --viser-fps 15 \
    --viser-image-fps 2 \
    --viser-soft-body-fps 5

# Generate data AND record trajectories for later replay
embodichain run-task --gym_config config.yaml --record_trajectory
# trajectories auto-save to ~/.cache/embodichain_data/trajectories/<run_id>/

# Replay a recorded trajectory (kinematic - exact reproduction, default)
embodichain run-task --gym_config config.yaml \
    --replay --replay_trajectory path/to/traj.pt

# Replay with physics re-simulation (dynamic)
embodichain run-task --gym_config config.yaml \
    --replay --replay_trajectory path/to/traj.pt --replay_mode dynamic

# Interactive scrubber (kinematic; step forward/back/jump via terminal)
embodichain run-task --gym_config config.yaml \
    --replay --replay_trajectory path/to/traj.pt --replay_mode control
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| ``--gym_config`` | *(required)* | Path to a runnable gym config with ``id`` (``.json``, ``.yaml``, or ``.yml``) |
| ``--action_config`` | ``None`` | Path to action config file (``.json``, ``.yaml``, or ``.yml``) |
| ``--num_envs`` | ``1`` | Number of parallel environments |
| ``--device`` | *(config/backend default)* | Explicit device override (for example ``cpu`` or ``cuda:0``); omission preserves the configured or selected-backend default |
| ``--physics`` | *(from config)* | File-owned physics backend (``default`` or ``newton``); this option may confirm the same value but cannot switch a Gym config to another backend |
| ``--headless`` | ``False`` | Run in headless mode |
| ``--renderer`` | *(config; ``auto`` if absent)* | Renderer backend: ``auto``, ``hybrid``, ``fast-rt`` or ``rt`` |
| ``--arena_space`` | ``5.0`` | Arena space size |
| ``--gpu_id`` | ``0`` | GPU ID to use |
| ``--preview`` | ``False`` | Enter interactive preview mode |
| ``--filter_visual_rand`` | ``False`` | Filter out visual randomization |
| ``--filter_dataset_saving`` | ``False`` | Filter out dataset saving |
| ``--auto-prepare-grasp-cache`` | ``False`` | Automatically prepare missing sampled grasp label caches before running a Task Program deployment |
| ``--max_episodes`` | *(from config)* | Override the exact number of persisted per-environment episodes; vector batches are trimmed to this count |
| ``--record_trajectory`` | ``False`` | Record per-object kinematic trajectories during generation (for replay). Episodes auto-save to ``--trajectory_save_dir`` (or ``~/.cache/embodichain_data/trajectories/<run_id>/``) |
| ``--trajectory_save_dir`` | ``None`` | Directory for auto-saved trajectories (default: ``~/.cache/embodichain_data/trajectories/<run_id>/``) |
| ``--replay`` | ``False`` | Replay a recorded trajectory (``--replay_trajectory`` required; mutually exclusive with ``--preview``) |
| ``--replay_trajectory`` | ``None`` | Path to the ``.pt`` trajectory file to replay |
| ``--replay_mode`` | ``kinematic`` | Replay mode: ``kinematic`` (exact, physics off), ``dynamic`` (feed recorded actions, physics on), ``control`` (interactive scrubber) |
| ``--profile`` | ``False`` | Enable per-section wall-time profiling of reset/step; prints a breakdown report on ``env.close()`` |
| ``--profile_output`` | ``None`` | Dump the profiling report as JSON to this path on ``env.close()`` |
| ``--viser`` | ``False`` | Enable headless Viser and allow trusted clients to drag configured Gizmos |
| ``--viser-host`` | ``127.0.0.1`` | Viser bind interface |
| ``--viser-port`` | ``8080`` | Viser HTTP/WebSocket port |
| ``--viser-fps`` | ``15.0`` | Maximum rigid pose and overlay update rate |
| ``--viser-image-fps`` | every environment step | Maximum camera RGB preview rate when explicitly supplied; otherwise `run-task` captures after every environment step |
| ``--viser-soft-body-fps`` | ``5.0`` | Maximum cloth and soft-body vertex rate |
| ``--viser-env-ids`` | ``0`` | Space-separated environment IDs published to Viser, or ``all`` |

The Viser panel supports environment visibility, camera-frustum selection, RGB
preview, and overlay visibility. For supported object types, programmatic
configuration, remote access, and performance details, see
{doc}`../overview/sim/visualization/viser`.

### Preview Mode

When ``--preview`` is enabled, an interactive REPL is available:

- **``p``** — enter an IPython embed session with ``env`` in scope
- **``q``** — quit

See {doc}`run_task` for examples of inspecting and stepping ``env`` from the
embedded session, and for the distinction between interactive preview and the
Viser browser backend.

### Replay Mode

When ``--replay`` is enabled (with ``--replay_trajectory <path>``), the env loads a recorded ``.pt`` trajectory and drives it via ``ReplayWrapper``. The replay env must use the same gym config (robot/objects/ActionManager) as the recording env.

Trajectories are recorded by passing ``--record_trajectory`` (or setting ``record_trajectory: true`` in the gym config); recorded episodes auto-save to ``~/.cache/embodichain_data/trajectories/<run_id>/`` (or ``--trajectory_save_dir``) at episode end, and the save path is logged at the end of the run. Point ``--replay_trajectory`` at one of these files (or any ``.pt`` produced by ``env.save_trajectory(path)``).

``--replay_mode`` selects how the trajectory is replayed:

- **``kinematic``** (default) - disable physics and write the recorded object states directly each step. Exact reproduction; produces observations only.
- **``dynamic``** - feed the recorded robot actions back through ``env.step`` so physics re-simulates the scene. Produces the full ``obs/reward/terminated/truncated/info``. Faithful even with an ``ActionManager`` (the raw action is re-preprocessed).
- **``control``** - interactive kinematic scrubber. Terminal commands:

  - **``n``** - next step immediately (no Enter required)
  - **``p``** - previous step immediately (no Enter required)
  - **``<N>``** - jump to step N
  - **``a``** - start auto-play; press any key to pause
  - **``r``** - reset to step 0
  - **``q``** - quit

  ``control`` mode needs a render window (re-run without ``--headless``).
  Dataset saving is disabled automatically in this mode.

``--replay`` and ``--preview`` are mutually exclusive.

See {doc}`run_task` for the recorded file contents, environment compatibility
requirements, vectorized replay behavior, and a complete record/replay
workflow.

### Profiling

Pass ``--profile`` to record per-section wall time of the reset/step pipeline
and print a breakdown on ``env.close()``. Add ``--profile_output prof.json`` to
also dump the report as JSON.

```bash
embodichain run-task --gym_config config.yaml --headless --device cuda \
    --profile --profile_output prof.json --max_episodes 2
```

The profiler instruments the full step/reset chain with hierarchical, nested
section names (a parent's time includes its children). Example report:

```
section                     calls   mean(ms)      min      max     std  total(s)     %par
-------------------------------------------------------------------------------------------
step                          196     33.214    30.012   45.330   2.841     6.510   100.0%
  step.sim_update              196     12.410    11.802   18.321   0.902     2.432    37.3%
  step.get_obs                 196      8.230     7.510   10.612   0.512     1.613    24.8%
    step.get_obs.sensor          196      7.510     6.800    9.401   0.480     1.472    91.3%
      step.get_obs.sensor.render_camera_group   196   7.388  ...   100.0%
      step.get_obs.sensor.sensor_fetch          196   0.121  ...     1.6%
    step.get_obs.proprio        196      0.538     0.429    0.966   0.082     0.105     6.5%
    step.get_obs.extend         196      0.535     0.342    5.475   0.396     0.105     6.5%
  step.update_sim_state        196      1.342     0.736    4.256   0.808     0.263     4.0%
  ...
reset                           1   1075.858  ...   100.0%
  reset.initialize_episode      1    999.485  ...    92.9%
    reset.initialize_episode.event_reset      1   682.162  ...
    reset.initialize_episode.record_camera_save  1 315.435 ...
```

Notes:

- Only **wall time** is profiled. GPU-memory profiling is not available in this
  release.
- Every registered **event** and **observation** functor is timed individually
  and automatically (via ``ManagerBase._call_functor``), nesting under its
  manager call site -- e.g. ``step.update_sim_state.event_interval.record_camera``
  or ``step.get_obs.extend.obs_compute.norm_robot_eef_joint``. ``calls``
  reflects the firing count (interval event functors fire every
  ``interval_step``).
- For GPU workloads run with ``--device cuda``. The default
  ``sync_cuda=False`` keeps overhead low and reflects CPU-side cost (including
  any syncs the sim performs internally); set ``sync_cuda=True`` on
  ``EnvProfilerCfg`` for accurate absolute GPU timings (it forces
  ``torch.cuda.synchronize()`` at section boundaries).
- The first ``warmup_steps`` (default 5) step/reset samples are discarded so
  JIT/cuDNN autotune setup does not skew the averages.
- ``%par`` is the share of the immediate parent section's total; ``(other)``
  is the parent total minus its measured children (inter-section overhead).
- Set ``nvtx=True`` on ``EnvProfilerCfg`` to also emit NVTX ranges, which show
  up named in an Nsight Systems timeline when running under ``nsys profile``.

In environment code, set
``cfg.profiler = EnvProfilerCfg(enable_time=True, ...)``
(``cfg.profiler is None`` leaves profiling disabled unless
``cfg.sim_cfg.profiler`` is configured directly). The profiler remains
available as ``env._profiler``; call
``env._profiler.report()`` to print mid-run. The report is flushed in
``env.close()`` before the environment releases its simulation and returns to Python.

The profiler is owned by the simulation layer and can also be used without a
Gym environment:

```python
from embodichain.lab.sim import ProfilerCfg, SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg

with SimulationManager(
    SimulationManagerCfg(
        headless=True,
        physics_cfg=NewtonPhysicsCfg(device="cpu"),
        profiler=ProfilerCfg(enable_time=True, warmup_steps=0),
    )
) as sim:
    sim.prepare()
    sim.update(step=10)
    sim.profiler.report()
```

Standalone updates are reported below ``sim_update``. When an environment owns
the manager, it reuses the same instance and simulation sections stay below the
existing ``step.sim_update`` path. The legacy ``EnvProfiler`` and
``EnvProfilerCfg`` imports remain aliases of ``Profiler`` and ``ProfilerCfg``.
Within ``physics_steps``, ``gizmo_update`` and ``world_update`` are sampled once
per physics substep. Optional window recording and Viser publication are
reported separately as ``window_record_capture`` and
``visualization_capture``, so they are not attributed to physics time.

---

(cli-preview-lerobot-data)=
## Preview LeRobot Data

Print and validate one recorded LeRobot episode without launching the
simulator:

```bash
embodichain preview_lerobot_data \
    outputs/lerobot/task_program \
    --latest \
    --episode 0 \
    --expect-segments 3
```

The positional path must be an exact dataset root containing
`meta/info.json`, unless `--latest` is used to select the newest direct child.
`--expect-segments` is an optional exact-count assertion; it does not select,
split, or modify segments.

| Argument | Default | Description |
|---|---|---|
| ``dataset_root`` | *(required)* | Dataset root, or parent directory with ``--latest`` |
| ``--episode`` | ``0`` | Episode index to inspect |
| ``--expect-segments`` | *(unchecked)* | Fail unless the episode has exactly this many segments |
| ``--latest`` | ``False`` | Select the newest direct child dataset |

The command prints dataset format, robot, FPS, state/action shapes and ranges,
task text, segment frame ranges, subtask descriptions, and sidecar success. It
returns status 0 when all checks pass, 1 for a validation mismatch, and 2 when
the path, episode, or dataset cannot be loaded. For the complete validation
contract and a comparison with LeRobot's official Rerun visualization, see
{ref}`Inspect Recorded LeRobot Data <tutorial_data_expansion_preview>`.

---

(cli-dataset-tools)=
## Offline Dataset Tools

Use an exact finalized dataset root containing `meta/info.json`:

```bash
embodichain dataset validate /absolute/path/to/dataset \
    --media-frame-counts --output /tmp/validation.json
embodichain dataset split /absolute/path/to/dataset /tmp/split.json \
    --fractions 0.8 0.1 0.1 --seed 42 --success-only
embodichain dataset recover /absolute/path/to/dataset
embodichain dataset recover /absolute/path/to/dataset --repair
```

| Command | Purpose |
| --- | --- |
| `dataset validate` | Check frames, timing, action/language references, segments, provenance and optional media |
| `dataset split` | Write a quality-filtered manifest that keeps source episodes and derivatives together |
| `dataset recover` | Diagnose commit evidence; `--repair` can restore missing sidecars after disk verification |

These commands operate without simulation. Stop writers before inspection or
repair. They use an exact root and do not support preview's `--latest` option.
Validation/recovery returns `1` for errors or unresolved evidence; successful
operations return `0`, and invalid requests return `2`. Run each subcommand
with `--help` for arguments. See {doc}`offline_expert_datasets` for complete
parameters, report fields, quality/grouping rules, and recovery boundaries.

The separate `embodichain-lerobot-export SOURCE DESTINATION` command runs in a
Python 3.12 environment pinned to LeRobot 0.6.1. Installation, official language
recipes, and depth units are covered in {doc}`lerobot_export`.

---

## Train RL

Launch reinforcement learning training from a JSON or YAML config file.

```bash
# Train with a config file (JSON or YAML)
embodichain train-rl --config embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml

# JSON configs remain supported
embodichain train-rl --config embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/agents/ppo.json

# Multi-GPU distributed training
torchrun --nproc_per_node=2 -m embodichain train-rl \
    --config embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/agents/ppo.json \
    --distributed
```

The module entry point remains available for compatibility:

```bash
python -m embodichain.learning.rl.train --config embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| ``--config`` | *(required)* | Path to the RL training config file (``.json``, ``.yaml``, or ``.yml``) |
| ``--distributed`` | ``None`` | Enable multi-GPU distributed training. If omitted, uses ``trainer.distributed`` from the config. Use ``--no-distributed`` to force single-process training. |
| ``--profile`` | ``False`` | Same as ``run-task --profile``; profiles the training gym env during rollouts. Requires ``trainer.gym_config``. |
| ``--profile_output`` | ``None`` | Dump the profiling report as JSON on ``env.close()`` (requires ``--profile``). |
| ``--resume`` | ``None`` | Resume an explicit checkpoint file, or select ``latest`` / ``best`` from ``--run``. |
| ``--run`` | ``None`` | Source training run for ``--resume latest`` or ``--resume best``. |
| ``--resume-scheduler`` | ``restore`` | Continue the saved learning-rate curve. ``restart`` keeps optimizer momentum and starts the curve from the current config's learning rate. |

### Motion tracking workflows

Install the matching official extensions and prepare `LAFAN1G1` under
`EMBODICHAIN_DATA_ROOT`. The {ref}`DexForce H1 guide <robot-dexforce-h1>`
covers conversion to `LAFAN1H1`. Run each recipe in a separate directory.

```bash
embodichain show-task motion_tracking
AGENTS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/agents
embodichain train-rl --config "$AGENTS/supermimic.yaml" --gym-config "${AGENTS%/agents}/env.g1.mujoco_warp.yaml" --output outputs/g1
embodichain train-rl --config "$AGENTS/supermimic.yaml" --gym-config "${AGENTS%/agents}/env.h1.mujoco_warp.yaml" --output outputs/h1
```

Use `blinkmimic.yaml` or `xmimic_v2.yaml` with the same deployment to
select BlinkMimic or XMimic v2. All three robots default to Newton with MuJoCo Warp.
Use `env.<robot>.dexuni.yaml` for Newton with DexUni. For a bound recipe
with only `trainer.gym_config` and `workflow.preset`, run
`embodichain train-rl --config run.yaml`.
The [motion tracking task](../resources/task/locomotion/tracking.rst)
shows how to choose the environment and algorithm independently.

Choose LAFAN1, mixed, BONES-SEED or a custom YAML with the {ref}`tracking dataset guide <tracking-mixed-corpus>`.

The motion workflow uses a single GPU. Select one with `CUDA_VISIBLE_DEVICES`.
For a short check, append `--num-envs 16 --updates 1 --eval-cap 32`.
The deployment selector `--gym-config` also accepts unbound PPO agents.
The other flags in this table require a workflow recipe.

| Flag | Meaning |
|---|---|
| `--gym-config` | Bind an agent template with `trainer.gym_config: null`. A recipe with an existing deployment rejects this option. |
| `--output` | New or empty directory. A new run otherwise uses a timestamped directory under `outputs/`. Resuming defaults to the checkpoint directory. |
| `--updates` | Absolute policy update target within the recipe budget. The trainer converts this to collections using `workflow.updates_per_collect`. |
| `--num-envs` | Override physical environments and cap the imagined rollout batch at this size. |
| `--eval-cap` | Maximum frames per clip during training evaluation, including frame zero. A capped check cannot establish convergence. |
| `--wm-checkpoint` | Initialize RWM weights from a fitted or online checkpoint. The fixed-model recipe needs this or a resume checkpoint. |

For example, after the one-update H1 check above, continue to update two and
evaluate its selected policy. Use the saved config to retain batch overrides.

```bash
embodichain train-rl --config outputs/h1/configs/train.json --run outputs/h1 \
  --resume latest --updates 2 --eval-cap 32
embodichain eval-policy outputs/h1 --checkpoint best --control-steps 31
```

For these workflows `latest.pt` resumes the optimizer and sampler state.
`last.pt` and numbered snapshots contain evaluation weights. Scheduled scoring also writes `best.pt`. The trainer refills measured replay
after restoring the learner.  Distributed mode, environment profiling
and scheduler restarts are unsupported for these recipes.

`eval-policy RUN` reads `run-manifest.json` and scores each reference clip
once from frame zero. Omit `--control-steps` for full evaluation. This headless
mode uses the saved scene and clip selection. The default is one environment per clip. Use `--num-envs` for evaluation batches. The report under
`RUN/evaluations/` includes `metrics` and per-clip rows. See
[model-based RL](../overview/rl/model_based.md) for counter semantics.

### Resume training

For standard runs outside the motion workflows, PPO, GRPO and APG use the same resume arguments:

```bash
embodichain train-rl --config train.yaml --resume outputs/source/checkpoints/policy.pt
embodichain train-rl --config train.yaml --resume latest --run outputs/source
embodichain train-rl --config train.yaml --resume best --run outputs/source
embodichain train-rl --config train.yaml --resume latest --run outputs/source --resume-scheduler restart
```

Training resumes into a new output run. Budgets remain cumulative: a checkpoint
with 100 completed updates and a target of 300 continues for 200 updates. A
target already reached performs zero updates. Differentiable RL routes (both
``trainer.gym_config`` and ``trainer.learning_env``, across ``segmented``,
``complete``, ``checkpointed_bptt``, and ``ahac``) use ``iterations`` as the
attempted-update target unless ``total_timesteps`` is explicitly supplied, while
``global_step`` counts collected samples and summaries separate successful from
skipped updates.

Resume restores policy and normalization statistics, optimizer, scheduler,
counters, best evaluation state, and Python/NumPy/Torch RNG. The environment
starts a new episode. Compatibility checks run before collection and report
the differing algorithm, policy, environment, input/output layout, or optimizer
fields. Existing standard checkpoints and APG schema-v1 checkpoints load their
available state; missing metadata and RNG are reported. GRPO with KL requires
its saved reference policy.

CLI and programmatic trainers can exchange checkpoints. When either trainer
lacks CLI configuration context, loading reports that limitation and checks
the runtime policy, algorithm, spaces, and available trainer metadata.
APG additionally checks its effective BPTT strategy configuration and state
(``bptt_state``, including AHAC's active segment cap), gradient-accumulation
and action settings, environment ``DifferentiationSpec``, and—when enabled—the
complete Grad-AdvDR controller state (parameter tensors, resolved physical
bounds, step counter, and RNG) before mutating live learner state. Pre-strategy
schema-v2 files for ``NeRDModelEnv`` and ``MotionModelEnv`` match their
historical transition contracts and warn about unverifiable ``step_dt`` and
``checkpoint_replay``.

``restore`` preserves the original scheduler horizon. Extending a zero-ending
linear curve past that horizon requires ``restart``; an unspecified new horizon
is bound to the remaining update budget. Subsequent checkpoints preserve the
restarted curve.

``latest`` and ``best`` resolve the exact path recorded in ``run-manifest.json``.
A missing manifest, absent selected entry, missing file, or invalid checkpoint
raises an error; training resume never substitutes another checkpoint. In
particular, ``best`` requires a run that has produced a best checkpoint.
Schema-v2 learning state can be restored from an explicit file without its
source run. Selector-based resume also works when unselected historical
checkpoints or archived configuration snapshots are missing; the current
``--config`` still supplies the environment and policy construction settings.

The historical best score is restored, but historical best files are not copied
into the new run. Its ``best`` entry remains empty until a new evaluation improves
that score. The source run retains its own best entry.

Variable-horizon APG accepts an update budget or an explicit scheduler horizon.
With a transition budget, the restored linear horizon is checked before each
actual optimizer update.

Periodic and best saves update ``run-manifest.json`` after atomically writing
a completed-update checkpoint. Configuration snapshots are frozen from the
loaded configuration on the first save and reused by subsequent saves. A final
save reuses a periodic or best checkpoint from the same update. Before a
subsequent save or final reuse, the active run checks its last saved checkpoint,
manifest, and the files referenced by that manifest. Missing files raise an
error at that boundary with their paths; deleted artifacts are not recreated.
Unreferenced historical checkpoints may be removed. An interrupted update
retains the preceding checkpoint. Distributed resume requires the same
process count; every rank
participates in saving and loading, while rank zero owns file writes. Each rank
restores its own RNG and observation-normalization buffers.

See the Profiling section under Run Env for report format. Outputs are written to ``./outputs/<exp_name>_<timestamp>/`` (TensorBoard logs and checkpoints). See the :doc:`../tutorial/rl` tutorial for config structure and training workflow.

---

## Policy Evaluation

### Pretrained policies

Download an official policy and open its simulator task:

```bash
embodichain eval-policy --pretrained g1-flat-ppo-newton \
    --viewer --command 0.3 0 0 --device cuda:0 --sim-device gpu
```

Model IDs are directory names under `policies/` in
[DexForceAI/embodichain_model](https://huggingface.co/DexForceAI/embodichain_model).
The shipped default selects a tested HF commit. `--revision <commit-or-tag>`
can select another repository snapshot; named revisions resolve to one commit
before the index and model are downloaded. That snapshot must use a supported
model format and an installed task package.

For {ref}`DexForce H1 motion tracking <robot-dexforce-h1>`, use
`embodichain eval-policy --pretrained dexforce-h1-motion-rwm-dexuni --control-steps 250`.
For the published G1 actor, use
`embodichain playground run g1-supermimic --headless --control-steps 250`.
Both use the physical deployment and measured-position input declared by the
policy catalog. A local [motion tracking run](#motion-tracking-workflows)
uses its own saved deployment and observation settings.

The first run downloads only the selected model bundle, then resolves robot
assets through the existing asset downloader. Later runs reuse downloaded
files. The published velocity tracking configs default to `fast-rt`; `--duration 20`
bounds a Viewer run. Omit `--viewer` and use `--episodes 1 --num-envs 1` for
Headless evaluation.

`--cache-dir` changes the model cache root, which defaults to
`~/.cache/embodichain/policies`. Robot assets still use `EMBODICHAIN_DATA_ROOT`.
Reports default to `./outputs/policy_eval/<model-id>/` and record the actual HF
repository, commit and model ID. `--output` overrides that output location.

`--pretrained` cannot be combined with RUN, `--profile`, `--checkpoint`,
`--config` or `--gym-config`: each published bundle supplies its matching
weights and configuration. `--offline` remains an external Profile option.

### Local checkpoints

Evaluate the latest checkpoint from an EmbodiChain training run:

```bash
embodichain eval-policy outputs/my_policy_<timestamp>
```

Open a simulator task in the Viewer:

```bash
embodichain eval-policy outputs/my_policy_<timestamp> \
    --checkpoint best \
    --viewer \
    --renderer hybrid
```

Evaluate an explicit EmbodiChain checkpoint:

```bash
embodichain eval-policy \
    --checkpoint /path/to/policy.pt \
    --config /path/to/train.yaml \
    --gym-config /path/to/gym.yaml
```

### Main arguments

| Argument | Default | Description |
|---|---|---|
| ``RUN`` | *(optional)* | Training run containing ``run-manifest.json`` |
| ``--pretrained`` | *(optional)* | Official pretrained model ID; supplies a complete RUN |
| ``--revision`` | Tested HF commit | Repository revision for ``--pretrained`` |
| ``--cache-dir`` | Model or Profile cache | Cache root for ``--pretrained`` or external Profiles |
| ``--checkpoint`` | ``latest`` with RUN | ``latest``, ``best``, or a checkpoint path |
| ``--config`` | RUN manifest | Training configuration override |
| ``--gym-config`` | RUN manifest | Simulator task configuration override |
| ``--episodes`` | Training configuration | Number of completed task episodes |
| ``--num-envs`` | Training configuration | Number of parallel Headless environments |
| ``--viewer`` | Headless | Open the original simulator task in the DexSim Viewer |
| ``--control-steps`` | Viewer runs continuously | Exact number of Policy actions |
| ``--duration`` | *(optional)* | Duration converted to integer control steps |
| ``--command`` | Task default | Native velocity command ``vx vy yaw_rate`` or external Profile command |
| ``--keymap`` | ``wasd`` | Viewer command keys: ``wasd`` or ``arrows`` |
| ``--renderer`` | Saved Gym/trainer config (headless) or ``hybrid`` (``--viewer``) | Renderer override; headless differentiable Gym runs inherit ``no-render`` |
| ``--device`` | Training configuration | PyTorch inference device |
| ``--sim-device`` | Inference device | Simulation device |
| ``--output`` | RUN/checkpoint evaluations; ``outputs/policy_eval/<model-id>`` for pretrained | Evaluation output parent directory |

External Motion Profiles use the same command with `--profile`. See
{doc}`policy_evaluation` for training-run layout, execution paths, Viewer
controls, output reports, and the complete ANYmal-C example.

---

## Annotate Grasp

Launch the browser-based grasp-region annotation tool.

```bash
embodichain annotate-grasp --mesh_path /path/to/object.ply
```

Run ``embodichain annotate-grasp --help`` for sampling, gripper-length, port,
and device options.

---

## URDF Convex Decomposition

Generate CoACD pieces, a single convex hull, or an oriented box for selected
links. The CLI prints conversion statistics and the output path.

```bash
embodichain decompose-urdf \
    --urdf_path ./assets/robot.urdf \
    --output_urdf_name robot_convex.urdf \
    --mode single_hull \
    --output_dir ./outputs/robot_opt
```

Keep the original assets accessible for retained meshes and textures. See
[URDF convex decomposition](../features/toolkits/convex_decomposition.md)
for link filters, vertex limits, scaling and inertia recomputation.

---

## Benchmarks

Run the packaged benchmark suites through the same CLI:

```bash
# RL train/evaluate/report workflow
embodichain benchmark rl --tasks push_cube --algorithms ppo

# Kinematic solver and motion-generation benchmarks
embodichain benchmark robotics-kinematic-solver --solvers all
embodichain benchmark motion-generation --suite franka_smoke

# Atomic Skills, grasp generation, and workspace analysis
embodichain benchmark atomic-skill-profile --smoke
embodichain benchmark grasp-pose-generator run \
    --suite extensions/src/embodichain/extensions/benchmarks/grasp_pose_generator/suite.yaml \
    --headless --output outputs/benchmarks/grasp
embodichain benchmark workspace-analyzer
```

The grasp benchmark samples antipodal contacts more than 1 mm apart and
below each gripper's maximum opening. Physical validation still checks the
calibrated finger travel. The sampling limit applies only to generated poses.

Use ``embodichain benchmark --help`` to list benchmark suites and
``embodichain benchmark <suite> --help`` for suite-specific arguments.

---

## Workspace Cache

Inspect disk usage and manage workspace analyzer cache sessions:

```bash
embodichain workspace-cache list
embodichain workspace-cache info <session>
embodichain workspace-cache size
embodichain workspace-cache clean <session>
```

Use ``embodichain workspace-cache clean --all`` to remove every workspace
analyzer cache session; the command asks for confirmation before deletion.
