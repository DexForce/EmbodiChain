(feature-policy-playground)=
# Policy & Scene Playground

Discover which integrated robots ship with runnable policies, browse and
validate reusable SimReady scenes, launch saved demo presets, prepare cached
weights or scene assets, and run interactive desktop, Viser, WebRTC, or
headless sessions from a single CLI (`embodichain playground`) without writing
training or environment glue code.

For Python composition (`ComposedRobotPolicy`, `DirectSceneSession`),
declarative YAML configs, DexPilot MCP integration, and registering custom
policies, scenes, demos, or providers, see {doc}`/guides/policy_playground`.

## Discover policies for a robot

Start from the robot catalog to see which robots have registered runnable
policies, without importing PyTorch, ONNX Runtime, or DexSim:

```bash
# Show all robots together with their registered policy counts (* marks a default)
embodichain list-robot

# Show only robots that have runnable policies
embodichain list-robot --with-policies

# List all registered runnable policies (alias: embodichain list-policy)
embodichain playground list

# Filter policies for a specific robot, physics backend, or DexPilot support
embodichain playground list --robot UnitreeG1
embodichain playground list --robot ANYmalC --session-ready
embodichain playground list --family rl_bundle --json

# Inspect full binding, timing, DexPilot capability schema, and local cache status
embodichain playground info g1-flat-ppo-newton
```

### Official built-in policies

Installing the local `extensions/` project registers official policies via the
`embodichain.policies` entry point:

| Policy ID | Robot ID | Family | Execution Mode | Physics | Control Hz | Playground | DexPilot Session |
|---|---|---|---|---|---|---|---|
| Flat velocity PPO (see below) | Six presets | `rl_bundle` | `continuous` | `default` or `newton` | 50 Hz | Viewer / Web / Headless | Yes |
| `g1-supermimic` | `UnitreeG1` | `motion_tracking` | `episodic` | `newton` | 50 Hz | Headless | No |
| `dexforce-h1-motion-rwm-dexuni`* | `DexforceH1` | `rl_bundle` | `episodic` | `newton` | 50 Hz | Headless | No |
| `anymal-c-newton-velocity`* | `ANYmalC` | `motion_profile` | `continuous` | `default` | 50 Hz | Viewer / Headless | Yes |
| `rp1-xmimic-v2` | `RoboPartyRP1` (`28dof`) | `motion_tracking` | `episodic` | `newton` | 50 Hz | Headless | No |
| `rp1-partymimic-sparse5`* | `RoboPartyRP1` (`28dof`) | `onnx_controller` | `episodic` | `newton` | 50 Hz | Viewer / Headless | Via `rp1_loaded_step_up` |
| `microduck-walking`* and other MicroDuck ONNX releases | `MicroDuck` | `onnx_controller` | `episodic` | `newton` | 50 Hz | Viewer / Headless | No |

`*` marks the default policy registered for its robot. For a `custom_scene`
policy, the provider assembles the robot, fixtures and initial state. Check
`supports_viewer`, `supports_headless` and `supports_web` for launch modes.
Attachment to an existing DexPilot session is a separate capability.

### Flat-ground velocity policies

Each column selects a separately trained checkpoint. The suffix fixes the
physics backend. Choose the policy ID explicitly to use a different backend
or to run PPO on ANYmal-C or MicroDuck, which default to their existing
TorchScript and ONNX policies.

| Robot ID | Default physics | Newton physics |
|---|---|---|
| `UnitreeG1` | `g1-flat-ppo-default` | `g1-flat-ppo-newton`* |
| `UnitreeGo1` | `go1-flat-ppo-default` | `go1-flat-ppo-newton`* |
| `UnitreeGo2` | `go2-flat-ppo-default` | `go2-flat-ppo-newton`* |
| `UnitreeH1_2` | `h1-2-flat-ppo-default` | `h1-2-flat-ppo-newton`* |
| `ANYmalC` | `anymal-c-flat-ppo-default` | `anymal-c-flat-ppo-newton` |
| `MicroDuck` | `microduck-flat-ppo-default` | `microduck-flat-ppo-newton` |

The ANYmal-C default-backend checkpoint and both MicroDuck PPO checkpoints
are experimental. Sampled-command episodes can terminate early. A fixed
step budget alone does not check posture or velocity tracking.

Use a single environment for a fixed command. The three values specify
forward and lateral velocity in m/s and yaw rate in rad/s. At 50 Hz,
250 control steps cover five seconds. For a native Gym evaluation with the
task's sampled commands, use `--episodes` without a fixed command or step cap.

```bash
embodichain playground run go2-flat-ppo-newton --headless \
  --command 0.3 0 0 --control-steps 250 --sim-device gpu --renderer no-render
embodichain playground run h1-2-flat-ppo-default --headless --num-envs 1 --episodes 1
```

## Prepare artifacts and launch in Playground

`embodichain playground run` opens the interactive desktop viewer by default and
automatically downloads missing weights into the shared policy cache
(`EMBODICHAIN_POLICY_CACHE` or `~/.cache/embodichain/policies`).

```bash
# Pre-download and verify artifacts ahead of time (or offline-verify with --offline)
embodichain playground prepare g1-flat-ppo-newton
embodichain playground prepare --robot ANYmalC

# Run directly by policy ID (auto-selects its bound robot)
embodichain playground run g1-flat-ppo-newton

# Run by robot ID (auto-selects the robot's default policy)
embodichain playground run --robot ANYmalC

# Headless smoke rollout with a fixed velocity command
embodichain playground run anymal-c-newton-velocity \
  --headless --command 0.8 0.0 0.0 --control-steps 200 --json

# WebRTC viewport (for supported policies)
embodichain playground run g1-flat-ppo-newton --web

# Run a local train-rl checkpoint directory directly
embodichain playground run --run outputs/my_rl_run --headless --episodes 1
```

Use `--no-auto-prepare` or `--offline` to require locally cached artifacts
without network access.

## Specialized policy families

### Unitree G1 SuperMimic

Select `g1-supermimic` explicitly to track whole-body reference motions.
Running with `--robot UnitreeG1` alone still selects the Newton velocity policy.
SuperMimic uses a CUDA GPU and the Newton backend with MuJoCo Warp at 50 Hz.

Prepare the motion library once, then cache the policy and its independent
`UnitreeG1Motion` asset. Keep `EMBODICHAIN_DATA_ROOT` set to the same directory.
Skip the first command if it already contains `LAFAN1G1/motion.npz`. See the
[motion data guide](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking#prepare-the-motion-data)
for sources, notices and offline preparation.

```bash
embodichain run-example data_pipeline/motion/prepare_lafan1.py
embodichain data download --name UnitreeG1Motion
embodichain playground prepare g1-supermimic

# Check the first five seconds of each clip.
embodichain playground run g1-supermimic --headless --offline --control-steps 250

# Evaluate the full library from the first frame of each reference.
embodichain playground run g1-supermimic --headless --offline --output outputs/g1-supermimic --json
```

The geometry download includes the URDF, meshes and upstream license.
An offline run checks the extracted files against their pinned hashes. If a
file is missing or corrupt, rerun the geometry download while online.

Playground verifies the [published inference weights](https://huggingface.co/DexForceAI/embodichain_model/tree/91fc38ab46030238eeb8762d38b3f3aac618ae18/neural_dynamics/motion_tracking/g1/v1)
and notices in the policy cache. The registered deployment selects the
measured-position input used by this actor. The evaluator assigns one
environment to each of the 40 clips. Omit `--num-envs`,
`--episodes` and velocity commands. The evaluator supports headless runs only.

For a complete run, check `full_horizon`, `failures`, `metrics.complete` and
`metrics.coverage` in the evaluation file at `report_path`. The `clips` array
lists the number of steps, end reasons and tracking errors for each motion.
A capped run stops at `evaluation_limit` and does not measure full coverage.

### RoboParty RP1 XMimic v2

Use `rp1-xmimic-v2` for whole-body motion tracking on the 28-joint RP1.
The default RP1 policy remains PartyMimic for carrying scenarios.
XMimic v2 runs headless at 50 Hz on a CUDA GPU with Newton and MuJoCo Warp.

Prepare the G1 library as described above, then retarget it once for RP1.
Skip the retargeting command if `LAFAN1RP1/motion.npz` is already available
under the same `EMBODICHAIN_DATA_ROOT`. For a fresh conversion, let the
converter create the `LAFAN1RP1` directory. The motion library stays local.

```bash
root="${EMBODICHAIN_DATA_ROOT:-$HOME/.cache/embodichain_data}"
if [ ! -f "$root/LAFAN1RP1/motion.npz" ]; then
  embodichain run-example data_pipeline/motion/retarget.py \
    --source-profile unitree/g1 --target-profile roboparty/rp1 \
    --source "$root/LAFAN1G1" --output "$root/LAFAN1RP1" --device cuda:0
fi
embodichain playground run rp1-xmimic-v2 --headless --output outputs/rp1-xmimic-v2 --json
```

The first run downloads and verifies the [inference weights and notices](https://huggingface.co/DexForceAI/embodichain_model/tree/4d2113c569a113b414886daf49f36aec2189331f/neural_dynamics/motion_tracking/rp1/xmimic_v2/v1).
To cache them separately, run `embodichain playground prepare rp1-xmimic-v2`.
Use `--control-steps 250` for a five-second check per clip or omit the cap to
evaluate all 40 references. The report uses the same metrics as SuperMimic.

### DexForce H1 reference motion

This policy tracks whole-body motion on the 31-joint DexForce H1. It uses
CUDA and DexUni. Follow the {ref}`DexForce H1 guide <robot-dexforce-h1>`
to prepare the robot and retarget the LAFAN1 library.
Keep `EMBODICHAIN_DATA_ROOT` set to the same directory for preparation and
evaluation. The model download does not include `LAFAN1H1/motion.npz`.

```bash
embodichain playground prepare dexforce-h1-motion-rwm-dexuni
embodichain playground run dexforce-h1-motion-rwm-dexuni --headless --control-steps 250
embodichain playground run --robot DexforceH1 --headless --output outputs/h1-motion
```

The step cap applies to **each clip**. Omit it for full tracking and turn
evaluation. Inspect the per-clip results in `episodes` and the complete
evaluation at `report_path`. Clip completion alone does not establish
tracking quality. This experimental checkpoint can finish all clips with
head contacts. Check `metrics.qualified` in the evaluation file.
The registered H1 deployment specifies the physics backend and torso XYZ
input required by this actor. The workflow accepts neither velocity commands
nor `--episodes`. Local training checkpoints carry their own deployment and
observation settings. Use the [motion tracking workflow](../guides/cli.md#motion-tracking-workflows)
to evaluate them.

### Carrying (RoboParty RP1) and MicroDuck scenes

Install the `policy-deploy` extra. Select a policy by ID or use `--robot` and
`--scenario` to select a matching policy. The desktop viewer uses the DexSim
camera, materials and lighting from each example. RP1 uses FastRT and its
converted USD scene. MicroDuck uses OfflineRT and follows the measured robot
and props in the corresponding Motion Lab bay. Drag to orbit and scroll to
zoom. The viewer requires a supported NVIDIA GPU and a desktop display.
Use `--headless` to skip rendering and presentation assets. These scenes
run one episode in one World and use CPU ONNX inference.
They do not support WebRTC or external velocity commands.

```bash
embodichain playground run rp1-partymimic-sparse5 --scenario walk
embodichain playground run --robot RoboPartyRP1 --scenario step-up --headless --output outputs/rp1
embodichain playground list --robot MicroDuck
embodichain playground run microduck-roulade
embodichain playground run --robot MicroDuck --scenario basketball --headless --json
```

`embodichain playground prepare rp1-partymimic-sparse5` uses Git and `uv`
to cache the robot description, USD converter and matching ONNX/YAML pair. `walk` carries a 2 kg crate on
level ground. `step-up` carries a 1.5 kg crate onto a 48 cm platform. Both
use the RP Hands and wrist welds. Use `--policy-params '{"unloaded":true}'`
to remove the payload. CUDA selects Newton/DexUni. `--sim-device cpu`
selects Newton's CPU MuJoCo path. With `--output`, the generated scene
and JSON report are retained. Inspect `episodes[0].passed` after a complete
reference. A shortened run leaves this result unset.

MicroDuck policy IDs use the original release name after `microduck-`.
Each selects its own reset pose, props, actuator model and optional fallback
weights. For example, `kick-left` adds a free ball and `roller-crouch` uses
the wheel scene. The simulation uses DexUni CPU physics. `--seed` selects
the reset seed. Community scenarios such as basketball use the pinned
mjlab environment only to export a reset. Set
`MICRODUCK_SCENE_PREPARATION_PYTHON` and, when needed,
`MICRODUCK_SCENE_PREPARATION_PYTHONPATH` as described in the
[MicroDuck example](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/microduck_policies).
For the 318 Lab jump, supply `--checkpoint /path/to/jump.onnx`. Other
MicroDuck releases also accept a local actor with the matching digest.
An offline run uses that file directly and still checks the scene sources,
any fallback weights and the fixture for the requested seed. Completion of a replay records the measured motion
and does not certify success at climbing, jumping or other tasks.

The first MicroDuck viewer launch downloads and checks the Motion Lab texture
pack. Before using the viewer offline, launch once online or run
`embodichain run-example learning/microduck_policies/motion_lab --prepare-assets`.
With a custom policy cache, pass `--assets-cache <cache-dir>/microduck/motion-lab-v1`
to the asset preparation command.

Both providers reuse the original example caches by default when available.
Use `--cache-dir` to isolate a deployment. `--control-steps` or `--duration`
can shorten the release horizon. To generate a cinematic Motion Lab replay,
use the example's trace and rendering workflow. Playground rejects
`--record-video` for these scenes.

## Reusable scenes and demo presets

Installing `embodichain-extensions` also registers official reusable scenes via
`embodichain.scenes` (`embodichain.extensions.scenes`) and curated Playground
demo presets via `embodichain.playground_demos`
(`embodichain.extensions.playground`). Cold scene and demo listing reads pure
catalog metadata without importing PyTorch, DexSim, or simulation modules.

```bash
# List reusable scenes (alias: embodichain list-scene)
embodichain playground scene list
embodichain list-scene --interactive
embodichain list-scene --visual-only --json

# Inspect anchors, regions, parameters, expansion presets, and 5-axis evidence
embodichain playground scene info robocasa-kitchen --no-cache-check

# Prepare cached assets and run static, bridge, and multi-env runtime validation
embodichain playground scene prepare industrial-assembly-workbench
embodichain playground scene validate industrial-assembly-workbench \
  --runtime --num-envs 4 --check-expansion --check-gym --check-gensim-export --offline

# Export a portable GenSim scene_export/ bundle and preview it directly
embodichain playground scene export-gensim industrial-assembly-workbench --output ./exports/assembly_scene
embodichain playground run --gensim ./exports/assembly_scene --headless --simulate --steps 40

# Export an editable tabletop GenSim scene_export/ bundle for editor round trips
embodichain playground scene export-gensim tabletop-four-bases --output ./exports/tabletop_scene

# Preview or step canonical scenes directly in Playground
embodichain playground run --scene robocasa-kitchen --headless --simulate --steps 60 --check-reset
embodichain playground run --scene industrial-assembly-workbench \
  --scene-params '{"hole_shape":"hex","clearance_mm":1.5}' --presentation-pack industrial-workshop
embodichain playground run --scene locomotion-terrain-course \
  --scene-params '{"terrain_type":"curriculum_grid","difficulty":0.6}' --headless --simulate --steps 40
embodichain playground run --scene demo-studio --viser

# Discover and launch curated demo presets
embodichain playground demo list
embodichain playground demo info rp1-carry-step
embodichain playground run --demo industrial-assembly-preview --headless --offline
```

### Official reusable scenes

| Scene ID | Kind | Interactive / Visual | Physics Backends | Description |
|---|---|---|---|---|
| `robocasa-kitchen` | `hybrid` | Interactive (`6` joints, mobile corridor) | `default`, `newton`* | Canonical household & mobile-manipulation kitchen: offline multi-env L-shaped modular kitchen + robot-free converted RoboCasa365 USD presets (`open_microwave`, `collect_washing`, `set_bowls`, `load_fridge`; CC BY 4.0) |
| `industrial-assembly-workbench` | `hybrid` | Interactive (parametric socket/peg + drawer) | `default`, `newton`* | Canonical tabletop precision & industrial assembly workcell: procedural hollow socket plate (`hole_shape`, `clearance_mm`), matching peg/pins/blocks, `PlasticTray`, `ContainerMetal`, articulated `Drawer` |
| `locomotion-terrain-course` | `procedural` | Static terrain + obstacle corridor | `default`, `newton`* | Canonical zero-download procedural locomotion terrain & curriculum grid (`flat`, `slope`, `stairs_up`, `stairs_down`, `stepping_stones`, `narrow_bridge`, `rough_heightfield`, `curriculum_grid`) compatible with `HeightScanner` & `TerrainCurriculum` |
| `kitchen-appliance-workcell` | `hybrid` | Interactive (`5` joints) | `default`, `newton`* | Articulated microwave, sliding cabinet drawer, tabletop props, optional presentation shell |
| `cabinet-storage-workcell` | `fragment` | Interactive (`1` joint) | `default`*, `newton` | Articulated sliding drawer workcell aligned with `drawer_storage/env.yaml` |
| `tabletop-four-bases` | `procedural` | Interactive (`SceneRecipe`) | `default`, `newton`* | Seeded procedural tabletop layout with 4 support-base groups and manipulable props |
| `demo-studio`, `wood-lab`, `industrial-workshop`, `clean-lab` | `usd` | Static floor + visual room | `default`, `newton`* | SimReady room USD bundles (Z-up metres, static USD floor collider, GLB visuals) |
| `g1-rough-terrains` | `usd` | Static terrain | `newton`* | Locomotion rough terrain bundle for uneven-terrain experiments |
| `robosplatter-office-gs`, `discoverse-lab3-gs`, `robosimgs-tabletop-gs` | `usd` | Visual-only (3DGS) | `default`*, `newton` | Visual-only 3D Gaussian Splatting scans with no colliders |

`*` marks the scene's default physics backend.

Every `SceneSpec` reports five **independent** capability-evidence axes:
`rendering`, `physical_stepping`, `robot_interaction`, `task_execution`, and
`rl_readiness` (each `verified`, `unverified`, `failed`, or `unsupported`).
Passing rendering or stepping never implies robot interaction, task success, or
RL readiness. `rl_readiness` is marked `verified` only after multi-environment
(`--num-envs > 1`) stepping and batched reset pass. Visual-only scenes mark
physical dimensions `unsupported`, and `--headless` automatically skips
optional presentation packs unless `--screenshot` is requested.

Saved demo presets (`embodichain playground demo list`) pair a scene or
robot-policy scenario with explicit physical assumptions (for example, the
`0.48 m` step height on `rp1-carry-step`). Overriding a tracked parameter
through `--scene-params` or `--policy-params` fails closed before launching a
World unless the demo explicitly accepts that change.

## Export launch commands and first-run requirements

`embodichain playground list --json` includes a `playground` object on each
record. To inspect one policy without probing the cache, run
`embodichain playground info microduck-basketball --no-cache-check --json`.
The same object is available from
`embodichain.cli.playground_export.playground_launch(spec)`; scene and demo
records expose matching launch metadata via `scene_launch(spec)` and
`demo_launch(spec)`.

Schema version 1 reports `sdk_version`, `auto_prepare`, `extras` and
`requires_checkpoint`. Each entry in `launches` describes one supported
scenario and mode. Use its `run` command directly, or choose `offline` or
`cache` for a separate run. The ordered `prepare` commands populate the
default cache, including presentation assets for the selected viewer.
`downloads` and `dependencies` describe the expected resources and prerequisites
on a fresh machine. A required checkpoint path is a placeholder for a local
file. An empty launch list means standalone execution is unavailable.
For a source build, record the Git commit alongside the SDK version.

## Prerequisites and limitations

- Install official policies with `python -m pip install -e . -e ./extensions`
  from the repository root. For RP1 and MicroDuck ONNX scenes, use
  `python -m pip install -e ".[policy-deploy]" -e ./extensions`.
- **Launch modes vary by policy**: Check `supports_viewer`, `supports_headless`,
  and `supports_web` via `embodichain playground info <policy_id>`. Motion
  tracking evaluators (`g1-supermimic`, `dexforce-h1-motion-rwm-dexuni`) are
  headless-only, and custom-scene ONNX deployments reject `--record-video`,
  `--web`, and external velocity commands.
- **Separate motion libraries**: `g1-supermimic` and
  `dexforce-h1-motion-rwm-dexuni` require preparing the LAFAN1 motion assets in
  `EMBODICHAIN_DATA_ROOT` before running.

## Where to go next

- **Compose & register custom policies**: {doc}`/guides/policy_playground` for
  `ComposedRobotPolicy`, YAML configs, DexPilot MCP integration, manifests, and
  custom `PolicyProvider` implementations.
- **Related guides**: {doc}`/guides/robot_catalog`,
  {doc}`/guides/dexsim_session_controllers`, and {doc}`/guides/cli`.
- **API Reference**: {doc}`/api_reference/policy_composition`.
