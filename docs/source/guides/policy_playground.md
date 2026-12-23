(policy-playground)=
# Robot–Policy Composition & Playground

EmbodiChain pairs integrated robots from {doc}`robot_catalog` with runnable
policies through a lightweight metadata catalog (`embodichain.policy_registry`),
a reusable composition & controller runtime (`embodichain.lab.policy`), a
unified CLI (`embodichain playground`), and automatic discovery in DexPilot MCP.

## Discover Policies for a Robot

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

### Official Built-in Policies

Installing `embodichain[extensions]` registers official policies via the
`embodichain.policies` entry point:

| Policy ID | Robot ID | Family | Execution Mode | Physics | Control Hz | Playground | DexPilot Session |
|---|---|---|---|---|---|---|---|
| Flat velocity PPO (see below) | Six presets | `rl_bundle` | `continuous` | `default` or `newton` | 50 Hz | Viewer / Web / Headless | Yes |
| `g1-supermimic` | `UnitreeG1` | `motion_tracking` | `episodic` | `newton` | 50 Hz | Headless | No |
| `dexforce-h1-motion-rwm-dexuni`* | `DexforceH1` | `rl_bundle` | `episodic` | `newton` | 50 Hz | Headless | No |
| `anymal-c-newton-velocity`* | `ANYmalC` | `motion_profile` | `continuous` | `default` | 50 Hz | Viewer / Headless | Yes |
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

### Unitree G1 SuperMimic

Select `g1-supermimic` explicitly to track whole-body reference motions.
Running with `--robot UnitreeG1` alone still selects the Newton velocity policy.
SuperMimic uses a CUDA GPU and the Newton backend with MuJoCo Warp at 50 Hz.

Prepare the G1 motion library and robot once. Keep `EMBODICHAIN_DATA_ROOT`
set to the same directory for all commands. Skip the first command if that
directory already contains `LAFAN1G1/motion.npz` and the matching
`LAFAN1G1/robot/` assets. See the
[motion data guide](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking#prepare-the-motion-data)
for sources, notices and offline preparation.

```bash
embodichain run-example learning/motion_tracking/prepare_lafan1.py
embodichain playground prepare g1-supermimic

# Check the first five seconds of each clip.
embodichain playground run g1-supermimic --headless --offline --control-steps 250

# Evaluate the full library from the first frame of each reference.
embodichain playground run g1-supermimic --headless --offline --output outputs/g1-supermimic --json
```

Playground verifies the [published inference weights](https://huggingface.co/DexForceAI/embodichain_model/tree/91fc38ab46030238eeb8762d38b3f3aac618ae18/neural_dynamics/motion_tracking/g1/v1)
and notices in the policy cache. The registered deployment selects the
measured-position input used by this actor. The evaluator assigns one
environment to each of the 40 clips. Omit `--num-envs`,
`--episodes` and velocity commands. The evaluator supports headless runs only.

For a complete run, check `full_horizon`, `failures`, `metrics.complete` and
`metrics.coverage` in the evaluation file at `report_path`. The `clips` array
lists the number of steps, end reasons and tracking errors for each motion.
A capped run stops at `evaluation_limit` and does not measure full coverage.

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
The registered H1 deployment specifies the physics identity and torso XYZ
input required by this actor. The workflow accepts neither velocity commands
nor `--episodes`. Local training checkpoints carry their own deployment and
observation settings. Use the [motion tracking workflow](cli.md#motion-tracking-workflows)
to evaluate them.

## Export launch commands and first-run requirements

`embodichain playground list --json` includes a `playground` object on each
record. To inspect one policy without probing the cache, run
`embodichain playground info microduck-basketball --no-cache-check --json`.
The same object is available from
`embodichain.cli.playground_export.playground_launch(spec)`.

Schema version 1 reports `sdk_version`, `auto_prepare`, `extras` and
`requires_checkpoint`. Each entry in `launches` describes one supported
scenario and mode. Use its `run` command directly, or choose `offline` or
`cache` for a separate run. The ordered `prepare` commands populate the
default cache, including presentation assets for the selected viewer.
`downloads` and `dependencies` describe the expected resources and prerequisites
on a fresh machine. A required checkpoint path is a placeholder for a local
file. An empty launch list means standalone execution is unavailable.
For a source build, record the Git commit alongside the SDK version.

## Prepare Artifacts and Launch in Playground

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

### Run the carrying and MicroDuck scenes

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

## Compose Robots and Policies in Python

Applications can discover compatible policies, build a validated
`ComposedRobotPolicy` bundle, and step a unified `RobotPolicyController`:

```python
from embodichain.policy_registry import find_policies_for_robot
from embodichain.lab.policy import (
    PlaygroundRunOptions,
    compose_robot_policy,
)

# 1. Discover policies applicable to an integrated robot
candidates = find_policies_for_robot("UnitreeG1")

# 2. Compose robot configuration + policy specification + control timing
composed = compose_robot_policy("UnitreeG1", "g1-flat-ppo-newton")
print(composed.robot_cfg, composed.control_timing)

# 3. Prepare weights and launch either a Playground session or a controller
composed.prepare()
with composed.create_playground(
    PlaygroundRunOptions(headless=True, control_steps=100, command=(0.5, 0.0, 0.0))
) as session:
    result = session.run()
    print(result.to_dict())
```

To embed a policy inside your own `SimulationManager` loop without using a
Playground session, call `composed.attach(robot, sim=sim, device="cpu")` or
`attach_policy_to_robot(sim, robot, policy_id)` to obtain a bound and reset
`RobotPolicyController` (`reset`, `set_command`, `step`, `close`).

For policies with dedicated scenes, `composed.prepare_playground(options)`
resolves resources for the selected run. `composed.prepare()`
resolves policy artifacts. When attaching RP1 to an existing scene, supply
`reference_clip` and `reference_mjcf` in `policy_overrides`. This path uses
the model pair and the supplied resources without invoking the USD converter.

## Declarative YAML Composition

Standalone `RobotPolicyCfg` YAML files (`schema_version: 1`) capture a
reproducible robot + policy + runtime selection without altering strict Gym
task deployment configs:

```yaml
schema_version: 1
robot:
  class_type: UnitreeG1
  overrides:
    uid: g1_playground
policy:
  id: g1-flat-ppo-newton
  command: [0.5, 0.0, 0.0]
runtime:
  physics: newton
  viewer: true
  duration: 10.0
```

Launch from the CLI or Python:

```bash
embodichain playground run --config my_g1_playground.yaml
```

```python
from embodichain.lab.policy import compose_from_yaml

composed, cfg = compose_from_yaml("my_g1_playground.yaml")
```

A scenario can select a unique policy for a robot. Save the following as
`basketball.yaml` and run `embodichain playground run --config basketball.yaml`.
An explicit `policy.id` restricts the choice to that policy's scenarios.
For RP1, use `policy.id: rp1-partymimic-sparse5` with `policy.scenario: step-up`
or `walk`. Place scene-specific parameters such as `unloaded` under
`policy.overrides`.

```yaml
schema_version: 1
robot:
  class_type: MicroDuck
policy:
  scenario: basketball
runtime:
  headless: true
  seed: 101
```

## DexPilot MCP Integration

The DexPilot capability MCP server (`embodichain.mcp.capabilities`) reads from
the same `embodichain.policy_registry` catalog alongside directory capability
YAMLs:

* `list_capabilities(robot_id=..., variant=..., family=...)` lists both bundled
  capability YAMLs (such as `fr3_hand_pick_place`, `ur5_pgi_pick_place`, and
  `rp1_loaded_step_up`) and every session-attachable policy in
  `embodichain.policy_registry` (including official flat-velocity RL bundles via
  `FlatVelocityRLSessionAdapter` and ANYmal-C velocity locomotion).
* `prepare_capability(capability, device=...)` materializes weights into the
  shared policy cache and generates a ready-to-attach capability YAML in the
  server's data directory via `python -m embodichain.lab.policy._prepare_capability`.
* `execute_capability(...)` automatically adapts stepping to each capability's
  `execution_mode`: `episodic` skills step with `until="controllers_idle"`,
  while `continuous` locomotion policies step for a bounded `duration_s` /
  `steps` horizon (defaulting to `default_duration_s` or `5.0` seconds).

See {doc}`dexsim_session_controllers` for low-level `ControlHub` session
attachment details.

(register-robot-policy)=
## Register a Policy for a Robot

Binding a policy to an integrated robot is **declarative and one-way**: you do
not modify `RobotCfg` or `embodichain.robot_registry`. Registering a
`PolicySpec` whose `robot.robot_id` matches a canonical ID (or `variant_of`
alias) from `embodichain list-robot` automatically updates `list-robot`,
`playground list/info/prepare/run`, `find_policies_for_robot()`,
`compose_robot_policy()`, and DexPilot MCP discovery.

### Key Binding and Runtime Fields

| Field | Purpose |
|---|---|
| `robot.robot_id` | Target robot ID from `embodichain list-robot` (required). |
| `robot.variants` / `robot.default_variant` | Optional supported variant whitelist and default variant. Omit `variants` to match all variants. |
| `robot.control_parts` / `required_dof` / `required_joints` | Structural compatibility checks enforced by `check_robot_policy_compatibility()`. |
| `default_for_robot` | Marks the policy chosen automatically by `embodichain playground run --robot <ID>` and `compose_robot_policy("<ID>")`. |
| `runtime.physics_backends` / `default_physics_backend` | Allowed simulation backends (`default` and/or `newton`) and default selection. |
| `runtime.supports_session_attach` | When `true`, exposes the policy in DexPilot MCP `list_capabilities(robot_id=...)`. |
| `interface.execution_mode` | `continuous` (steps for a bounded horizon) or `episodic` (steps until `controllers_idle`). |
| `provider_path` / `provider_config` | Lazy `module:Class` path to a `PolicyProvider` and provider-specific configuration. |

### Four Ways to Register a Policy

1. **Official built-in policy (inside `embodichain-extensions`)** — Add a
   pure-metadata dictionary entry to `POLICY_SPECS` in
   `extensions/src/embodichain/extensions/models/policy/_catalog.py` (registered
   under `[project.entry-points."embodichain.policies"]` in
   `extensions/pyproject.toml`).

   ```{important}
   Catalog modules loaded via `embodichain.policies` must contain **pure
   metadata only**. Do not import `torch`, `onnxruntime`, `dexsim`, or
   `embodichain.lab` at module import time—cold-start discovery tests enforce
   zero runtime imports during `embodichain list-robot` and `list-policy`.
   ```

2. **Third-party Python package (Entry Point)** — Expose a mapping
   `dict[str, dict | PolicySpec]` via the `embodichain.policies` entry point:

   ```toml
   [project.entry-points."embodichain.policies"]
   acme = "acme_policies.catalog:POLICY_SPECS"
   ```

3. **Standalone Policy Manifest YAML (`schema_version: 1`)** — Use a manifest
   file to describe a local or private policy without installing a package
   (unlike `RobotPolicyCfg` above, which configures a single run against an
   already-registered policy). Relative paths inside `provider_config`
   (`run_dir`, `checkpoint`, `config`, `gym_config`, `spec`, `clip`, `models.*`,
   `resources.*`) are resolved relative to the manifest's parent directory:

   ```yaml
   schema_version: 1
   policy_id: my-g1-local-walk
   title: My Local G1 Flat Velocity (PPO / Newton)
   description: Local EmbodiChain PPO velocity checkpoint for Unitree G1.
   family: rl_bundle
   provider_path: embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider
   robot:
     robot_id: UnitreeG1
     control_parts: [locomotion]
     required_dof: 29
   runtime:
     physics_backends: [newton]
     default_physics_backend: newton
     physics_dt: 0.005
     sim_steps_per_control: 4
     supports_viewer: true
     supports_web: true
     supports_headless: true
     supports_session_attach: true
     scene_mode: task_env
     default_task_id: UnitreeG1FlatRL-v1
   interface:
     kind: velocity_command
     execution_mode: continuous
     roles:
       robot: articulation
     command_fields: [vx_mps, vy_mps, yaw_rate_radps]
     default_command: [0.3, 0.0, 0.0]
     keymap_support: true
     default_duration_s: 10.0
   artifacts:
     requires_prepare: false
   default_for_robot: false
   provider_config:
     run_dir: ./outputs/my_g1_run
     task_key: g1_flat
     env_id: UnitreeG1FlatRL-v1
   ```

   Pass the manifest directly to the CLI or register it in Python:

   ```bash
   embodichain playground info --manifest ./my_g1_policy.yaml
   embodichain playground run --manifest ./my_g1_policy.yaml --headless --control-steps 100
   ```

   ```python
   from embodichain.policy_registry import load_policy_manifest

   spec = load_policy_manifest("./my_g1_policy.yaml", register=True)
   ```

4. **Dynamic Python registration** — Register or remove specs at runtime in
   scripts or tests:

   ```python
   from embodichain.policy_registry import (
       register_policy_spec,
       unregister_policy_spec,
   )

   spec = register_policy_spec(raw_spec_dict_or_policy_spec, override=False)
   unregister_policy_spec(spec.policy_id)
   ```

### Reuse Built-in Providers vs. Write a Custom Provider

Most new policies can be registered **without writing a new provider class** by
reusing one of the two generic built-in providers:

* **`RLBundleProvider`**
  (`embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider`):
  Serves EmbodiChain RL training bundles (`run-manifest.json` + `checkpoint.pt`
  + `configs/{train,env}.yaml`) from Hugging Face (`pretrained_model_id`) or a
  local directory (`run_dir`). Set `task_key`, `env_id`, and optional
  `physics_config` (such as Newton solver constraint budgets) in
  `provider_config`. `RLBundleProvider` also implements `LocalRunResolver`, so
  local `train-rl` run directories work directly via
  `embodichain playground run --run <dir>` even without registration.
* **`MotionPolicyProvider`**
  (`embodichain.extensions.models.policy._providers.motion_policy:MotionPolicyProvider`):
  Data-driven provider for standalone motion checkpoints, TorchScript, ONNX, and custom
  `dexsim.kit.motion_policy` Python adapters (`setup` / `reset` / `infer` /
  `close`). Configure three blocks in `provider_config`:
  * `artifact_source.kind`: `"hf_hub"` (`repo_id`, `revision`, `subpath`,
    `files` with `file` and `sha256`), `"git_sparse"` (`url`, `revision`,
    `includes`, `verify`, `paths`), or `"none"` (local model supplied via
    `adapter_config.checkpoint` or CLI `--checkpoint`).
  * `session_backend`: `"simulation"` (uses `adapter_entrypoint` inside
    `SimulationPlaygroundSession`), `"motion_policy"` (renders
    `policy_spec_template` for `MotionPolicyPlaygroundSession`), or
    `"native_gym"` (pairs a standalone checkpoint with a packaged
    `train_config` to select the registered motion evaluation workflow).
  * Optional `adapter_config`, `required_resources`, and `session_capability`
    (`model_keys`, `config`) for DexPilot / `ControlHub` export.

  ```python
  # Minimal data-driven catalog entry using MotionPolicyProvider (HF Hub ONNX)
  "provider_path": (
      "embodichain.extensions.models.policy._providers.motion_policy:"
      "MotionPolicyProvider"
  ),
  "provider_config": {
      "session_backend": "simulation",
      "adapter_entrypoint": "my_pkg.adapters:MyRobotOnnxAdapter",
      "artifact_source": {
          "kind": "hf_hub",
          "repo_id": "my-org/my-models",
          "revision": "<pinned-commit-sha>",
          "subpath": "policies/my-robot-walk",
          "files": {
              "actor": {"file": "policy.onnx", "sha256": "<64-hex-sha256>"},
          },
      },
  },
  ```

* **Standalone scenarios** can implement `PlaygroundArtifactProvider` alongside
  `PolicyProvider`. The official providers in `embodichain.extensions.playground`
  share the existing policy registry and use `ScenePlaygroundSession` for
  bounded rollouts. Keep the physical setup in `scenarios/` and optional camera
  and lighting presets in `presentations/`. For example, MicroDuck declares the
  Motion Lab court as a `SceneFragment` before preparing its World. The ball
  stays in the physical scene even when the viewer is disabled.

* **Custom `PolicyProvider` (and optional `LocalRunResolver`)**: Implement
  `embodichain.lab.policy.PolicyProvider` only when introducing a new policy
  family or runtime backend:

  ```python
  from pathlib import Path
  from embodichain.lab.policy import (
      ArtifactStatus,
      ComposedRobotPolicy,
      PlaygroundRunOptions,
      PlaygroundSession,
      PreparedArtifacts,
      RobotPolicyController,
      SessionCapabilitySpec,
  )
  from embodichain.policy_registry import PolicySpec


  class MyCustomProvider:
      def check_dependencies(self, spec: PolicySpec) -> tuple[str, ...]:
          return ()

      def artifact_status(
          self, spec: PolicySpec, *, cache_dir: Path
      ) -> ArtifactStatus: ...

      def prepare(
          self,
          spec: PolicySpec,
          *,
          cache_dir: Path,
          revision: str | None = None,
          offline: bool = False,
      ) -> PreparedArtifacts: ...

      def build_session_capability(
          self,
          composed: ComposedRobotPolicy,
          *,
          artifacts: PreparedArtifacts,
          device: str = "cpu",
          output_dir: Path | None = None,
      ) -> SessionCapabilitySpec: ...

      def create_controller(
          self,
          composed: ComposedRobotPolicy,
          *,
          artifacts: PreparedArtifacts,
          device: str = "cpu",
          config_overrides=None,
      ) -> RobotPolicyController: ...

      def create_playground_session(
          self,
          composed: ComposedRobotPolicy,
          *,
          artifacts: PreparedArtifacts,
          options: PlaygroundRunOptions,
      ) -> PlaygroundSession: ...
  ```

  If your custom provider can also compose unregistered local training run
  directories for `embodichain playground run --run <dir>`, implement
  `LocalRunResolver.compose_local_run(...)` on the same provider class.

### Verify a Newly Registered Policy

```bash
# 1. Confirm robot-to-policy discovery without importing torch/sim
embodichain list-robot --with-policies

# 2. Inspect resolved binding, timing, dependencies, and cache status
embodichain playground info <policy_id>

# 3. Download/verify artifacts and run a headless smoke check
embodichain playground prepare <policy_id>
embodichain playground run <policy_id> --headless --control-steps 50 --json
```

For repository contributions to `_catalog.py`, also run
`pytest tests/cli/test_list_robot.py tests/test_policy_registry.py` to verify
catalog schema validation and cold-start import isolation.

See {doc}`/api_reference/policy_composition` for the complete Python API.
