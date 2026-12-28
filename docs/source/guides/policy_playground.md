(policy-playground)=
# Compose & Register Playground Policies

EmbodiChain pairs integrated robots from {doc}`robot_catalog` with runnable
policies through a lightweight metadata catalog (`embodichain.policy_registry`),
a reusable composition & controller runtime (`embodichain.lab.policy`), a
unified CLI (`embodichain playground`), and automatic discovery in DexPilot MCP.

To discover official built-in robot–policy pairs, reusable scenes, and demo
presets, inspect launch requirements, and launch from the CLI, start with
{doc}`/features/policy_playground`. Use this guide to understand the Core SDK
vs Extensions architecture, compose policies or scenes in Python or YAML,
connect them to DexPilot MCP, or register new policies, scenes, demos, and
providers.

## Architecture: Core SDK vs Official Extensions

Playground and reusable scenes follow the same two-package split used across
EmbodiChain: the core **`embodichain`** SDK owns lightweight metadata catalogs,
protocols, bridges, host sessions, and CLI dispatch, while the optional
**`embodichain-extensions`** package (or any third-party package) plugs in
concrete catalogs, scene prefabs, policy adapters, and demo presets through
standard Python entry points.

```mermaid
flowchart LR
    subgraph Core["Core SDK (embodichain)"]
        reg["Pure-metadata registries<br/>robot / policy / scene / demo_registry"]
        scene_core["Policy-free scene contracts & bridges<br/>lab.sim.scene.{provider,providers,gym_adapter,expansion_bridge}"]
        policy_host["Playground & policy host runtime<br/>lab.policy.{composition,controller,playground,scene_session}"]
        cli["Unified CLI & launch export<br/>cli/{main,playground,playground_export}.py"]
        gym_exp["Gym, Expansion Engine & GenSim hosts"]
    end

    subgraph Ext["Official Extensions (embodichain-extensions)"]
        ext_robots["extensions.robots<br/>EP: embodichain.robots"]
        ext_policies["extensions.models.policy<br/>EP: embodichain.policies"]
        ext_scenes["extensions.scenes<br/>EP: embodichain.scenes"]
        ext_pg["extensions.playground<br/>EP: embodichain.playground_demos"]
    end

    ext_robots -. "entry point" .-> reg
    ext_policies -. "entry point" .-> reg
    ext_scenes -. "entry point" .-> reg
    ext_pg -. "entry point" .-> reg

    ext_scenes --> scene_core
    ext_policies --> policy_host
    ext_pg --> policy_host
    cli --> reg
    cli --> policy_host
    policy_host --> reg
    policy_host --> scene_core
    gym_exp --> scene_core
    gym_exp --> reg
```

### Ownership and Dependency Boundaries

| Concern | Core SDK (`embodichain`) | Official Extensions (`embodichain-extensions`) | Entry Point |
| --- | --- | --- | --- |
| Robot catalog & presets | `embodichain/robot_registry.py`, `lab/sim/objects/robot.py`, `lab/sim/robots/dual_arm.py` | `extensions/robots/` (`_catalog.py`, vendor/model presets) | `embodichain.robots` |
| Policy catalog & providers | `embodichain/policy_registry.py`, `lab/policy/{composition,controller,playground}.py` | `extensions/models/policy/` (`_catalog.py`, `RLBundleProvider`, `MotionPolicyProvider`, adapters) | `embodichain.policies` |
| Reusable scenes & prefabs | `embodichain/scene_registry.py`, `lab/sim/scene/{provider,providers,gym_adapter,expansion_bridge}.py` | `extensions/scenes/` (`_catalog.py`, `prefabs/`, `household/`, `assembly/`, `locomotion/`, `_usd_rooms.py`) | `embodichain.scenes` |
| Playground sessions & demos | `embodichain/demo_registry.py`, `lab/policy/scene_session.py`, `cli/playground*.py` | `extensions/playground/` (`_demos.py`, standalone scenario providers, `scenarios/`, `presentations/`) | `embodichain.playground_demos` |

Three architectural invariants keep this boundary enforceable and testable:

1. **Zero-runtime-import cold discovery**: Entry-point catalog modules
   (`_catalog.py`, `_demos.py`) contain pure metadata only—never import
   `torch`, `dexsim`, `onnxruntime`, `open3d`, `embodichain.lab`, or
   `embodichain.data` at import time. Cold CLI commands (`list-robot`,
   `list-policy`, `list-scene`, `playground {list,scene list,demo list}`) stay
   fast and simulator-free.
2. **Policy-free scenes (`extensions.scenes` isolation)**: `SceneProvider` and
   all Gym / Expansion / GenSim scene adapters live in
   `embodichain.lab.sim.scene`, not `embodichain.lab.policy`. Accordingly,
   `embodichain.extensions.scenes` must **never** import `embodichain.lab.policy`,
   `embodichain.extensions.playground`, or `embodichain.extensions.tasks`. This
   guarantees that Gym tasks, Expansion Engine jobs, and GenSim workflows can
   consume any registered scene without pulling in Playground or policy code.
3. **Single Playground host runtime**: `embodichain.lab.policy` owns both
   robot-policy sessions (`ScenePlaygroundSession`, `SimulationPlaygroundSession`,
   `MotionPolicyPlaygroundSession`) and direct scene sessions
   (`DirectSceneSession`, `validate_scene_spec`, `run_scene_playground`,
   `run_demo_playground`), reusing `embodichain.lab.sim.scene` and
   `embodichain.lab.scripts._scene_preview` rather than duplicating a parallel
   `lab/playground` runtime.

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

See {doc}`DexSim Runtime <dexsim_session_controllers>` to attach a controller
to an existing session through `ControlHub`.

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

## Reusable Scenes and Demo Presets in Python

Discover, check compatibility, validate, and step reusable scenes directly
through `embodichain.scene_registry`, `embodichain.demo_registry`, and
`embodichain.lab.policy` without creating a parallel simulator runtime:

```python
from embodichain.scene_registry import check_scene_compatibility, list_scene_specs
from embodichain.lab.policy import (
    DirectSceneSession,
    SceneRunOptions,
    validate_scene_spec,
)

# 1. Pure-metadata discovery and compatibility filtering
interactive_scenes = list_scene_specs(interactive=True)
compat = check_scene_compatibility(
    "kitchen-appliance-workcell",
    physics_backend="newton",
    require_physical=True,
    require_articulated=True,
)
assert compat.compatible

# 2. Static + live physics/reset validation
report = validate_scene_spec(
    "kitchen-appliance-workcell",
    offline=True,
    runtime=True,
    options=SceneRunOptions(headless=True, steps=40, check_reset=True),
)
assert report.passed

# 3. Direct interactive or headless scene session
with DirectSceneSession(
    "tabletop-four-bases",
    options=SceneRunOptions(headless=True, simulate=True, steps=40, seed=11),
) as session:
    result = session.run()
    print(result.to_dict())
```

Curated demo presets validate referenced scenes, policies, and physical
assumptions before creating a World:

```python
from embodichain.demo_registry import validate_demo_preset
from embodichain.lab.policy import SceneRunOptions, run_demo_playground

check = validate_demo_preset(
    "rp1-carry-step",
    scene_overrides={"platform_height_m": 0.60},
)
assert not check.valid  # Fails closed when tracked physical assumptions change

result = run_demo_playground(
    "kitchen-workcell-preview",
    scene_options=SceneRunOptions(headless=True, offline=True),
)
```

### Consume Reusable Scenes in Gym, Expansion Engine, and GenSim

Because `SceneProvider` and its optional capability protocols
(`ProceduralSceneProvider`, `ExpandableSceneProvider`,
`GenSimEditableSceneProvider`) live in policy-free
`embodichain.lab.sim.scene.provider`, Gym environments, Expansion Engine hosts,
and GenSim pipelines consume any registered scene directly without importing
`embodichain.lab.policy` or `embodichain.extensions.playground`:

1. **Direct Gym deployment (`scene.id` + `embodiment.anchor`)** — Reference any
   registered physical scene inside a runnable Gym YAML while preserving the
   file-owned `physics` backend and merging task-specific objects by UID:

   ```yaml
   physics: newton
   scene:
     id: industrial-assembly-workbench
     params:
       hole_shape: hex
       clearance_mm: 1.5
     seed: 7
     include_presentation: false
     exclude_uids: [sleeve_1]
   embodiment:
     component: embodichain/extensions/tasks/configs/components/embodiments/franka_panda.yaml
     anchor: robot_mount_front
   ```

2. **Expansion Engine bridge (`prepare_scene_expansion`)** — Convert any
   scene's declared `expansion_presets` into a ready `FixedSceneCandidateSource`
   for `SimulationSceneExpansionHost` or `ExpansionEngine`:

   ```python
   from embodichain.lab.sim.scene import prepare_scene_expansion

   bundle = prepare_scene_expansion(
       "industrial-assembly-workbench",
       preset_id="parts_tray_randomization",
       seed=7,
       candidate_count=16,
   )
   source = bundle.candidate_source
   ```

3. **Bidirectional GenSim bridge (`export-gensim` & `load_gensim_scene_spec`)** —
   Export any `GenSimEditableSceneProvider` scene into portable
   `scene_export/` (`scene_config.json`, `scene_graph.json`, editable Y-up
   GLBs), or wrap any local GenSim export/USD/ZIP directly as a `SceneSpec` via
   `embodichain.lab.sim.scene.load_gensim_scene_spec(path)` or
   `embodichain playground run --gensim <path>`.

### Register a Scene or Demo Preset

1. **Official or third-party entry points**: Expose pure-metadata mappings via
   `embodichain.scenes` (`dict[str, dict | SceneSpec]`) and
   `embodichain.playground_demos` (`dict[str, dict | DemoPresetSpec]`).
   Catalog modules must stay free of `torch`, `dexsim`, `open3d`,
   `embodichain.data`, and `embodichain.lab` imports at import time.
2. **Standalone YAML manifests (`schema_version: 1`)**: Pass
   `--manifest ./my_scene.yaml` to `embodichain playground scene {info,prepare,validate,export-gensim}`,
   or load them in Python via `load_scene_manifest()` and `load_demo_manifest()`.
3. **Custom `SceneProvider`**: Implement `embodichain.lab.sim.scene.SceneProvider`
   (`artifact_status`, `prepare`, `build_scene`) returning a `SceneBuildResult`
   (`usd_cfg`, `fragment`, `presentation_fragment`, `recipe`, `terrain_data`,
   `lights`, `camera_eye_target`, `regions`, `fingerprint`), and optionally
   implement `ProceduralSceneProvider`, `ExpandableSceneProvider`, and
   `GenSimEditableSceneProvider`. Optional visual shells belong in
   `presentation_fragment` so headless physics skips them cleanly.

See {doc}`/api_reference/policy_composition` and
{doc}`/api_reference/embodichain/embodichain.lab.sim.scene` for the complete
Python API.
