# Robot System

Generic configuration/runtime belongs to `lab/sim`; concrete presets, asset
identity and calibrated defaults belong to `embodichain.extensions.robots`.

## Find the owner

| Change or question | Start here |
|---|---|
| Runtime control parts, FK/IK adaptation, joint ordering | `embodichain/lab/sim/objects/robot.py` → `Robot` |
| Encoder-only URDF gravity feedforward | `embodichain/compute/kinematics/gravity.py` → `URDFGravityCompensation` |
| XML-only asset assembly and frozen-joint provenance | `embodichain/data/robot_asset.py` → [asset geometry](../data-assets/data-assets.md#robot-asset-geometry) |
| Pure parallel-jaw defaults, mounted/existing bindings and standalone hand configs | `embodichain/robot_registry.py` → `resolve_gripper_defaults`; `embodichain/lab/gym/utils/_gripper_composition.py`; `embodichain/lab/sim/cfg/gripper.py` |
| Explicit hand geometry capture and lazy paired grasp ownership | `embodichain/lab/sim/utility/grasp_geometry.py` |
| Config decoding, construction hooks, backend alternatives | `embodichain/lab/sim/cfg/robot.py` → `RobotCfg`, `RobotPresetCfg` |
| Available robot configs and variants | `extensions/src/embodichain/extensions/robots/_catalog.py`; `extensions/src/embodichain/extensions/robots/__init__.py` owns lazy exports |
| CobotMagic PiPER J6 variants and shared simulation/IK position limits | `extensions/src/embodichain/extensions/robots/agilex/cobotmagic/cfg.py` → [arm variant configuration](../../../docs/source/resources/robot/agilex/cobotmagic.md) |
| YAM dual-arm defaults and source-aligned FK/IK | `extensions/src/embodichain/extensions/robots/i2rt/yam/cfg.py` → [model and asset usage](../../../docs/source/resources/robot/i2rt/yam.md) |
| JSON-backed locomotion assets, standing poses, drives and reference frames | `extensions/src/embodichain/extensions/robots/locomotion_profiles.py` reads each vendor/model's `profile.json`; model packages own `cfg.py` and `assets.py` |
| RoboParty RPO, RP1 variants and standalone RP Hand | `extensions/src/embodichain/extensions/robots/roboparty/` owns source archives and URDF-backed joint defaults |
| X-Humanoid Tianyi 2.0 Pro and Tiangong 3.0 V3 | `extensions/src/embodichain/extensions/robots/x_humanoid/` owns model defaults and [published PBR robot archives](../../../docs/source/resources/robot/x_humanoid/tiangong3.md) |
| Shared Gym/CLI/dual-arm selection | `embodichain/robot_registry.py` → `list_robot_cfgs`, `resolve_robot_cfg` |
| Lightweight policy discovery & robot compatibility | `embodichain/policy_registry.py` → `list_policy_specs`, `find_policies_for_robot`, `check_robot_policy_compatibility`; official catalog in `extensions/src/embodichain/extensions/models/policy/_catalog.py` (`embodichain.policies` entry point) |
| Lightweight reusable scene & demo preset discovery | `embodichain/scene_registry.py` (`SceneSpec`, `embodichain.scenes` entry point), `embodichain/demo_registry.py` (`DemoPresetSpec`, `embodichain.playground_demos` entry point); official catalogs in `extensions/src/embodichain/extensions/scenes/_catalog.py` and `extensions/src/embodichain/extensions/playground/_demos.py` |
| Robot-policy composition, scene/demo sessions, controller facade & Playground | `embodichain/lab/policy/` → `compose_robot_policy`, `RobotPolicyController`, `RobotPolicyCfg`, `run_playground`, `DirectSceneSession`, `validate_scene_spec`, `run_scene_playground`, `run_demo_playground`; CLI in `embodichain/cli/playground.py` (`embodichain playground`, `embodichain list-policy`, `embodichain list-scene`) |
| Shared DexSim session adapter & generic policy providers | `extensions/src/embodichain/extensions/models/policy/flat_velocity_rl.py` (`FlatVelocityRLSessionAdapter`); generic runtime providers in `_providers/{motion_policy,rl_bundle}.py` |
| Robot listing CLI (with policy counts & `--with-policies`) | `embodichain/cli/list_robot.py` → `embodichain list-robot` |
| Generic robot preview and standalone RobotCfg files | `embodichain/lab/scripts/preview_robot.py` → `embodichain preview-robot` |
| Bare Franka arm selection and explicit tool assembly | `extensions/src/embodichain/extensions/robots/franka/cfg.py`, `panda.py` → [catalog contracts](catalogs.md) |
| DexForce H1 motion contacts and G1 retargeting | `extensions/src/embodichain/extensions/robots/dexforce/h1/` → `motion.py` and `retargeting.yaml` → `embodichain/lab/sim/motion/solvers/retargeting/solver.py` → [reference conversion](../../../docs/source/resources/robot/dexforce/h1.md) |
| G1, H1 and RP1 tracking collisions | `extensions/src/embodichain/extensions/robots/motion.py` → `MotionProfile.collision_asset` adds optional foot pads. DexSim imports URDF collision shapes. Tracking preserves explicit `link_attrs`. |
| W1 variants and serialization | `extensions/src/embodichain/extensions/robots/dexforce/w1/` → `cfg.py`, `specs.py`, `hand_specs.py` |
| Independent Revo1 hand or shared hand asset names | `extensions/src/embodichain/extensions/robots/brainco/revo1/` → `cfg.py`, `_specs.py` |
| AgiBot G1 preset and pinned GenieSim USD | `extensions/src/embodichain/extensions/robots/agibot/g1/` → `cfg.py`, `assets.py` |
| Composed robot frames and joint-name mapping | `embodichain/lab/sim/robots/dual_arm.py` |
| Shared articulation state and drive properties | `embodichain/lab/sim/objects/articulation.py`, `embodichain/lab/sim/cfg/articulation.py` |

## MCP discovery and live robot state

`embodichain mcp --catalog` serves the installed robot presets and packaged
task deployments without starting a World. It uses the same discovery sources
as the CLI. Add `--session ID` to expose the selected World's manifest and
robot state on the same stdio connection. Catalog result schemas carry
`schema_version`; capability listings reflect the protocol registrations for
that connection. The live manifest reads lifecycle status from the existing
DexSim host. See the [MCP catalog example](../../../examples/mcp/README.md).

Install the same EmbodiChain version in the DexSim host and the stdio server
environment, with the `mcp` extra on the server. Use `embodichain mcp --session ID`
and optionally `--session-directory DIR` for a custom discovery directory.
`embodichain_get_robot_state` takes a finalized scene articulation path,
registered robot config ID, optional variant and configured control part.
For a bare UR5, use `robot_cfg=URRobot`, `variant=ur5` and `control_part=arm`.
The CLI delegates session ownership to `embodichain/mcp/server.py`.
Robot tools in `embodichain/mcp/tools/robot.py` use the shared measurement type
in `embodichain/lab/observations/joints.py`. The host adapter in
`embodichain/lab/sim/dexsim_session/robot_state.py` resolves current DOF spans
on each read and reports measured positions and velocities with aligned joint names and units, scene topology
revision and available simulation clock. Disconnecting leaves the World running.
`embodichain_solve_ik` uses `dexsim_session/ik.py` to select the same
control-part joints, invoke native Arena-frame IK, and select the flattened
solution by DOF offset. `mcp/capabilities.py` owns cancellable policy steps
and optional motion reports separately from the read-only server. Each
host request uses the Session timeout and retains completed steps on cancellation.

The same package supplies DexSim `ControlHub` controllers for one session robot
each: `policies.py` attaches a registered Motion Profile's Spec, `skills.py`
(`AtomicSkillAdapter`) plans move, PickUp and Place Atomic Skills per command and
plays them on the control grid (objects are session rigid bodies observed by
path; grasps are fixed object-relative or explicit, not mesh-sampled), and `act.py` (`ACTAdapter`) runs a native ACT directory on a
session camera posed like an EmbodiChain `Camera` sensor. Session robots bind
through `Articulation.bind_existing` (no spawn configuration applied) and reach
planners through `MotionGenerator(robot=...)`, which sets
`base_planner.planner_robot` for planner construction; Warp is initialized
explicitly because no SimulationManager exists. No adapter is registered with
DexSim (`pyproject.toml` declares no `dexsim.policy_adapters` or Motion Profile
entry points): `capabilities.py` loads a project's capability YAML (adapter
`module:Class` or Policy Spec file, roles, timing, models/resources, config,
named commands) and expands it into `ControlHub.attach` / `command`, binding
`$role` strings to Scene paths, resolving a `place` `support` into the held
object's target pose and packing `fields` commands. Examples live in
`examples/sim/dexsim_session/`. Motion Profiles reach YAMLs as exported Spec
files (`examples/learning/policy_evaluation/export_spec.py`); the ANYmal-C
adapter lives in `extensions/models/policy/anymal_c.py`. Guide:
`docs/source/guides/dexsim_session_controllers.md`; tests:
`tests/lab/test_dexsim_session_{capabilities,policies,skills,act,rp1}.py`.

`rp1.py` (`RP1ClipAdapter`) follows a sparse5 reference clip exported by
`examples/learning/partymimic/export_clip.py`. The example and Playground
share `extensions/src/embodichain/extensions/playground/scenarios/partymimic/_reference.py`.
Only mirroring (`_partymimic_mirror.py`) and windowing
run in the adapter. See `examples/learning/partymimic/README.md`.

## Robot-policy composition, Playground, and DexPilot MCP discovery

`embodichain/policy_registry.py` mirrors `robot_registry.py`: pure-metadata
`PolicySpec` records come from `embodichain.policies` entry points (official
built-ins in `extensions/src/embodichain/extensions/models/policy/_catalog.py`),
local `schema_version: 1` YAML/JSON manifests (`load_policy_manifest`), or
runtime `register_policy_spec()` without importing PyTorch, ONNX Runtime,
DexSim, or `embodichain.lab`. Binding is declarative and one-way via
`robot.robot_id` (`RobotCfg` and `robot_registry` are untouched); catalog
modules must keep zero runtime imports so cold listing tests pass. Most new
policies reuse the two generic extension providers without adding new provider
classes: `RLBundleProvider` (pretrained or local `run_dir` RL bundles, also
implementing `LocalRunResolver` for `--run`) and data-driven
`MotionPolicyProvider` (`artifact_source.kind`: `hf_hub`/`git_sparse`/`none`,
`session_backend`: `simulation`/`motion_policy`/`native_gym`). `embodichain list-robot`
joins `robot_policy_index()` at zero runtime cost to render the `Policies`
column and support `--with-policies`.

`embodichain/lab/policy/` turns validated `(RobotCfg, PolicySpec)` pairs into
executable sessions or embedded controllers: `compose_robot_policy` resolves
variants and `ControlTiming`, `PolicyProvider` owns lazy artifact caching
(`EMBODICHAIN_POLICY_CACHE` / `~/.cache/embodichain/policies`) and session
capability export, `RobotPolicyController` provides a uniform application step
interface, `RobotPolicyCfg` loads standalone declarative YAML compositions
without altering strict Gym task configs, and `run_playground` backs
`embodichain playground {list,info,prepare,run}` (`embodichain list-policy` is
the `list` alias). Both `list --json` and `info --json` use the metadata-only
`embodichain/cli/playground_export.py` for mode-specific commands and first-use
resources. Declare provider requirements in `provider_config.playground_setup`.
Keep downloads separate from installed extras, local inputs and cache readiness.

Distinguish `velocity_command` from `reference_clip`.
The flat velocity adapter supports single-robot command rollouts and session
attachment. G1 SuperMimic and 28-joint RP1 XMimic v2 use standalone inference
checkpoints and their packaged recipes through `MotionPolicyProvider`
(`native_gym`). RP1 keeps PartyMimic as the default for carrying scenarios.
DexForce H1 uses a run manifest through `RLBundleProvider`. All three
reference policies use the native headless
motion workflow with per-clip step caps, a separate prepared motion library
and per-clip metrics. For published reference policies, `motion_inference`
in the policy catalog declares the observation mode and any required physics
digest. Explicit checkpoint overrides use their own saved deployment.

For finite scenarios, `ScenePlaygroundSession` in
`embodichain/lab/policy/playground.py` bounds one rollout and writes the
standard report. Robot-only launches select a unique actor by scenario.
The catalog reads the MicroDuck release manifest without loading providers,
simulation or renderers. Standalone launch and DexPilot attachment have
independent capability flags. The optional `PlaygroundArtifactProvider`
resolves run-specific assets so attaching an RP1 controller to a prepared
scene needs only its model pair and caller-supplied clip and MJCF.

`extensions/src/embodichain/extensions/playground/` owns `providers.py`,
`_demos.py` (pure-metadata curated presets registered via
`embodichain.playground_demos`), the example and CLI rollouts under
`scenarios/`, and optional cameras, lights and Motion Lab assets under
`presentations/`. `extensions/src/embodichain/extensions/scenes/` owns the
pure-metadata official scene catalog (`_catalog.py`, registered via
`embodichain.scenes`), shared prefabs (`prefabs/`), and domain scene providers
(`household/`, `assembly/`, `locomotion/`, `_usd_rooms.py`, with a
compatibility `_providers.py` shim) implementing the policy-free
`embodichain.lab.sim.scene.provider` protocols without importing
`lab.policy`, `extensions.playground`, or `extensions.tasks`.
`embodichain/lab/policy/scene_session.py` owns host-side `DirectSceneSession`,
static/contract/multi-env `validate_scene_spec`, `run_scene_playground`, and
`run_demo_playground` without introducing a parallel playground runtime.
Scenes declare Z-up metres, named anchors, semantic regions, typed parameters,
expansion presets, presentation packs, explicit entities/joints/control hints,
and five independent capability-evidence axes (`rendering`,
`physical_stepping`, `robot_interaction`, `task_execution`, `rl_readiness`);
optional presentation packs skip headless runs. Demo presets fail closed before
World creation when tracked physical assumptions are invalidated by overrides. The host owns the
World. Keep the RP1 USD intact for cross-tree wrist welds. MicroDuck
imports its native motor model and declares the static court through
`lab.sim.scene.SceneFragment` before preparation. Headless runs skip
the presentation. Desktop views share `embodichain/lab/visualization/_camera_viewer.py`.

`embodichain/mcp/capabilities.py` reads both explicit capability YAMLs and
session-attachable policies from `embodichain.policy_registry`. `prepare_capability`
materializes registry policies via `python -m embodichain.lab.policy._prepare_capability`
into `--data-directory`, and `execute_capability` dispatches `episodic`
capabilities with `until="controllers_idle"` versus `continuous` policies over a
finite `duration_s` / `steps` horizon. `FlatVelocityRLSessionAdapter` enables
official flat-velocity RL checkpoints (`g1_flat`, `go1_flat`, `go2_flat`,
`h1_2_flat`, `anymal_c_flat`, `microduck_flat`) to run directly inside DexSim
`ControlHub` sessions without constructing an `EmbodiedEnv`. Guide:
`docs/source/guides/policy_playground.md`.

## Configuration resolution

The lightweight catalog is the selection boundary for Gym, preview, workspace
and dual-arm construction. It imports only the selected preset; see
[catalog contracts](catalogs.md) for IDs, variants, pure hand descriptions and
locomotion profiles. Display classification does not grant runtime capabilities.

`AgibotG1` selects the GenieSim G1_120s USD with enabled gripper, wrist camera
mount and arm colliders and body and shoulder geometry from the official G1
OmniPicker variant. The source gripper drivers and disabled self-collision are preserved.
The [USD import contract](../simulation-system/simulation-system.md#ownership)
owns closed-loop constraints and backend support. Robot preview resolves local
`source.file_path` USD and sensor URDF paths relative to the config file before
World creation; inline sensor definitions and data IDs stay unchanged.

Preset `_build_defaults()` assembles model defaults; base `RobotCfg.from_dict()`
and `merge_robot_cfg` apply overrides. Do not route the base decoder back into
the subclass build/merge sequence. Configuration construction may leave MISSING
fields; validate the completed config. Model URDFs and PK chains must agree in
joint order and selected control parts. Rizon composition updates inherited solver
paths to the assembled robot; explicit calibrated solver URDFs remain authoritative
for both IK and the configured serial chain.

Serialization must preserve components and avoid applying derived transforms
twice. W1 serializes raw offsets and restores revision-owned transforms on
loading; body and hand revisions are independent. Dual-arm chains resolve their
own source URDF root/end, translate assembled names back to source names and
reject opposite-arm/unknown frames. Mount transforms belong to assembly.
Model-specific constraints are in [catalog calibration](catalogs.md#model-specific-calibration).
Dual-arm composition maps base `mimic_compliance` entries to each side's
assembled master-joint names, including explicitly bound hands.

## Joint and solver boundaries

The pure gravity model accepts URDF XML, root-frame gravity and batched encoder
coordinates in its declared joint order. It owns cached kinematics/mass/COM
values and returns detached holding torques without reading simulator state.
Runtime adapters resolve robot/control-part order and rotate gravity into the
configured root frame; they do not belong in compute.


Control-part keys are explicit configuration, not inferred hand capabilities.
Official conventions live in AGENTS; custom keys and asset-defined link/joint
names remain valid. Pattern expansion for Spawn-bound robots resolves against
final batch qpos ordering. Initial positions can declare their exact joint order
through `init_qpos_joint_names`. Binding and Newton initializer seeds remap
those positions along with the mimic relations to the state-buffer order.
Select independent joints explicitly for control groups.

Action terms remove mimic followers and cannot overlap another term's joint
and command type. A scalar parallel-gripper policy input still maps to the
complete independent-joint command. Solver dictionaries bind named parts and may
omit parts; `Robot.init_solver()` fills joint names and effective limits.
Typed solver configs or dictionaries with `class_type` replace defaults and
need complete root/end/TCP settings; other partial dictionaries update the
selected default. Typed inputs are copied.

Robot owns arena/root conversion and rigid inverses; solvers consume chain-root
poses. Native state acquisition retains its backend synchronization boundary.
[IK contracts](../ik-solvers/ik-solvers.md) own candidate shapes and continuous
capabilities; [simulation](../simulation-system/simulation-system.md) owns pose,
actuator and backend conventions. Effective velocity limits preserve authored
asset caps unless explicitly overridden; acceleration and fallback policies are
[motion-owned](../motion-planning/planner-details.md).

## Sampled hand geometry

`utility/grasp_geometry.py` adapts Robot state to explicit numerical GraspKit
inputs. `RobotHandGeometryCfg` selects motion/hand parts, root/pad links,
commands and sample bounds. Commands cover moving subtree joints, including
followers, in resolved order. Hand root and solver end must connect through
fixed joints; TCP stays fixed during hand actuation. An opposite-arm TCP is not
a hand reference. Calibration comes from model descriptions and explicit binding.

Catalog parallel-jaw presets can provide native joint commands before grasp
calibration. Those descriptions leave both opening bounds and the contact frame
unset and declare no grasp generators. A grasp-generator declaration requires
complete contact geometry. The `ur10_dh_pgc_140_50_m` embodiment opts into
that geometry with `variant: antipodal` on `DH_PGC_140_50_M`. The unqualified
catalog entry keeps its joint-space defaults.

For independent physical trials, selected presets expose `standalone_gripper()`
with the measured pad frame and no assembly-specific initial joint order.
For embedded subtrees such as SO101, V100 and Tianji, pass the prepared
configuration to `GraspValidator`.
Loading by name consumes the static hand description and skips model-owned
contact overrides. Pass the validator’s `physics` value to the long-finger
`DHPGC14050MCfg.standalone_gripper` to select its closing force.
See the [standalone hand examples](../../../docs/source/guides/parallel_jaw_grippers.md#standalone-hands-for-graspvalidator).

In `utility/gripper_geometry.py`, `GripperOpeningCalibration.from_gripper` loads
the inverse gap table for a catalog hand or configuration. A miss prepares
the hand in a separate process so DexSim leaves the caller's renderer unchanged.
For an existing robot use `calibrate_gripper_opening(hand, cfg)`. The file cache
in `utility/_gripper_cache.py` checks live travel, including implicit mimic
followers, before reusing a table across targets. After changing runtime limits,
request calibration again. Width and preload are query inputs. Calibration measures the
opposing pad collision surfaces in the contact frame along the synchronized
stroke. The open-to-grasp direction defines closure even when a revolute
joint or mimic changes sign. The measured open gap determines preload.
For a single rotating pad opposite a stationary pad, FK determines the hinge
axis. Calibration uses the jaw bisector and treats zero native angle as neutral.
`contact_offsets` centers the grasp with a taper allowance for a width-deep
part. `tcp_offsets` expresses that right multiplier at the configured TCP.
Both use the unloaded width independently of preload.
See [physical validation](../motion-planning/motion-planning.md).

Named FK uses the first measured reference row without changing robot state.
Native capture may reuse the private sampler with same-observation state while
preserving its original link order and arithmetic. URDF and native sample
budgets remain caller-selected. `ordered_pad_line_world` reads the two declared
live pads without sampled FK; declaration order differs from surface TCP-X order.

GraspKit receives sampled geometry and queries without importing hardware Cfgs
or looking up models. Configured hand services use the existing
[Task Program integration](../task-programs/configuration.md).
`RobotCoordinatedGraspProvider` captures lazily on its first paired query and
stays with that Robot while model, calibration and commands are unchanged.
Single-arm calls do not trigger capture. `clear_cache()` releases query state
without recapturing; rebuilding after calibration changes remains necessary.

## Physics and motion integration

`RobotCfg.sensors` declares robot-local runtime cameras; standalone
`enable_sensor` and Gym acquisition control initialization. `URDFCfg.sensors`
assembles physical sensor assets separately. Independent cameras remain
embodiment/deployment-owned. Frame qualification and rebuild behavior belong to
[sensors](../sensor-system/sensor-system.md).

Portable intent uses ordinary `RobotCfg`. `RobotPresetCfg` supplies complete
backend/solver alternatives; manager construction selects one deep-copied
alternative, falling back to `default`, without merging alternatives. Gym uses
the same selection boundary. Runtime physics ownership stays with Spawn.

Motion imports and workspace exports remain lazy. Workspace caches load on
first access or attach explicitly on the Robot device; see
[workspace ownership](../robot-workspace/robot-workspace.md).

## Focused validation

| Boundary | Coverage |
|---|---|
| Catalog metadata, pure lookup and packaging | `tests/test_robot_registry.py`, `tests/test_robot_package.py`, `tests/cli/test_list_robot.py` |
| Policy, scene & demo catalogs, sessions, adapters, Playground CLI & MCP capabilities | `tests/test_policy_registry.py`, `tests/test_scene_registry.py`, `tests/test_demo_registry.py`, `tests/lab/policy/`, `tests/cli/test_playground_cli.py`, `tests/mcp/test_capabilities.py` |
| Config/serialization and model defaults | `tests/sim/objects/test_robot_cfg.py`, `tests/sim/robots/` |
| Composition, runtime and Spawn ordering | `tests/sim/objects/test_dual_arm.py`, `test_robot.py`, `tests/sim/spawn/test_create_robot_integration.py` |
| Hand geometry and provider lifetime | `tests/sim/utility/test_grasp_geometry.py` |
| Preview and lazy motion imports | `tests/lab/scripts/test_preview_robot.py`, `tests/sim/motion/test_motion_imports.py` |

Diagnose drive/mimic failures at descriptor lowering and binding before adding
model-specific post-bind fixes. A hand control part need not have an IK solver.

`FlexivRizon4SCfg` remains the bare seven-joint arm. Application embodiments
attach tools with `urdf_cfg.components` and own the mount, solver TCP, EEF
control parts, hand drives and contact overrides. The preset assembles those
ordinary component overrides into the same source for simulation and FK; it
contains no hand selection or assembly-task metadata. The canonical example is
`configs/components/embodiments/flexiv_rizon4s_robotiq2f85.yaml` under the tasks
extension. Assembly grasp assumptions and exact-dynamics qualification gates
belong to the physical task environment. Historical reference conversion is
owned by [assembly asset preparation](../assembly-assets/assembly-assets.md), not a robot type.
