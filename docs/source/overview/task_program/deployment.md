(task-program-deployment)=

# Configure and verify a deployment

A runnable Task Program deployment selects the program, semantic integration,
physical environment, embodiment, and execution policy for one Gym ID. Follow
{doc}`quickstart` to replace the program in an existing deployment. Use
{doc}`/tutorial/task_program` for a worked integration from the physical scene
through execution.

## Select a task and environment

From an installed SDK, use the task catalog to find deployment keys and their
runnable configuration paths.

```bash
embodichain list-task --category manipulation
embodichain show-task embodichain.extensions.tasks:repeated_pick_place
```

For example, `franka` selects `task.franka.yaml` with Gym ID
`TaskProgramRepeatedPickPlace-Franka-v1`. Use the path of that runnable file
with `run-task --gym_config`. `--task-program` replaces the program with a
local file compatible with the selected `program_id`, scene and resources.
The deployment supplies the trusted integration selection.

Each reusable physical environment declares its own `physics` backend.
With an `environment.default/newton` mapping, `--physics newton` selects the
Newton environment file. With one `environment.component`, `--physics`
confirms the backend declared by that file. The Gym ID comes from the runnable
deployment in both cases. See {doc}`/guides/run_task` for the launcher options.

## Find the configuration to edit

| Change | Configuration owner |
|---|---|
| Reorder calls, move a target, or change subgoal language | `task_program.program` selects the file containing the flow, named targets, and instructions. |
| Change a scene object's shape, pose, dynamics, or physics backend | The selected `environment` file owns physical simulation entities and ordinary Gym settings. |
| Expose a physical object to a program or select a grasp affordance, call option, or effect monitor | `task_program.integration` selects the file owning the nested `scene_binding` and task-specific semantic settings. |
| Change the robot, sensors, or reusable resource definitions | `embodiment.component` supplies the robot, sensors, and skill profile. |
| Tune motion, tracking, recovery, or effect assurance | `task_program.execution_policy` selects the policy component. |
| Define a reusable measured condition or episode acceptance rule | The optional `evaluation.component` supplies named rules, final acceptance, and process constraints. |
| Choose a compatible combination or give it a new Gym ID | Edit the runnable `task.<embodiment>.yaml`. |

Relative component paths in the runnable YAML resolve from that file's
directory. For official reusable embodiments and execution policies, prefer
**named component references** instead of fragile `../../../components/...`
paths:

```yaml
id: MyPickPlace-Franka-v1
environment:
  component: envs/newton.yaml
task_program:
  program: task_program/program.yaml
  integration: task_program/integration.yaml
  execution_policy: verified_motion_gen
embodiment: franka_panda
```

When you need robot overrides (such as `init_pos` or `init_rot`) or policy
scalar overrides, use the `{component, overrides}` mapping with the same short
component name (`component: franka_panda`). Discover available official names
without starting a simulator:

```bash
embodichain task-program list-components
embodichain task-program list-components --kind embodiments
embodichain task-program list-components --kind execution_policies
```

## Contract-agnostic execution policies and scaffolding

Three built-in arm-agnostic execution policies work across both single-arm and
dual-arm embodiments (no `requires.embodiment_contract` lock-in; custom
policies may also omit `requires` or set `requires: {embodiment_contract: any}`):

| Policy name | Strategy | Assurance | Best for |
|---|---|---|---|
| `open_loop` | `ik_interp` (timed) | `projected` | Fastest prototyping and trajectory previews |
| `verified_ik` | `ik_interp` (`sequential` IK) | `verified` | Physically verified execution without MotionGen/cuRobo setup |
| `verified_motion_gen` | `motion_gen` + `toppra` | `verified` | Full collision-aware verified execution with replanning and recovery |

To scaffold a new minimal task bundle (either standard multi-file or a
single-file prototype that you can later split with `split`):

```bash
# Standard multi-file task bundle
embodichain task-program init ./my_pick_place \
  --embodiment franka_panda \
  --policy open_loop

# Single-file prototype -> split later for multi-robot reuse
embodichain task-program init ./my_proto \
  --embodiment franka_panda \
  --policy verified_ik \
  --single-file
embodichain task-program split ./my_proto/task.franka_panda.yaml
```

## Smart defaults in `integration.yaml`

A minimal `integration.yaml` only needs `program_id` and `scene_binding` for
standard single-arm or unambiguous deployments. Omitted sections receive
deterministic defaults during composition, and `inspect --explain` shows every
derived value and its owner:

| Field | Default when omitted |
|---|---|
| `integration_id` | `<program_id>_integration` |
| `requires.scene_contract` | Optional; when omitted, matches `scene_binding.contract_id` (or `<program_id>_scene` if both are omitted) |
| `requires.embodiment_contract` | Optional; when omitted, accepts any embodiment whose `skill_profile` satisfies the resolved calls |
| `scene_binding.contract_id` | Optional; defaults to `requires.scene_contract` or `<program_id>_scene` when both are omitted |
| `scene_binding.registry_id` | `scene_binding.contract_id`, `requires.scene_contract`, or `<program_id>_scene` |
| `scene_binding.*[].simulation_uid` | Same as `entity_id` (applies to `rigid_objects`, `articulations`, `rigidized_articulations`, and `cables`) |
| `runtime_services.registered_semantic_lowerers` (`park`) | Auto-registered when the program calls `park:` and the embodiment exposes a `motion` endpoint |
| `profile.defaults` | Auto-inferred from `embodiment.skill_profile.resources` when a unique compatible resource exists per slot |
| `profile.skill_options` | Auto-inferred when omitted; when partially provided, missing calls used by the program are incrementally filled with default options |
| `profile.skill_options.<call>.kind` | Auto-inferred from the call key (supports both full IDs and shorthands such as `slide`, `pour`, `park`) |
| `profile.effect_monitors` | `{}` under `projected` policies; `builtin.composite_effect` rev `"1"` for built-in curated calls under `verified` policies |
| `profile.effect_monitors.<call>.monitor_id` / `revision` | Defaults to `builtin.composite_effect` / `"1"` when writing only `params:` (e.g. `pick: {params: {consecutive_samples: 5}}`) |

Calibration transforms (`fixed_object_to_eef`, `object_target_pose`,
`relative_pose`) also accept `{position, yaw_deg}` and
`{position, euler_xyz_deg}` in addition to `quaternion_xyzw`, `rotation_matrix`,
and 16-element flat matrices.

Minimal `integration.yaml` example (single-arm tabletop pick-and-place):

```yaml
program_id: my_pick_place
scene_binding:
  rigid_objects:
    - entity_id: cube
      dynamics: dynamic
      affordances:
        - entity_id: cube_grasp
          kind: antipodal_grasp
```

Reusing one program across robots requires compatible scene identities,
embodiment contracts, and call resources. Use {doc}`scene_registry` to map
`entity_id` to `simulation_uid` and {doc}`robot_profiles` to bind resources to
robot endpoints.

## Choose expert execution or policy progress

`task_program.execution` defaults to `expert`. The Task Program runtime lowers
Semantic Calls to Atomic Skills and the Gym demo executor steps the generated
actions. Use this mode to run and record expert trajectories.

With `task_program.execution: policy`, the policy supplies the ActionManager
commands. The Task Program defines ordered stages evaluated from observations
after each step. Set `action_owners` to `policy` for each skill-profile resource
and declare a `program_stage_condition` in `rl_task.success`. Named
instantaneous conditions can be shared by expert validators and policy
progress. Policy programs use explicit segments in a sequential flow with
instructions and contracts. A segment authored with `segment:` is explicit
for this purpose.

The `StackBlocksTwoPolicy-v1` example pairs a measured program and evaluation
component with policy-owned resources. Run its progress example from a source
checkout with the required simulator and assets installed.

```bash
python -m examples.learning.task_program_progress --seed 7 --steps 16
```

This example reports ordered stage achievements, rewards, and Gym flags from
a seeded, untrained policy. See [define segments and their outcomes](authoring.md#define-segments-and-their-outcomes)
for the program's lift stage and the {download}`example README <../../../../examples/learning/task_program_progress/README.md>`
for supported stage and reward configurations.

## Inspect, visualize, and migrate a deployment

Use the built-in CLI inspector to validate any deployment offline, inspect
resolved parameter owners, render the compiled flow graph, or check grasp-cache
readiness before launching simulation:

```bash
embodichain task-program inspect \
  embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml \
  --explain --graph ascii --check-readiness
```

When running a deployment with sampled grasps for the first time, pass
`--auto-prepare-grasp-cache` to `embodichain run-task` (or run the
`precompute-grasp-cache` command printed by `--check-readiness`).

To migrate legacy verbose Task Program configs losslessly (with automatic
fingerprint parity verification and rollback on any drift):

```bash
embodichain task-program migrate path/to/task_dir --write
```

Draft 2020-12 JSON Schemas are checked in under `schemas/task_program/`. You
can wire them into your editor with `embodichain task-program init --with-schema`
(per-file `# yaml-language-server: $schema=...` headers), map them under
`yaml.schemas` in your local `.vscode/settings.json`, or export fresh copies
directly:

```bash
embodichain task-program schema --kind all --output schemas/task_program
```

The inspector resolves the physical components and semantic bindings, decodes
the program, and runs provider-free catalog preflight.
Check `physics` and `resolved_configuration` for the selected backend and
authored owners of effective parameters. `calls` lists expanded call indices,
segment IDs, authored paths, and resource bindings. `normalized_program`
shows the same node structure for either YAML form. Add `--strict-contracts`
when you want inspection to require an instruction and contract for each
segment. Use the default inspection checks for the Quickstart deployment.

## Verify the run

Start with one environment and a fixed seed. Check each result before relying
on it for data collection or policy evaluation.

| Check | Evidence to inspect |
|---|---|
| Configuration and planned sequence | Static inspection passes, and the resolved backend, calls, targets, and resources match the task. |
| Expert command execution | Inspect the first failing segment or call in `--debug-mode` output when grounding, planning, or execution fails. |
| Effect assurance | A `verified` policy advances call effects from measured evidence. A `projected` policy advances expected symbolic effects after command completion. |
| Task acceptance | Inspect segment `metadata.post_policies` and `metadata.validation` for expert runs. For policy runs, inspect ordered stage achievements and the final and process requirements. |
| Dataset persistence | Check the recorder's saved path and read back a committed episode with its segment metadata. |

Physical qualification requires live observations under the conditions you
intend to use. Follow {doc}`quickstart` for a worked one-episode check and
{doc}`troubleshooting` to locate the first failing stage.
