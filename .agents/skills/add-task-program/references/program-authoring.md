# Program Authoring

Author task intent independently of robots, simulators, and live providers.

## Choose serialized or Python form

Use YAML/JSON when the program is a deployable task asset or should be authored
by an agent/MLLM. Use Python `TaskProgramCfg` when the caller explicitly wants
programmatic composition, reuse in code, or a typed tutorial/test.

Serialized programs belong at:

```text
extensions/src/embodichain/extensions/tasks/configs/tasks/<category_path>/<task_name>/task_program/program.yaml
```

The public Python API is `embodichain.lab.task_program`. A provider-independent
Python example is:

```text
scripts/tutorials/task_program/build_and_compile.py
```

## Program contract

A program owns:

- one stable `program_id`;
- optional named targets;
- one bounded program tree.

Supported node families are sequence, repeat, segment, invoke, and parallel
with an owned barrier. Built-in call configs are Pick, Place, HandOver, and
MoveHeldObject. List/action shorthand expands to the same strict AST; objects
stay explicit and string `at`/`final_target` fields select named targets.

Concise authoring shorthands (YAML 1.2 loader, preserving exact compiled
identity):

- `on:` / `off:` / `yes:` / `no:` remain unquoted strings under YAML 1.2;
- `targets:` may be omitted (defaults to `{}`);
- target `kind` is inferred from `position` (`pose`, default `frame: world`),
  `entity` + `position` (`scene_relative`, default `frame: parent`), or `values`
  (`cyclic_pose`);
- pose orientation defaults to `[0.0, 0.0, 0.0, 1.0]`, or accepts `yaw_deg` or
  `euler_xyz_deg` instead of `quaternion_xyzw`;
- `wait_stable` defaults `preset` to `rigid_object`, and `post`/`validators`
  accept `{<kind>: {...}}` shorthand;
- common `simulation.*` registered calls accept direct action keys (`slide`,
  `park`, `pour`, `move_end_effector`, `axis_align`, `place_relative`,
  `push_object`, `press`, `twist`, `open_door`, `coordinated_transport`).

Typed transport and duration `hold` policies require verified effects. Use
`demo_skill: {skill, roles}` only with an alias declared by the selected
integration's `runtime_services.demo_skills`; composition generates its
content-pinned occurrence sources. `RegisteredSemanticCallCfg` is the extension
payload for any other allowlisted call.

Do not serialize the trusted integration selection. It is injected from the
runnable deployment after component composition.

## Authoring sequence

1. Express the minimum ordered task outcome as Semantic Calls.
2. Add explicit segments where post-policies, validators, instructions, or
   dataset boundaries matter.
3. Add named/cyclic targets only when multiple calls reuse or advance them.
4. Use bounded repeats instead of generated duplicate steps.
5. Add parallel branches only when resource claims, runtime targets, control
   grids, symbolic writes, and physical safety can be proven compatible.
6. Add validators for dataset/task acceptance; do not confuse them with
   per-call effect monitors.

Use exact logical scene IDs from the planned integration, not native simulator
UIDs unless the mapping intentionally uses the same string.

## Safety and limits

The strict decoder rejects unknown fields, duplicate keys, non-finite values,
invalid exact types, unresolved references, excessive depth/nodes/repeats, and
executable registered payloads. Do not bypass it by constructing mutable
internal objects.

Nested parallel blocks are unsupported. Parallel resource disjointness alone
is not physical collision-safety evidence.

## Validation

For program-only work, run focused language/compiler tests and load the file
with `load_task_program()`. Full deployment validation additionally needs the
trusted integration selection and catalog; use the deployment inspector after
the other components exist.
