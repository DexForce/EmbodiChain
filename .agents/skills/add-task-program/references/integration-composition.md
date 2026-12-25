# Integration Composition

Generate or repair the task-local trusted binding between a provider-independent
program and reusable physical/profile/policy components.

## File and exact ownership

```text
<task config>/task_program/integration.yaml
```

Required top-level fields:

- `program_id`
- `scene_binding`

Optional top-level fields with deterministic defaults:

- `integration_id` (defaults to `<program_id>_integration`)
- `requires` (`scene_contract` defaults to `<program_id>_scene_contract`;
  `embodiment_contract` is optional and accepts any compatible profile when omitted)
- `profile` (`defaults`, `skill_options`, and `effect_monitors` are each optional
  and inferred from embodiment capabilities, declared lowerers, and execution
  policy assurance; shorthand call keys such as `slide` work in `skill_options`
  and `effect_monitors`; `skill_options.<call>.kind` is inferred; `effect_monitors`
  defaults to `{}` under `projected` and `builtin.composite_effect` rev `"1"` for
  built-in curated calls under `verified`)
- `runtime_services`

The `program_id` must match `program.yaml`. Explicit `integration_id`,
`requires`, `scene_binding.registry_id`, and `profile` remain supported when
explicit naming, dual-arm disambiguation, or custom tuning is needed.

## Deterministic generation workflow

### 1. Read the selected physical environment

Resolve `environment.component` or inline scene fields. Build exact native UID
sets:

- rigid roots from physical `background` and `rigid_object`;
- articulation roots from physical `articulation`.

Every semantic root's `simulation_uid` must be present in the corresponding
set.

### 2. Read the selected embodiment profile

From `skill_profile`, copy no task-local data. Record:

- `contract_id` and `profile_id`;
- logical resources;
- endpoints and capabilities;
- command presets;
- optional embodiment-owned runtime services.

Use those logical resource IDs in task defaults. Never infer resources from
robot joint names when a profile is present.

### 3. Read the execution policy

Confirm its required embodiment contract equals the integration requirement.
The policy owns its preset and effect-assurance authority. Do not duplicate its
motion/tracking/recovery/runner values in the task integration.

### 4. Build `scene_binding`

`contract_id` and `registry_id` default to `<program_id>_scene_contract` and
`<program_id>_scene` when omitted; `simulation_uid` defaults to `entity_id`
across `rigid_objects`, `articulations`, `rigidized_articulations`, and
`cables`. Add only entities the program or runtime services need. Nest
affordances under their owning rigid object, articulation, or link:

```yaml
scene_binding:
  rigid_objects:
    - entity_id: cube
      dynamics: dynamic
      graspable: true
```

`graspable: true` expands cleanly to `{entity_id: <entity_id>_grasp, kind: antipodal_grasp}`
and can coexist with explicit `support_surface` or `container` affordances.
Calibration transforms (`fixed_object_to_eef`, `object_target_pose`, `relative_pose`)
also accept `{position, yaw_deg}` and `{position, euler_xyz_deg}` in addition to
`quaternion_xyzw`, `rotation_matrix`, and 16-element flat matrices. Stateless
`park` lowerers auto-register when the program invokes `park:` on an embodiment
with a `motion` endpoint, and partially declared `profile.skill_options`
incrementally fill missing calls used by the program with default options.

Affordance `entity_id` values are globally unique. Supported configured kinds
must come from the current decoder; do not invent a discriminator.

### 5. Build task profile additions (optional when defaults suffice)

`profile` accepts:

- `defaults`: Semantic Call resource slots to profile resource IDs (omitted
  slots auto-infer when the embodiment exposes a unique compatible resource);
- `skill_options`: configured Atomic Skill options for each call family (`kind`
  is inferred and shorthand keys like `slide`/`pour`/`park` are accepted);
- `effect_monitors`: mappings required by verified execution (defaulting to
  `builtin.composite_effect` rev `"1"` under `verified` and `{}` under
  `projected`; override only `params:` when using the built-in monitor).

Optional `skill_presets` and `grounding_providers` must use registered
provider-free declarations.

### 6. Add only necessary runtime services

Task-local services may include current allowlisted grasp generators, hand-over
pose providers, registered Semantic Call lowerers, control-part evidence, and
grasp-generator overrides. The composition boundary is explicit, not a generic
deep merge:

- task and embodiment service keys must not collide unless the schema exposes
  an explicit override field;
- an override target must already exist;
- registered call IDs must be unique and have exactly one matching lowerer;
- no dotted imports or arbitrary callables are accepted.

For reusable joint-position constraint evidence, omit task-object
`object_ids` unless explicit narrowing is required; runtime assembly scopes
the service to graspable objects in the selected scene.

## Effect assurance

`verified` execution advances semantic state only from measured evidence and
requires the relevant monitor mappings. `projected` execution forbids those
monitor mappings and projects the expected symbolic effect after command
completion.

Keep separate:

1. effect monitor: one call's physical postcondition and recovery;
2. segment post-policy: environment advancement/settling;
3. segment validator: task or dataset acceptance.

## Failure handling

If generation discovers a missing:

- physical entity: fix the environment or the requested logical mapping;
- compatible resource/capability: route to `$add-embodiment-component`;
- Atomic Skill: route to `$add-atomic-skill`;
- Semantic Call/allowlisted provider: route to `$add-semantic-call`.

Do not encode a guessed value to make static validation pass.


Parallel-jaw physical data is selected by the embodiment's explicit `grippers`
bindings and endpoint `gripper` references. Compose them before decoding the
integration. Do not copy hardware descriptions/commands or a second TCP into
task integration; use only supported search-policy overrides. The former
runtime-generator `model` string/mapping is removed.
