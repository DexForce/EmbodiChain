# Task Program Deployment

Attach a program and integration to a physical environment, embodiment, and
execution policy through a thin runnable Gym config.

## Canonical selector

Prefer short named official component references (listed via
`embodichain task-program list-components`) for reusable embodiments and
execution policies instead of `../../../components/...` relative paths:

```yaml
id: MyTask-v1

environment:
  component: env.yaml

task_program:
  program: task_program/program.yaml
  integration: task_program/integration.yaml
  execution_policy: open_loop

embodiment: ur5_dh_pgi_140_80
```

Official named components resolve from `components/embodiments/` and
`components/execution_policies/`; explicit relative paths still resolve from
the runnable deployment file. Use arm-agnostic `open_loop` (projected) or
`verified_motion_gen` (verified) for new tasks unless a task-specific policy
preset is required. Do not add `task.component`; that compatibility boundary
has been removed.

For deployment-specific policy tuning, retain the shared base policy and use
the closed selector instead of duplicating its full configuration:

```yaml
execution_policy:
  component: verified_motion_gen
  overrides:
    motion:
      velocity_limit: 0.5
```

Similarly, when robot overrides are needed, pass `embodiment: {component: ur5_dh_pgi_140_80, overrides: {...}}`.

Only allowlisted motion/recovery scalar fields may be overridden; see the
task package README and the configured policy resolver. Contracts, planner,
tracking and effect assurance stay with the base policy. The original string
reference remains supported. Do not add policy inheritance or arbitrary merges.

## Composition rules

- Select either `environment.component` or corresponding inline environment
  and physical scene fields, never both.
- Select either `embodiment.component` or inline `robot`/`sensor`, never
  both.
- A configured Task Program must select an embodiment with `skill_profile`.
- An environment component is Task Program independent and may also serve a
  handwritten or RL deployment.
- A physical scene component contains no Task Program metadata.
- Use the closed `embodiment.overrides` mapping for deployment-specific robot
  installation, tool attachments, and calibration. A separate UID-keyed
  `camera_overrides` changes intrinsics and extrinsics on declared ordinary
  cameras. See the
  [calibration contract](../../../../agent_context/topics/env-framework/configuration.md#reusable-gym-deployment-components).

## Multiple embodiments

Reuse one program across variants. Reuse one integration only when all
variants satisfy its required embodiment contract and task defaults address
logical resources shared by those profiles. Otherwise create an intentionally
different integration/policy pairing; do not fork the provider-independent
program just to rename robot parts.
A matching capability contract does not qualify the physical workspace, a fixed
object-to-EEF grasp, or a handover target for another tool. Check base placement,
open-hand approach, closing contacts and final physical acceptance before reusing
an integration. Keep those task choices separate from hardware TCP/contact-frame
calibration.

Give every runnable deployment a unique Gym ID. Loading a configuration-owned
ID is process-local and occurs when the config passes through
`config_to_cfg()`; task-package import alone does not register it.

## Python boundary

Do not create a task subclass for a fully configuration-defined deployment.
The loader registers the common `EmbodiedEnv`. If the task also provides a
separate handwritten or simulator-RL solution, its flat task module and
deployment can coexist under the same task identity.
