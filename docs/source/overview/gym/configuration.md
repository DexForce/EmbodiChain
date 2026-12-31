# Environment Configuration

A runnable deployment answers three questions. Which world will be simulated?
Which robot acts in it? What behavior makes it a task?

Start with Newton and its default DexUni solver for new scenes. The
{doc}`PushCube example <index>` uses the Default backend specified by
its existing **inline** deployment. The next example shows how a pick-and-place task can share
its world and robot with other deployments.

## From file to Gym environment

1. Resolve the file and load its YAML or JSON mapping. Packaged paths start
   with `embodichain/extensions/tasks/configs/`. Ordinary component paths
   resolve relative to their owner, so pass `source_path` to `config_to_cfg()`.
2. Resolve components, validate field ownership and decode the simulation
   and manager settings into `EmbodiedEnvCfg`.
3. For supported configuration-defined RL and Task Program deployments,
   `config_to_cfg()` registers the ID in this process. For a Python task,
   import its registration module or discover its task package.
4. Call `gym.make(deployment["id"], cfg=cfg)`. Use the resulting environment
   to read the resolved spaces and timing.

The {doc}`configuration guide </guides/configuration>` covers the file
schema, Python `@configclass` definitions, and the {ref}`USD scene import <gym-usd-scene>`. To inspect or override a deployment from the command
line, see {doc}`/guides/run_task`.

## Inline or component-based?

::::{tab-set}
:::{tab-item} Inline PushCube
The first lines of the official deployment select its ID, physics and
episode budget. The first field under `env` starts a collection of reset
events.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml
:language: yaml
:start-at: id: PushCubeConfiguredRL-v1
:end-at: func: randomize_rigid_object_pose
```

Later sections declare the robot and cube at the root. The `rl_task`
section references that cube by UID. Follow the goal from
{doc}`reset <event_functors>` to {doc}`termination <termination_functors>`.
:::
:::{tab-item} Reusable pick-and-place
This runnable deployment pairs alternative environment files with a Franka
arm, gripper and Task Program. Component paths are relative to the folder
containing `task.franka.yaml` in `manipulation/repeated_pick_place`.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
:language: yaml
```

The selected physical file owns the backend and its solver settings.
The same program can run with another embodiment if its resource bindings
and physical requirements are satisfied. See {doc}`/overview/task_program/deployment`.
:::
::::

## Which file owns a setting?

| Owner | Responsibility |
| --- | --- |
| Runnable deployment | `id`, component selections, task behavior, episode settings and permitted overrides. |
| Physical environment | A reusable `env.yaml` declares `environment_id`, one `physics` backend, optional `physics_config`, scene entities in `simulation`, and environment or manager settings in `env`. It has no runnable `id`. |
| Embodiment | One robot, its mounted sensors, optional `anchor` mounting against a registered scene, and any declared skill profile. |
| Individual scene | `scene.component` (YAML fragment) or `scene.id` (registered reusable scene from `embodichain.scene_registry`, mutually exclusive with `scene.component`) can supply a scene when the deployment has no whole-environment component. |

Use `environment.component` for a single physical environment or
`environment.default` and `environment.newton` for the paired form.
Each resolved environment owns exactly one backend. With a single file,
`--physics` can confirm its selection. With a pair it chooses the matching
file. Do not duplicate component-owned fields inline or switch a backend
by overriding the selected file's `physics_config`.

## Python configuration fields

`EnvCfg` defines the common Gym contract. `EmbodiedEnvCfg` extends it.
The following names refer to the **resolved Python objects**. The file loader
maps the root and `env` sections to those objects.

### Shared settings

| Field | Meaning |
| --- | --- |
| `num_envs` | Number of parallel arenas, initially 1. |
| `sim_cfg` | `SimulationManagerCfg` for the physical world, device, renderer and visualization. |
| `seed` | Optional process and event seed. See {doc}`event_functors` for per-term streams. |
| `sim_steps_per_control` | Physics steps per action, initially 4. |
| `target_control_frequency` | Optional exact control rate in Hz. Takes precedence over the step count. |
| `max_episode_steps` | Control steps per episode, initially 300. Set `-1` to disable the usual time limit. |
| `ignore_terminations` | Suppress early Gym terminations while preserving time limits. |
| `episode_context_in_info`, `record_episode_outcomes` | Control context snapshots and structured reports. See {doc}`runtime`. |

### Scene and control

- `robot` supplies the robot configuration or preset. Use `control_parts`
  for named groups **or** `active_joint_ids` for explicit joint IDs.
  Group selection removes mimic followers. If neither selection is populated,
  the environment uses all robot DOFs. Configured action terms still determine
  the visible policy action width.
- `sensor` declares cameras and other sensors. `enable_sensor=False`
  retains declarations and skips acquisition. `light` and `background`
  configure illumination and scene assets.
- `rigid_object`, `rigid_object_group`, `articulation` and `visual_object`
  describe scene entities. `rigid_constraint` (list of `RigidConstraintCfg`)
  declares fixed pairs after object and USD setup; see the
  {doc}`constraint tutorial </tutorial/rigid_constraint>` for activation and
  reset. `usd_scene` imports an authored scene. After preparation, look up its
  source keys through `env.unwrapped.usd_scene_import`.
- `cable_object`, `fluid_object`, `deformable_object` and
  `deformable_attachment` carry solver-specific scene declarations. Check the
  {doc}`simulation capabilities </overview/sim/index>` before choosing physics.
- `extensions` supplies task-specific attributes. Use dedicated fields for
  {doc}`manager terms <managers>`, task execution and {doc}`recording`.
  `filter_visual_rand` and `filter_dataset_saving` let you isolate those costs
  during debugging.

See the {doc}`environment API </api_reference/embodichain/embodichain.lab.gym.envs>`
for all fields, and {doc}`/guides/task_catalog` for the deployments available
in the installed task packages.
