Configure and Run an Embodied Task Program
===========================================

This tutorial deploys Task Program's built-in Semantic Calls through explicit
environment, integration, embodiment, and execution-policy configuration. The
calls are declarative language instructions, not an independent execution API.

This page is for **integration authors** who bind scenes, robot profiles and
execution policies. To customize an existing task by editing only its program,
start with :doc:`/overview/task_program/quickstart`.
See :doc:`/overview/task_program/deployment` for the component ownership table,
the static inspector, and the checks to perform after a run.

The optional :doc:`task_program_python` introduces the typed language without
starting simulation; it is not a prerequisite for the Quickstart.

Use :doc:`atomic_skills` instead when Python code should construct and execute
typed ``SkillInvocation`` values directly. The architecture and ownership
rules are described in :doc:`/overview/task_program/architecture`.

What you will configure
-----------------------

A supported configuration-defined Task Program has six core owners. A task that
also collects augmented trajectories may add a separate expansion declaration:

1. ``program.yaml`` owns the embodiment-independent task flow and targets;
2. ``integration.yaml`` owns task-specific semantic requirements, its nested
   ``scene_binding``, resource defaults, action options, effect monitors, and
   runtime services;
3. a reusable environment component (for example
   ``envs/newton.yaml`` and ``envs/default.yaml``) owns the
   physical scene and ordinary Gym environment values;
4. an embodiment component owns one robot, its sensors, and optional semantic
   skill profile;
5. an execution-policy component owns motion, recovery, runner, and effect
   assurance settings; and
6. ``task.<embodiment>.yaml`` selects those reusable owners for one runnable
   Gym ID.

There is no separate physical ``scene.yaml`` or task component. In particular,
the reusable environment component contains no ``id`` or ``task_program``
field, so the same physical environment can also be selected by a
handwritten-trajectory deployment.

The shared ``EmbodiedEnv`` and Task Program adapter then lower Semantic Calls
to Atomic Skills while retaining the normal stepping, recording, and reset
lifecycle.

In a source checkout, the official repeated Pick/Place example is a complete
reference. Its physical backends live under ``envs/``; the UR5 deployment additionally
references ``expansion/repeated_pick_place.yaml`` through ``expansion.config``:

* ``embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/envs/newton.yaml``
  and ``envs/default.yaml``;
* ``embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task_program/``;
* ``embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml``;
* ``embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml``;
* ``embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/expansion/repeated_pick_place.yaml``;
* ``embodichain/extensions/tasks/configs/components/embodiments/ur5_dh_pgi_140_80.yaml``;
* ``embodichain/extensions/tasks/configs/components/execution_policies/trajectory_open_loop.yaml``.

These files have explicit ownership rather than generic deep-merge semantics.
The deployment must select components that satisfy the task's scene and
embodiment contracts.

Declare object-centric intent
-----------------------------

The program names semantic scene entities and robot resources. It contains no
joint names, planners, controller commands, simulator objects, or Python
callables. Prefer concise YAML 1.2 shorthand (omitting default identity
orientations, inferred target ``kind``, and verbose AST wrappers); explicit
``kind:`` AST declarations remain supported and compile to the exact same
``program_fingerprint``:

.. code-block:: yaml

   program_id: repeated_cube_pick_place
   targets:
     drop_pose:
       values:
         - position: [-0.40, 0.48, 0.10]
         - position: [-0.42, -0.08, 0.10]
   program:
     repeat:
       count: 3
       body:
         segment: move_cube
         steps:
           - pick:
               object: cube
           - place:
               object: cube
               at: drop_pose

``cube`` is a canonical semantic object rather than a simulator UID. The
program deliberately contains no integration selection or robot-specific
resource ID. When omitted from ``integration.yaml``, single-arm or unambiguous
resource defaults, default ``skill_options``, and policy-appropriate
``effect_monitors`` are inferred deterministically from the selected embodiment
and execution policy. You can also scaffold a minimal starter bundle with:

.. code-block:: bash

   embodichain task-program list-components
   embodichain task-program init ./my_task \
     --embodiment franka_panda --policy open_loop

Compose the deployment
----------------------

The reusable environment owns physical simulation entities and ordinary
environment values, including its explicit physics backend. Here is the complete
Newton environment used by the Quickstart. Its ``solver_cfg`` selects DexUni.

.. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/envs/newton.yaml
   :language: yaml

The complete Franka deployment selects environment variants, Task Program
components and an embodiment. It does not enable expansion:

.. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
   :language: yaml

During ``config_to_cfg()``, the component resolver expands these selections
(resolving both short official names such as ``franka_panda`` /
``trajectory_open_loop`` and explicit relative paths from the runnable
deployment file), checks that every semantic ``simulation_uid`` exists in the
physical scene, validates the scene and embodiment contracts, binds the exact
scene-registry, robot-profile, and policy-preset IDs into the otherwise unbound
program, and registers the common ``EmbodiedEnv``.

Select effect assurance explicitly
----------------------------------

Every execution policy must declare how semantic state is authorized to
advance. The trajectory-only component selects projected assurance:

.. code-block:: yaml

   policy_id: trajectory_open_loop_v1
   preset_id: trajectory
   effect_assurance: projected

``projected`` applies the action plan's expected symbolic effect after command
completion. Under ``projected``, omitting ``profile.effect_monitors`` defaults
to ``{}``, and successful completion is not proof that the physical grasp or
release occurred. For new tasks, the arm-agnostic ``open_loop``,
``verified_ik``, and ``verified_motion_gen`` policies work across both
single-arm and dual-arm embodiments without declaring a specific
``embodiment_contract``.

For a physically verified curated call, select ``verified`` in the execution
policy. Built-in curated calls (``pick``, ``place``, ``hand_over``,
``move_held_object``) default to ``builtin.composite_effect`` revision ``"1"``
when ``profile.effect_monitors`` is omitted; override only the monitor
parameters you need:

.. code-block:: yaml

   profile:
     effect_monitors:
       hand_over:
         params: {consecutive_samples: 10}

The integration must also install the evidence providers required by that
monitor. Command acknowledgement alone is not physical evidence.

Load and validate without simulation
------------------------------------

From the source checkout root, the provider-independent API performs strict
file decoding before any live environment is constructed. Unlike the CLI,
``load_task_program()`` takes a filesystem path, not a package-resource reference:

.. code-block:: python

   from embodichain.lab.task_program import (
       TaskProgramIntegrationCfg,
       load_task_program,
   )

   program = load_task_program(
       "embodichain/extensions/tasks/configs/tasks/manipulation/"
       "repeated_pick_place/task_program/program.yaml",
       integration=TaskProgramIntegrationCfg(
           robot_profile="ur5_dh_pgi_140_80",
           scene_registry="task_program_repeated_pick_place",
           runtime_preset="trajectory",
       ),
   )
   print(program.program_id)

The explicit ``integration`` argument represents the trusted deployment
selection that ``config_to_cfg()`` normally derives from the selected
embodiment, scene binding, and execution policy. A configured ``program.yaml``
must not declare those IDs itself.

Unknown fields, duplicate YAML keys, invalid references, executable payloads,
and bounded-expansion violations raise a Task Program config error. Static
compilation additionally checks the program against a provider-free
``SceneManifest``; it does not observe simulation state or generate controller
actions.

Run through the environment entry point
---------------------------------------

Download :download:`the checked short transfer <../overview/task_program/examples/short_transfer.yaml>`
as ``program.yaml``. Use the Franka deployment and select its Newton variant
for both physical grasp preparation and execution.

.. code-block:: bash

   TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
   embodichain affordance precompute-grasp-cache --gym-config "$TASK" --physics newton
   embodichain run-task --gym_config "$TASK" --physics newton \
     --task-program program.yaml --num_envs 1 --max_episodes 1 \
     --seed 7 --headless --filter_dataset_saving

To try another compatible program, change ``--task-program`` while keeping
the deployment and backend fixed.

The adapter produces lazy ``DemoSegment`` actions. The normal demo executor,
not the semantic package, calls ``env.step()`` and owns recording and reset.

Add settling and task validation
--------------------------------

A segment can distinguish physical-call verification from task acceptance:

.. code-block:: yaml

   program:
     segment: deliver_can
     steps:
       hand_over:
         object: can
         final_target: delivery_pose
     post:
       - wait_stable:
           entity: can
     validators:
       - object_near_target:
           object: can
           target: delivery_pose
           position_tolerance: 0.12

The effect monitor verifies the semantic HandOver transition. ``wait_stable``
advances environment behavior after motion. ``object_near_target`` decides
whether the final task segment is acceptable. These are intentionally separate
boundaries.

Use registered semantic calls carefully
---------------------------------------

Use ``RegisteredSemanticCallCfg`` to select an allowlisted shared lowerer with
declarative arguments. The trusted simulation registration owns the matching
lowerer factory and fingerprints its call ID, revision, and target atomic
descriptor. Built-in calls and their arguments are listed in
:doc:`/overview/task_program/authoring`.

Do not place a callable, dotted import, simulator object, or task-local motion
generator in the program. If a reusable behavior is fundamentally a new motion
primitive, add it to Atomic Skills first and then expose a declarative
registered call through Task Program.

Next steps
----------

* :doc:`/overview/task_program/scene_registry` — canonical IDs, affordances,
  and live providers;
* :doc:`/overview/task_program/robot_profiles` — resource graphs,
  command presets, and effect assurance;
* :doc:`/overview/task_program/architecture` — schema, compilation,
  parallel safety, and adapter lifecycle;
* :doc:`/overview/sim/atomic_skills/builtin_skills` — the atomic primitives
  reached after lowering.
