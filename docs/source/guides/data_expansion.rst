.. _tutorial_data_expansion:

Expert Data Expansion
======================

.. currentmodule:: embodichain.lab.gym

To vary a configured deployment across a collection job, start with the
:doc:`/overview/generative_sim/expansion_engine`. This page explains how
to supply and record the expert behavior used in each episode.

EmbodiChain supports two expert-authoring paradigms for synthetic demonstration
data:

1. **Handwritten trajectories** implement the expert in a registered Python
   task, using ``MotionGenerator`` directly or composing reusable Atomic Skills.
2. **Task Program** declares the task flow in typed YAML and lets the configured
   environment integration lower Semantic Calls to the same Atomic Skills.

The two paradigms differ only in how the expert plan is authored. Both produce
lazy :class:`~embodichain.lab.gym.envs.DemoSegment` objects, and both use the
same Gym executor, ``env.step()`` path, validation rules, dataset manager, and
transactional commit boundary.

Both paradigms retain an overall task instruction and a finer instruction for
each semantic segment. See :doc:`/guides/expert_task_language` for task/program
configuration, per-episode overrides, LeRobot readback, online training, and
migration from recorder-owned language.

Choose an Expert-Authoring Paradigm
-----------------------------------

.. list-table:: Handwritten trajectories and Task Program
   :header-rows: 1
   :widths: 19 38 43

   * - Concern
     - Handwritten trajectory
     - Task Program
   * - Authoring surface
     - A registered Python task module implementing
       ``create_demo_segments()``.
     - ``program.yaml`` plus a trusted integration, reusable physical
       environment, embodiment, execution policy, and runnable task deployment.
   * - Planning level
     - Call ``MotionGenerator`` for task-specific waypoints, or construct typed
       ``SkillInvocation`` values for ``AtomicSkillEngine``.
     - Declare Pick, Place, HandOver, registered Semantic Calls, control flow,
       post-policies, and validators; the adapter lowers them to Atomic Skills.
   * - Best fit
     - Custom geometry, unusual control logic, experimental skills, or logic
       that needs unrestricted Python.
     - Reusable object-centric workflows whose task intent should remain
       independent of a particular robot and simulator assembly.
   * - Responsibility
     - The task owns planning, command assembly, lazy segment boundaries, and
       physical validation.
     - The program owns intent; trusted integration and deployment components
       own physical identities, resources, policies, and services.
   * - Environment entry
     - A task-specific registered ``EmbodiedEnv`` subclass.
     - A supported configuration-defined task can use the common
       ``EmbodiedEnv`` without a task-specific Python module.

Use handwritten Python while the behavior itself is still changing rapidly or
does not have a reusable semantic contract. Use Task Program when the behavior
can be expressed as stable semantic operations and should be portable across
compatible embodiments. A common progression is to prototype in Python, move
reusable motion behavior into Atomic Skills, and then expose stable task flows
through Task Program.

The Shared Rollout Contract
---------------------------

The rollout path is deliberately shared:

.. code-block:: text

   registered Python task                 configured Task Program
   create_demo_segments()                 compile + Gym bridge
                \                           /
                 +---- Iterable[DemoSegment]
                                |
                     execute_demo_episode()
                                |
                         env.step(action)
                                |
                  observation/action buffers
                                |
               reset(commit) or reset(discard)
                                |
                       LeRobot dataset

A :class:`~embodichain.lab.gym.envs.DemoSegment` contains an action iterable
and may also contain a stable name, target, instruction, JSON-compatible
metadata, and a validator. Its actions may be lazy: the next segment can be
planned only after the previous segment has executed and changed the scene.

The expert planner must **not** call ``env.step()`` itself. The common executor
owns stepping so observations, actions, terminal signals, segment annotations,
and dataset frames stay causally aligned.

Recording eligibility and component evidence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every environment exposes an
:class:`~embodichain.lab.gym.envs.episode_context.EpisodeContext`. Components
report their own acceptance through a synchronous check; the context combines
those reports without deciding geometry validity or task success. For example,
a host can publish an already measured row mask and its evidence:

.. code-block:: python

   with env.episode_context.check("task/validation", env_ids) as finish:
       accepted, evidence, reasons = measure_task_acceptance(env, env_ids)
       finish(accepted=accepted, metadata=evidence, reasons=reasons)

   eligible_ids = env.episode_context.filter_recordable(env_ids)
   row_snapshots = env.episode_context.snapshot(env_ids)

``accepted`` is a bool or a boolean mask in selected-row order. Metadata may be
a shared JSON mapping or an integer-row-keyed mapping; reasons may be a string
or a row-keyed mapping. Report exactly once before leaving the scope. Exceptions,
cancellation and a missing report reject those buffers; a missing report also
raises an error. Overlapping checks from the same source are rejected.

A row can be submitted only after successful reset initialization, with no
pending check and no earlier rejection in its current buffers. Different
sources combine by intersection. An outer check remains pending across internal
resets. Replacing demo metadata, starting another demo or reseeding cannot
remove a rejection; the host must successfully consume or discard the buffers
and begin a new episode. Existing success/failed-episode, fragment and explicit
commit policies still apply after this eligibility filter.

Reset consumes the old recording before changing physical state. A save error
preserves the episode and its buffers for retry. New observations and the first
frame must be registered before initialization completes. Construction alone
does not create an eligible recording. ``close()`` never implicitly commits.

Read the same row snapshots through ``info["episode_context"]`` and
``env.get_demo_episode_metadata(row)["episode_context"]``. They contain episode
numbers, initialization/recording eligibility, pending sources, rejection
reasons and independent source metadata. Asynchronous writers copy their data
and snapshots before enqueueing.

The reset event is named ``ExpandSceneLayout`` in Python and YAML. It records
layout provenance under ``sources["events/<configured_event_name>"]``. Its name
replaces ``RandomizeSceneLayout`` directly, while the configured event name and
its random stream remain unchanged. See the runnable
`scene expansion examples <https://github.com/DexForce/EmbodiChain/tree/main/scripts/tutorials/scene>`_
for online generation, saved-layout replay and the portable tabletop assets.

Normal videos are independent files under
``videos/env_NNN/episode_NNNNNN_<camera>.mp4``, with JSON context sidecars.
Selected-row reset leaves other rows' frames untouched. Failed writes retain
an owned job and retry under the same episode identity. Explicit diagnostic
exports use ``purpose="diagnostic"`` and a separate diagnostics directory;
their evidence is excluded from normal datasets. Mosaics remain previews.

Paradigm 1: Handwritten Trajectories
------------------------------------

A handwritten expert lives beside its task's registered Python entry point.
The task owns scene queries, command timing, segment metadata, and success
checks. The official stacking and RGB-ranking experts use the configured Task
Program route described below; they no longer provide Python task subclasses.

Direct Motion Generator or Atomic Skills
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These are two abstraction levels, not two unrelated planning engines:

* Use ``MotionGenerator.generate()`` directly when the task already owns the
  joint or Cartesian waypoints and only needs a planned joint trajectory. Wrap
  ``PlanResult.positions`` as a ``DemoSegment`` action iterable and combine
  ``PlanResult.success`` with a physical validator. See :doc:`/tutorial/motion_gen` for
  the complete planning API.
* Use ``AtomicSkillEngine`` when the behavior matches reusable skills such as
  PickUp, Place, MoveEndEffector, Pour, or HandOver. The engine owns the shared
  motion generator, command profiles, typed goals, and projected semantic
  context. See :doc:`/tutorial/atomic_skills` for the action contracts.

When using ``MotionGenerator`` directly, its planned positions are ordered for
the selected ``control_part``. The actions yielded to the environment must
match its active action space. If the environment controls more joints than
the planned arm, merge the arm plan with hold or gripper commands before
yielding it; do not silently rely on incompatible dimensions.

Return semantic demonstration segments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``create_demo_segments()`` is the preferred handwritten expert API. This
schematic subclass method assumes an existing planner and physical validators:

.. code-block:: python

   from embodichain.lab.gym.envs import DemoSegment

   def create_demo_segments(self, **kwargs):
       pick_actions, place_actions = self.plan_pick_and_place(**kwargs)
       yield DemoSegment(
           actions=pick_actions,
           name="pick_object",
           instruction="Grasp and lift the object.",
           validator=self.validate_lift,
       )
       yield DemoSegment(
           actions=place_actions,
           name="place_object",
           instruction="Place the object, release it, and let it settle.",
           validator=self.validate_placement,
       )

The planner must merge arm, gripper and hold commands into the environment's
active action layout. Keep release settling in the placement iterable and
measure its physical outcome independently of planning success. For a
multi-object episode, yield lazily so later planning reads the updated scene.
See :doc:`/tutorial/atomic_skills` for reusable Atomic Skill planning and execution.

Legacy tasks implementing ``create_demo_action_list()`` remain supported and
are wrapped as one segment named ``legacy``. New handwritten experts should
provide explicit semantic segments; configured tasks should declare those
boundaries in their Task Program.

Paradigm 2: Task Program
------------------------

Task Program replaces the task-specific expert method with declarative task
intent. It does not introduce a second rollout or recording API: the configured
adapter compiles the program, creates lazy demonstration segments, and returns
them to the same executor used by handwritten tasks.

The migrated two-block stacking and RGB-ranking experts use the same configured
route. For example, smoke-test stacking without writing a dataset:

.. code-block:: bash

   embodichain run-task \
       --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/stack_blocks_two/task.cobotmagic.yaml \
       --headless --filter_dataset_saving --max_episodes 1

To collect demonstrations, remove ``--filter_dataset_saving`` and configure
the recorder using `Configure Dataset Recording`_. The deployment selects the
physical scene, embodiment, execution policy, and declarative program.

The current Pour Water example is a complete configuration-defined task:

* ``env.yaml`` owns the physical scene, environment values, and dataset
  recorder, without any Task Program fields;
* ``task.cobotmagic.yaml`` is the runnable deployment that selects the
  environment, Task Program, embodiment, and execution policy;
* ``program.yaml`` owns embodiment-independent intent and targets;
* ``integration.yaml`` owns task-specific contracts, scene binding, semantic
  defaults, action options, and allowlisted runtime services;
* the embodiment component owns the robot, sensors, endpoints, and compatible
  skill profile.

Compose the deployment
~~~~~~~~~~~~~~~~~~~~~~

The runnable deployment is intentionally thin:

.. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml
   :language: yaml
   :linenos:

Its selected ``env.yaml`` is reusable outside Task Program because it contains
only physical simulation and ordinary Gym values:

.. dropdown:: Pour Water reusable environment
   :icon: code

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/env.yaml
      :language: yaml
      :linenos:

During ``config_to_cfg()``, component paths are resolved relative to
``task.cobotmagic.yaml``. The resolver expands the physical environment and
embodiment, checks scene-binding UIDs and semantic contracts, and binds trusted
provider identities into the otherwise embodiment-independent program.

Declare the semantic workflow
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The program describes Pick, transport, Pour, and Place without importing
Python callables or naming simulator joints:

.. dropdown:: Pour Water Task Program
   :icon: code

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task_program/program.yaml
      :language: yaml
      :linenos:

The trusted integration maps ``bottle`` and ``cup`` to physical scene objects,
selects the primary manipulator, configures action options, and allowlists the
registered transport and pour lowerers:

.. dropdown:: Pour Water integration
   :icon: code

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task_program/integration.yaml
      :language: yaml
      :linenos:

The program remains provider-independent. Simulation UIDs, grasp affordances,
fixed object-to-end-effector transforms, and live target resolution stay in the
trusted integration. For a detailed deployment walkthrough, see
:doc:`/tutorial/task_program`; for constructing and compiling the language directly in
Python, see :doc:`/tutorial/task_program_python`.

Run the configured Task Program
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour Water already configures ``LeRobotRecorder`` in ``env.yaml``, so its
runnable deployment can record directly:

.. code-block:: bash

   embodichain run-task \
       --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml \
       --headless \
       --max_episodes 1

The Task Program bridge plans and yields actions lazily. It never calls
``env.step()``; stepping, annotations, validation, commit, retry, and discard
remain owned by the shared environment rollout.

Configure Dataset Recording
---------------------------

The expert paradigm and recorder configuration are independent. Add a dataset
functor under ``env.dataset`` in an inline Gym config or in a reusable
``env.yaml`` environment component. The example below also declares a
handwritten task's overall goal; a Task Program declares that goal on its
program root instead:

.. code-block:: yaml

   max_episodes: 5
   max_episode_steps: 600

   env:
     task_instruction: Pick and place the object.
     dataset:
       lerobot:
         func: LeRobotRecorder
         mode: save
         save_failed_episodes: false
         params:
           save_path: outputs/lerobot/expert_demos
           robot_meta:
             robot_type: CobotMagic
           extra:
             scene_type: tabletop
             task_description: pick_and_place
             data_type: sim
           use_videos: true

Important fields are:

* ``env.task_instruction`` owns a handwritten task's overall goal. Task Programs
  use root ``instruction`` in ``program.yaml``. Segment instructions belong to
  the task's ``DemoSegment`` values or program segments. Recorder ``instruction``
  is a legacy fallback; see :doc:`/guides/expert_task_language`.
* ``collection.target_episodes`` is the exact number of persisted environment
  rows, not the number of vector batches. The legacy ``max_episodes`` setting
  and ``--max_episodes`` option map to this target.
* ``max_episode_steps`` must exceed the longest valid expert execution,
  including gripper holds and settling actions.
* ``save_failed_episodes`` belongs beside ``func`` and ``mode``. It defaults to
  ``false``; when enabled, a failed or truncated attempt with recorded frames
  is committed with ``success=false`` metadata and counts toward
  ``collection.target_episodes``.
* ``params.save_path`` is the parent directory for auto-numbered datasets. If
  omitted, the default is ``~/.cache/embodichain_datasets`` or the value of
  ``EMBODICHAIN_DATASET_ROOT``.
* ``params.use_videos`` controls RGB dataset videos. It has an effect only when
  image observations from configured sensors are present.
* Dataset frequency is derived from ``env.step_dt`` and must be an integer
  number of frames per second for LeRobot.

The real Pour Water recorder block can be inspected directly:

.. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/env.yaml
   :language: yaml
   :start-at: dataset:
   :end-at: control_parts: [left_arm, left_eef, right_arm, right_eef]
   :linenos:

Execution, Validation, and Persistence
--------------------------------------

Without ``--preview`` or ``--replay``, ``embodichain run-task`` performs offline
data expansion:

1. Resolve ``create_demo_segments()`` from the handwritten task or configured
   Task Program bridge.
2. Execute every yielded action through ``env.step(action)`` and record the
   resulting transition.
3. Run the segment validator after its action iterable is exhausted.
4. Check episode termination and final task success.
5. Commit selected environment rows with an explicit reset, or discard the
   attempt with ``reset(options={"save_data": False})``.

Failed attempts are discarded and retried by default, up to
``collection.max_attempts`` (with ``demo_max_attempts`` as a legacy fallback).
Empty plans and exceptions are always
discarded because they do not form a complete dataset transaction. With
``save_failed_episodes: true``, a failed or truncated attempt is retained only
when every selected row contains recorded frames.

``collection.target_episodes`` controls the final dataset size and ``num_envs``
controls only the parallel width. If ``target_episodes=10`` and ``num_envs=4``,
the runner uses three vector batches and commits only two rows from the final
batch. The legacy ``--max_episodes`` option maps to the same target field.

For a configured Expansion task, keep the collection policy beside the
task-facing expansion overrides:

.. code-block:: yaml

   runtime:
     num_envs: 16
     max_episode_steps: 1200
   collection:
     target_episodes: 64
     max_attempts: 3
     selection:
       mode: sequential
       start_recipe_index: 0

Sequential selection consumes logical recipe IDs from the start index and
automatically groups them into batches. Explicit selection is useful when a
small, known set of recipes is required:

.. code-block:: yaml

   collection:
     target_episodes: 4
     selection:
       mode: explicit
       recipe_indices: [0, 16, 32, 48]

The explicit recipe list must contain exactly ``target_episodes`` entries.
Recipe IDs identify logical candidates; they do not represent batch offsets.

Collection terms have one meaning across handwritten and Expansion tasks:

.. list-table:: Collection terms
   :header-rows: 1
   :widths: 20 55

   * - Term
     - Meaning
   * - ``episode``
     - One environment row executed to completion and submitted as data.
   * - ``attempt``
     - One execution try. A failed attempt can be discarded and retried.
   * - ``batch``
     - The selected environment rows executed in one vectorized pass.
   * - ``num_envs``
     - The maximum number of rows available in one batch.
   * - ``recipe_index``
     - The stable logical ID of an Expansion candidate.

Changing ``num_envs`` changes the number of batches and the parallel capacity;
it does not change ``target_episodes``. A failed attempt and any prepare,
commit, or discard reset also leave the target episode count unchanged.

Collection accounting distinguishes successful data rows from execution
attempts. The expansion manifest records the target, planned, committed, and
rejected episode counts, total attempts, batch count, and prepare, commit, and
discard reset counts. Prepare reset runs before a batch, commit reset finalizes
selected rows, and discard reset clears a failed attempt. Reset boundaries do
not add episodes.

An episode is the complete task; a segment is one semantic subtask. Do not use
``generate_function(num_traj=...)`` to repeat subtasks: direct callers may pass
only ``None`` or ``1``. Yield multiple ``DemoSegment`` objects instead so the
task owns their order, live-state dependencies, and validation.

Useful modes and options are:

* ``--headless`` disables the GUI for collection throughput.
* ``--preview`` opens interactive inspection and does not save a dataset.
* ``--filter_dataset_saving`` executes the expert while suppressing structured
  dataset writes.
* ``--num_envs`` overrides collection parallelism.
* ``--max_episodes`` overrides the configured ``collection.target_episodes``.
* ``collection.max_attempts`` controls retries for one selected batch.

See :doc:`/guides/run_task` for preview, dataset recording, debug video,
trajectory recording, and replay modes, and :doc:`/guides/cli` for the complete
argument list.

Recorded Data
-------------

``LeRobotRecorder`` creates an auto-numbered dataset directory containing:

* ``data/`` for Parquet action, state, and annotation features;
* ``videos/`` for RGB observations when ``use_videos`` is enabled;
* ``meta/`` for LeRobot metadata, task/subtask mappings, and EmbodiChain episode
  metadata.

The primary fields include ``observation.state``, ``action``, and
``observation.images.{sensor_name}``. Segment-aware episodes additionally
record ``subtask_index`` and ``annotation.segment_*`` boundaries, plus terminal
and truncation annotations. The overall goal resolves as ``sample["task"]``;
the current segment instruction resolves as ``sample["subtask"]`` through
``meta/subtasks.parquet``. Both levels remain present in segment fragments.
Depth and segmentation observations have their own
numeric or configured sidecar representation; see
:doc:`/overview/gym/dataset_functors` for the complete schema.

.. _tutorial_data_expansion_preview:

Inspect Recorded LeRobot Data
-----------------------------

Use EmbodiChain's structural preview on the parent directory of auto-numbered
datasets:

.. code-block:: bash

   embodichain preview_lerobot_data \
       outputs/lerobot/expert_demos \
       --latest \
       --episode 0

For Pour Water without an explicit ``save_path``, use the default parent:

.. code-block:: bash

   embodichain preview_lerobot_data \
       ~/.cache/embodichain_datasets \
       --latest \
       --episode 0 \
       --expect-segments 4

The command validates frame and timestamp continuity, one episode-level task,
subtask mappings, contiguous segment ranges, terminal annotations, and the
EmbodiChain metadata sidecar. ``--expect-segments`` is an optional assertion;
omit it when the expert's segment count is data-dependent.

Use LeRobot's ``lerobot-dataset-viz`` with the exact auto-numbered dataset
directory when interactive Rerun plots and camera playback are needed. The
EmbodiChain preview focuses on structure and annotations; it does not render
images or time-series plots.

Validate and Prepare Training Data
----------------------------------

After finalizing collection, use the exact auto-numbered dataset root printed
by the runner, rather than the parent used with preview's ``--latest``:

.. code-block:: bash

   embodichain dataset validate /absolute/path/to/finalized-dataset \
       --media-frame-counts --output /tmp/expert-validation.json
   embodichain dataset split /absolute/path/to/finalized-dataset \
       /tmp/expert-split.json --seed 42 --success-only

The split manifest keeps source episodes and their fragments/derivatives in
one partition. Apply its episode indices explicitly in the training reader.
If collection was interrupted, stop writers and diagnose commit evidence with
``embodichain dataset recover`` before requesting metadata repair.

See :doc:`/guides/offline_expert_datasets` for parameters, quality evidence,
provenance, report interpretation and recovery boundaries. Continue with
:doc:`/guides/lerobot_export` to create an official LeRobot 0.6.1 language/depth
dataset in a separate Python 3.12 environment.

Best Practices
--------------

* Keep planning and stepping separate: experts yield actions; the runner calls
  ``env.step()``.
* Validate physical outcomes from live simulator state, not only planner
  success or projected semantic state.
* Yield later subtasks lazily when they depend on object poses changed by
  earlier segments.
* Smoke-test with ``--filter_dataset_saving`` before a long collection run,
  then inspect one committed episode before scaling ``num_envs``.
* Keep each task's reusable environment component (or its
  ``envs/default.yaml`` and ``envs/newton.yaml`` variants),
  ``task.<embodiment>.yaml``, and ``task_program/{program,integration}.yaml``
  together so physical UIDs, contracts, and canonical IDs stay aligned. Keep
  task-facing expansion overrides under ``expansion/`` and reusable
  embodiment and execution-policy components under ``configs/components/``.
* Move reusable motion behavior into Atomic Skills instead of copying
  task-local trajectory logic across Python tasks or registered Semantic Calls.
