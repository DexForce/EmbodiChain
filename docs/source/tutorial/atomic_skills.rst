Compose Atomic Skills
=====================

A bare arm can reach a position. To move a cube, it also needs a hand,
an object and a grasp. Use the UR5 fixture with the official extensions.
Run from a checkout. The first grasp validation can take several minutes.

.. code-block:: bash

   python scripts/tutorials/atomic_skill/single_arm.py --headless --renderer no-render --device cpu --n_sample 64

The walkthrough keeps gripper geometry in ``_pick.py`` and optional viewer
and replay code in ``_lesson.py``. The steps below show how the script
binds the robot, constructs two goals and compiles a trajectory.

Bind a participant
------------------

The logical participant ``primary`` needs two resources. The arm supplies
motion and the end effector supplies grasp commands. The fixture owns
the tool geometry and the open and closed positions.

.. literalinclude:: ../../../scripts/tutorials/atomic_skill/single_arm.py
   :language: python
   :start-at: engine = create_simulation_atomic_skill_engine(
   :end-before: # -- Planning --
   :dedent: 4

Plan before replay
------------------

The planner projects the attachment created by PickUp so it can plan
Place. Inspect the success mask before dispatch. Only replay advances
physics and shows whether the object actually stayed in the hand.

.. literalinclude:: ../../../scripts/tutorials/atomic_skill/single_arm.py
   :language: python
   :start-at: context = engine.initial_context
   :end-before: # -- Playback --
   :dedent: 4

The helper yields one resolved request at a time. This lets the compiler
project the result of one skill before requesting the next.

.. literalinclude:: ../../../scripts/tutorials/atomic_skill/_lesson.py
   :language: python
   :pyobject: prepared_requests

.. _atomic-embodiment-switching:

Try another robot
-----------------

Keep the same object goal and switch robots from the command line.

.. code-block:: bash

   python -m scripts.tutorials.atomic_skill.embodiment_switching --robot ur5 --headless --renderer no-render
   python -m scripts.tutorials.atomic_skill.embodiment_switching --robot franka --headless --renderer no-render

Both fixtures describe the grasp relative to the same 40 mm cube. The
Pika and Panda fingers reach different distances beyond their tool frames.
The fixture supplies the grasp depth and jaw commands. The object
goal and the order of skills stay the same.

Compare measured lift, placement error and drift after release. Can the
planner succeed while the object slips during transport? See
`examples/sim/atomic_skill <https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/atomic_skill/README.md>`__
for multi-embodiment runs with other robots and tools.

.. dropdown:: Complete walkthrough

   .. literalinclude:: ../../../scripts/tutorials/atomic_skill/single_arm.py
      :language: python

Pick up a mesh with Revo1
-------------------------

For this example, install the ``dex-grasp`` extra as described in
:doc:`dexterous_grasp_generator` and run from the project root.
The right Revo1 hand uses a UR10 by default. Select ``--robot ur5`` to run
the same example with a UR5. The arm selection sets the robot model and IK
solver. Both use the same palm mount and motion settings.

.. code-block:: bash

   embodichain run-example sim/atomic_skill --skill pickup --gripper revo1
   embodichain run-example sim/atomic_skill --skill place --gripper revo1 --object cube --seed 19

The default target is an upright cylinder. Use ``--mesh PATH`` for a Z-up
mesh in metres. Both commands use Newton with DexUni on CUDA for validation
and playback. Use ``--physics default`` to select PhysX for both stages.
Add ``--headless --renderer no-render`` for a run without a viewer.

The example draws 96 point pairs with hand preshapes and tries three
rotations about each pair. Repeat ``--approach-direction X Y Z`` to set
world approach directions. Use ``--grasp-count``, ``--approach-samples``
and ``--approach-angle-deg`` to change the draws, roll count and half-width.
The open hand needs 2 mm of object clearance during approach by default
(``--pregrasp-clearance`` in metres). The best distinct candidates after
geometric checks proceed to physics (``--max-candidates``, default 32).
A headless Revo1 validator tests lift, disturbance and hold. The arm only
receives a passing candidate. If none pass, the example ends before PickUp.

In ``examples/sim/atomic_skill/revo1_gripper.py``, the gripper configuration
sets the arm's tool frame at the palm and binds three finger commands to
``eef``. The ``PickUp`` invocation in ``revo1.py`` pairs these commands with
the same grasp's object-relative tool pose.

.. literalinclude:: ../../../examples/sim/atomic_skill/revo1.py
   :language: python
   :start-after: # -- PickUp --
   :end-before: # -- Execution --
   :dedent: 4

``GraspGoal`` identifies the settled object. ``fixed_object_to_eef`` locates the
palm relative to it. When ``scene.execute(engine, pick)`` runs, the fingers
move from ``open`` to ``contact``, then to ``grasp`` for preload.
For ``place``, the example uses the held palm pose measured by the grasp
validator to plan release at support height. The arm and validation stage
use matching constraints for the passive URDF mimic joints. The example
compiles the full motion before playback and reports transport separately
in ``result.json`` under ``pre_release``. The example checks the physical
outcome after playback. Read ``success`` in the report for the result. See
:ref:`revo1-cylinder-pickup` to supply another grasp and inspect the results.

For high-resolution recordings use ``--headless --renderer hybrid`` with
``--save-video --record-size 2560 1440``. The default recording resolution
is 640 × 480. Use positive even dimensions, preferably multiples of 16 to
avoid resizing by the encoder. The recorder adjusts the frame rate to fit
long replays in the frame buffer. See :ref:`revo1-coffee-cup` to compare
several recorded palm poses.

Next, :doc:`write a Task Program <task_program_python>`. For dual-arm
bindings, sampling, fault recovery and recordings see the
:ref:`embodiment recipes <skill-recipe-switching>` and :doc:`/guides/atomic_skill_recipes`.
