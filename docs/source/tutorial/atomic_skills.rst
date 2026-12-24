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

Next, :doc:`write a Task Program <task_program_python>`. For dual-arm
bindings, sampling, fault recovery and recordings see the
:ref:`embodiment recipes <skill-recipe-switching>` and :doc:`/guides/atomic_skill_recipes`.
