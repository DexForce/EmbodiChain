Compose Atomic Skills
=====================

A bare arm can reach a position. To move a cube, it also needs a hand,
an object and a grasp. Use the UR5 fixture with the official extensions.
Run from a checkout. The first grasp validation can take several minutes.

.. code-block:: bash

   python scripts/tutorials/atomic_skill/single_arm.py --headless --renderer no-render --device cpu --n_sample 64

Bind a participant
------------------

The logical participant ``primary`` needs two resources. The arm supplies
motion and the end effector supplies grasp commands. The fixture owns
the tool geometry and the open and closed positions.

.. literalinclude:: ../../../scripts/tutorials/atomic_skill/single_arm.py
   :language: python
   :start-at: binding = {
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
   :end-before: if wait:
   :dedent: 4

.. _atomic-embodiment-switching:

Try another robot
-----------------

Run :doc:`the same object goal on two robots </examples/embodiments>`.
Which pieces changed? Look at the control bindings, gripper commands and
TCP calibration. Compare the measured lift and placement error separately
from planning success.

.. dropdown:: Complete walkthrough

   .. literalinclude:: ../../../scripts/tutorials/atomic_skill/single_arm.py
      :language: python

Next, :doc:`write a Task Program <task_program_python>`. For dual-arm
bindings, sampling, fault recovery and recordings see the
:ref:`embodiment recipes <skill-recipe-switching>` and :doc:`/guides/atomic_skill_recipes`.
