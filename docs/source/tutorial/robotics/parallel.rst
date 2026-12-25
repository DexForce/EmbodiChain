Reach four different targets
============================

**Challenge** — Position one cube per arena, move each flange 25 cm above
its own cube and report the errors in millimetres. Use the official extensions
and run from the repository root.

.. code-block:: bash

   python -m scripts.tutorials.robotics.parallel

:download:`Download parallel.py <../../../../scripts/tutorials/robotics/parallel.py>`
and run ``python parallel.py`` in the download directory.

Set the batch size
------------------

Set ``num_envs=4`` before opening the simulation. One call to
``sim.add_robot()`` creates the same Panda in each arena.

.. literalinclude:: ../../../../scripts/tutorials/robotics/parallel.py
   :language: python
   :start-at: sim_cfg = SimulationManagerCfg(
   :end-before: with SimulationManager(sim_cfg)
   :dedent: 4

Predict the four rows
---------------------

The cubes start at different Y positions between −0.10 m and +0.10 m.
Each table has its own origin. Should the spacing between arenas appear
in the targets?

.. literalinclude:: ../../../../scripts/tutorials/robotics/parallel.py
   :language: python
   :start-at: poses = cube.get_local_pose
   :end-at: goals = centres +
   :dedent: 8

Solve all four targets together
-------------------------------

The first dimension always identifies the arena. The four goal positions
have shape ``(4, 3)``. FK returns a batch of shape ``(4, 4, 4)``, one 4 × 4 transform per arena.
IK solves them together, starting from each arm's own seven angles.
The script checks every row before sending a single batched command.

.. literalinclude:: ../../../../scripts/tutorials/robotics/parallel.py
   :language: python
   :start-at: joints = robot.get_joint_ids
   :end-at: sim.update(step=150)
   :dedent: 8

Measure each arm separately. Reducing over ``dim=1`` combines the three
coordinates and leaves one distance per arena.

.. literalinclude:: ../../../../scripts/tutorials/robotics/parallel.py
   :language: python
   :start-at: measured = robot.compute_fk
   :end-before: if __name__
   :dedent: 8

Try it yourself
---------------

Change only the first row's Y coordinate to -0.05. Which target should change?
Then compute the largest error across the four rows.

.. dropdown:: Check your answer

   The other three goals stay in their local frames. Arena spacing only
   changes the world view. Print ``error.max() * 1000`` after computing the distances.
   In the DexUni CPU run the largest error was about 2.1 mm. Use your
   own measurements when changing the targets.

.. dropdown:: Complete batch script

   .. literalinclude:: ../../../../scripts/tutorials/robotics/parallel.py
      :language: python

Continue to :doc:`robot manipulation <../manipulation/index>` or
:doc:`explore the arm workspace <../robot_workspace>`.
The :doc:`Streaming DAgger lesson <../advanced/streaming>` also evaluates
multiple goals in parallel.
