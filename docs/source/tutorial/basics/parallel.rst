Simulate in parallel
====================

Four cubes share a clock. Give each a different starting height, measure
when it reaches the table and reset only arenas 1 and 3.

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/parallel.jpg" aria-label="Four arenas advance together, then only arenas one and three reset.">
       <source src="../../_static/tutorials/fundamentals/parallel.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/parallel.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.parallel

:download:`Download parallel.py <../../../../scripts/tutorials/basics/parallel.py>`
and run ``python parallel.py`` in the download directory.

Create four arenas
------------------

Set ``num_envs=4`` in ``SimulationManagerCfg``. Declare the table and cube
once. The manager creates one copy of each body in every arena. Keep the
contact parameters from :doc:`scene` so only the release heights differ.

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: sim_cfg = SimulationManagerCfg(
   :end-at: sim.prepare()
   :dedent: 4

Write one height per row
------------------------

The four starting heights are 0.50, 0.60, 0.70 and 0.80 m. The pose tensor
has shape ``(4, 7)``. Change only column 2, leaving X, Y and the quaternion
intact. ``set_local_pose()`` applies all four rows in one call. Changing
``arena_space`` leaves these local heights unchanged.

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: poses = cube.get_local_pose()
   :end-at: cube.set_local_pose(poses)
   :dedent: 8

Read the trajectories
---------------------

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: threshold = TABLE_Z
   :end-before: reset_rows =
   :dedent: 8

.. figure:: /_static/tutorials/drop_heights.svg
   :alt: Measured heights approach 0.425 metres in order of increasing release height.
   :width: 100%

   Each curve follows one row of the position tensor up to its first crossing.

The script records the first step when the centre is within 1 mm of the
resting height or lower. This height threshold approximates touchdown.
The ``arrival == -1`` mask prevents later steps from overwriting that first
reading. A GPU run gave **[13, 19, 24, 28]**.

Try it yourself
---------------

All four cubes settle near 0.425 m. Predict the result of resetting rows
1 and 3. Will row 3 return to 0.80 m?

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: reset_rows =
   :end-before: if __name__
   :dedent: 8

.. dropdown:: Check your prediction

   The result is approximately **[0.425, 0.600, 0.425, 0.600] m**.
   This script sets the initial height to 0.60 m in ``CUBE_CFG``.
   Writing a new pose after preparation changes the live state only.
   Change ``reset_rows`` to ``[0, 2]`` and check the two rows that moved.

.. dropdown:: Complete code for parallel.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
      :language: python

Continue to :doc:`joints` or use the same row layout to
:doc:`control four robot arms <../robotics/parallel>`.
