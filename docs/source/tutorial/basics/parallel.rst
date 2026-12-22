Simulate in parallel
====================

Four cubes share a clock. Give each a different starting height, measure
when it reaches the table and reset only arenas 1 and 3.

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls muted playsinline preload="none" poster="../../_static/tutorials/fundamentals/parallel.jpg" aria-label="Four arenas advance together, then only arenas one and three reset.">
       <source src="../../_static/tutorials/fundamentals/parallel.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/parallel.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.parallel

One row per arena
-----------------

``make_sim(count=4)`` repeats the same scene four times. Keep the contact
settings from :doc:`scene` and vary only the release height. Each row of
``poses`` is local to its own arena. Write all four heights at once with
``poses[:, 2]``. Changing the spacing between arenas leaves these heights
unchanged.

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: def set_heights(
   :end-before: if __name__ == "__main__":

Read the trajectories
---------------------

.. figure:: /_static/tutorials/drop_heights.svg
   :alt: Measured heights approach 0.425 metres in order of increasing release height.
   :width: 100%

   Each curve follows one row of the position tensor up to its first crossing.

The script records the first step when the centre is within 1 mm of the
resting height or lower. This height threshold approximates touchdown.
The ``arrival == -1`` mask prevents later steps from overwriting that first
reading. A CPU run gave **[13, 19, 24, 28]**.

Try it yourself
---------------

All four cubes settle near 0.425 m. Predict the result of resetting rows
1 and 3. Will row 3 return to 0.80 m?

.. dropdown:: Check your prediction

   The result is approximately **[0.425, 0.600, 0.425, 0.600] m**.
   The declaration in :doc:`scene` sets every starting height to 0.60 m.
   Writing a new pose after preparation changes the live state only.
   Change ``reset_rows`` to ``[0, 2]`` and check the two rows that moved.

.. dropdown:: Complete code for parallel.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
      :language: python

Continue to :doc:`multiphysics` or use the same row layout to
:doc:`control four robot arms <../robotics/parallel>`.
