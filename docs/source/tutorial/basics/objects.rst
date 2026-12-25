Work with objects
=================

Give two cubes and a ball the same horizontal speed. Which travels
farther in half a second? All three start at X = 0 in separate lanes.

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/objects.jpg" aria-label="The green cube slides and the yellow ball rolls past the rough red cube.">
       <source src="../../_static/tutorials/fundamentals/objects.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/objects.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.objects

:download:`Download objects.py <../../../../scripts/tutorials/basics/objects.py>`
and run ``python objects.py`` in the download directory.

Compare one property at a time
------------------------------

The green and red cubes have identical geometry and mass. Only the sliding friction
changes. The second pair shares the same mass and friction, but the ball
can roll. The table's friction coefficient is 0.1 in all three lanes.

Each entry in ``LANES`` specifies a name, shape, Y position, friction
coefficient and mass in kilograms. Follow the last two values into
``material_props`` and ``mass_props``.

.. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
   :language: python
   :start-at: LANES =
   :end-before: def main(
   :dedent: 0

Read the distances
------------------

Keep the handles returned by ``add_rigid_object()``. Use ``set_velocity()``
to give each body the same speed. Since all three start at X = 0, the
final X coordinate equals the distance travelled along the table.

.. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
   :language: python
   :start-at: sim.add_rigid_object(cfg=TABLE_CFG)
   :end-before: if __name__
   :dedent: 8

.. list-table:: One GPU run after 50 steps
   :header-rows: 1

   * - Object
     - Mass
     - Sliding friction
     - Travel
   * - Smooth cube
     - 0.10 kg
     - 0.05
     - 0.277 m
   * - Rough cube
     - 0.10 kg
     - 0.80
     - 0.041 m
   * - Ball
     - 0.10 kg
     - 0.80
     - 0.289 m

Compare the two cubes first. The rough cube slows down sooner.
Now compare it with the ball. Once the ball rolls, its contact point
slides very little, so it can continue moving across the table.

Friction describes sliding contact. Restitution describes rebound after
an impact. This experiment keeps the vertical drop at zero so you can
isolate sliding. Check :doc:`solver support <../../overview/sim/sim_manager/physics/index>`
before experimenting with bounce.

Try it yourself
---------------

Change the rough cube's friction from 0.80 to 0.05 in ``LANES``. Then
change the last value in that row from 0.10 to 0.20 kg. Which change has more effect on travel?

.. dropdown:: Check your prediction

   Matching the friction brings both distances to about **0.277 m**.
   The heavier cube also travelled 0.277 m in this run. Under sliding
   friction on a level table, doubling the mass also doubles the normal
   load. The resulting deceleration can stay nearly unchanged.

.. dropdown:: Complete code for objects.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
      :language: python

Next, :doc:`measure a cube in flight and reset its state <states>`.
