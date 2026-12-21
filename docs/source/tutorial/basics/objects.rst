Work with objects
=================

Give two cubes and a ball the same horizontal speed. Which travels
farther in half a second? All three start at X = 0 in separate lanes.

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls muted playsinline preload="none" poster="../../_static/tutorials/fundamentals/objects.jpg" aria-label="The green cube slides and the yellow ball rolls past the rough red cube.">
       <source src="../../_static/tutorials/fundamentals/objects.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/objects.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.objects

Compare one property at a time
------------------------------

The green and red cubes have identical geometry and mass. Only the sliding friction
changes. The second pair shares the same mass and friction, but the ball
can roll. The table's friction coefficient is 0.1 in all three lanes.

.. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
   :language: python
   :pyobject: add_bodies

The shape determines the collision surface. ``mass_props`` sets the mass in
kilograms, and ``material_props`` describes how the surface interacts with
other objects. The same code can declare a cube or a sphere.

.. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
   :language: python
   :pyobject: add_body

Read the distances
------------------

.. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
   :language: python
   :start-at: def launch(
   :end-before: if __name__ == "__main__":

.. list-table:: One CPU run after 50 steps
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

Change the rough cube's friction to 0.05. Then repeat with
``mass=0.20`` on that cube alone. Which change has more effect on travel?

.. dropdown:: Check your prediction

   Matching the friction brings both distances to about **0.277 m**.
   The heavier cube also travelled 0.277 m in this run. Under sliding
   friction on a level table, doubling the mass also doubles the normal
   load. The resulting deceleration can stay nearly unchanged.

.. dropdown:: Complete code for objects.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/objects.py
      :language: python

Next, :doc:`measure a cube in flight and reset its state <states>`.
