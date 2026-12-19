Drop a cube on a table
======================

Build a static support and a dynamic object, then measure their contact height.

Install the :doc:`core SDK </quick_start/install>`.

**Expected result** — The centre starts at 0.60 m and settles near 0.425 m.

Run the lesson
--------------

Run from the repository root:

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

How it works
------------

The surface is at 0.40 m. The cube is 5 cm tall, so its centre rests half a side above the surface. Declare bodies before ``prepare()``. One hundred 10 ms updates advance one second of simulated time.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :pyobject: add_tabletop

The table and cube are declarations until you call ``prepare()``. Read the
local Z coordinate before and after stepping. Always release the simulation
in a ``finally`` block, including when an exercise raises an exception.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :pyobject: main

Try it yourself
---------------

Double the initial clearance in ``init_pos``. Predict which of the two heights changes.

.. dropdown:: Check your prediction

   The initial height changes. The support and cube dimensions still set the resting height.

.. dropdown:: Complete code for scene.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
      :language: python

Next, :doc:`mount and control the arm <control>`.
