Explore multiphysics
====================

What can a single position tell you about a body that changes shape?
Watch the blue cloth drape over a rigid beam and the orange gel cube
compress as it hits the platform.

.. raw:: html

   <video controls muted playsinline preload="metadata" poster="../../_static/examples/featured/cloth.jpg" style="display:block;width:100%;border-radius:8px;margin-bottom:1rem" aria-label="A sewn cloth falls over a rigid beam and a gel cube compresses on impact">
     <source src="../../_static/examples/featured/cloth.mp4" type="video/mp4">
     <a href="../../_static/examples/featured/cloth.mp4">Open the recorded experiment</a>
   </video>

**Without a GPU**, pause the recording at impact. Compare the top and
bottom of the gel, then look at the centre and edges of the cloth.
You can complete the prediction below from the recorded measurements.

**With a CUDA GPU**, run the same scene using Newton's DexUniCHA solver.
The script needs no renderer or video encoder.

.. code-block:: bash

   python -m scripts.tutorials.basics.multiphysics

Measure a shape
---------------

A rigid beam keeps its dimensions. Its pose locates it in the arena.
For the cloth and gel, ``nodal_pos_w`` gives a world position for every
mesh node. Its shape is ``(arenas, nodes, 3)``. Take the highest Z minus
the lowest Z within each arena.

.. literalinclude:: ../../../../scripts/tutorials/basics/multiphysics.py
   :language: python
   :pyobject: vertical_span

The cloth starts flat. Its vertical span grows as its edges fall past
the beam. The gel's span first decreases on impact and then recovers.
Sample every step to catch the shortest height. This measures the vertical
extent, which also depends on orientation. The gallery demo samples every
other step after the first, so its reported minimum can be higher.

.. literalinclude:: ../../../../scripts/tutorials/basics/multiphysics.py
   :language: python
   :pyobject: measure

This scene uses a 60 Hz physics clock. After 180 steps the reset restores
the gel's node positions while the counter stays at 180.

Try it yourself
---------------

The gel has a side length of 110 mm. Double Young's modulus from 12,000 to
24,000 Pa. Will its minimum height increase or decrease?

.. code-block:: bash

   python -m scripts.tutorials.basics.multiphysics --youngs 24000

.. dropdown:: Compare two measured runs

   With the same mesh and drop, the minimum height rose from **96.2 mm**
   to **106.3 mm**. The stiffer cube compressed less. The cloth's final
   vertical span stayed near **143 mm**. Use the direction of change as
   your check, since readings can vary across hardware and solver versions.

.. dropdown:: Complete code for multiphysics.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/multiphysics.py
      :language: python

.. dropdown:: How the demo builds the shared scene

   .. literalinclude:: ../../../../examples/sim/dexunicha/cloth_and_gel.py
      :language: python
      :pyobject: add_cloth_and_gel

Explore :doc:`cloth meshes <../create_cloth>` and
:doc:`volume meshes <../create_softbody>`, or
:doc:`record the full demonstration </examples/cloth>`.
For a different path, :doc:`choose your next project <../index>`.
