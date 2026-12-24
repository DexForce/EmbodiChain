Cloth and gel with DexUniCHA
============================

What can a single position tell you about a body that changes shape?
Watch the teal cloth drape over a rigid beam and the red gel cube
compress as it hits the platform.

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/advanced/multiphysics.jpg" aria-label="A sheet drapes over a beam while a gel cube lands on a rigid surface.">
       <source src="../../_static/tutorials/advanced/multiphysics.mp4" type="video/mp4">
       <a href="../../_static/tutorials/advanced/multiphysics.mp4">Watch the simulation</a>
     </video>
   </div>

**Without a GPU**, pause the recording at impact. Compare the top and
bottom of the gel, then look at the centre and edges of the cloth.
You can complete the prediction below from the recorded measurements.

**With a CUDA GPU**, run the same scene using Newton's DexUniCHA solver.
The script needs no renderer or video encoder.

.. code-block:: bash

   python -m scripts.tutorials.advanced.multiphysics

:download:`Download multiphysics.py <../../../../scripts/tutorials/advanced/multiphysics.py>`
and run ``python multiphysics.py`` in the download directory.

Choose the solver
-----------------

The :doc:`ball and cloth experiment <../basics/cloth_contact>` uses the
``composed`` kernel for rigid and deformable contact. This experiment uses
``cha`` for a cloth panel with directional stretch and bending properties,
a tetrahedral gel cube and rigid supports. Select it in ``NewtonPhysicsCfg``
and set the contact parameters before constructing the simulation.

.. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
   :language: python
   :pyobject: physics_config

Build the scene
---------------

The script builds a single sheet from triangles and a solid cube from
tetrahedra. The beam and platform are ordinary static rigid bodies.
The local ``cloth_model()`` and ``gel_model()`` functions generate mesh
geometry. In ``build_scene()``, pass each model to
``sim.add_deformable_object()`` before calling ``sim.prepare()``.

.. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
   :language: python
   :start-at: cloth = sim.add_deformable_object(
   :end-at: return cloth, gel
   :dedent: 4

Measure a shape
---------------

A rigid beam keeps its dimensions. Its pose locates it in the arena.
For the cloth and gel, ``nodal_pos_w`` gives a world position for every
mesh node. Its shape is ``(arenas, nodes, 3)``. Take the highest Z minus
the lowest Z within each arena.

.. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
   :language: python
   :pyobject: vertical_span

The cloth starts flat. Its vertical span grows as its edges fall past
the beam. The gel's span first decreases on impact and then recovers.
Sample every step to catch the shortest height. This measures the vertical
extent, which also depends on orientation.

.. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
   :language: python
   :start-at: sim_cfg = SimulationManagerCfg(
   :end-before: if __name__
   :dedent: 4

This scene uses a 60 Hz physics clock. After 180 steps the reset restores
the gel's node positions while the counter stays at 180.

Try it yourself
---------------

The gel has a side length of 110 mm. Double Young's modulus from 12,000 to
24,000 Pa. Will its minimum height increase or decrease?

.. code-block:: bash

   python -m scripts.tutorials.advanced.multiphysics --youngs 24000

.. dropdown:: Compare two measured runs

   With the same mesh and drop, the minimum height rose from **96.2 mm**
   to **106.3 mm**. The stiffer cube compressed less. The cloth's final
   vertical span stayed near **141 mm**. Use the direction of change as
   your check, since readings can vary across hardware and solver versions.

.. dropdown:: Complete code for multiphysics.py

   .. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
      :language: python

.. dropdown:: How to build the rigid supports, cloth and gel

   .. literalinclude:: ../../../../scripts/tutorials/advanced/multiphysics.py
      :language: python
      :pyobject: build_scene

.. dropdown:: Record this experiment

   With the :doc:`recording dependencies <../basics/index>` installed, run
   the following command from a checkout.

   .. code-block:: bash

      python -m docs.scripts.record_fundamentals cha --output recordings

Explore :doc:`cloth meshes <../create_cloth>` and
:doc:`volume meshes <../create_softbody>`, or inspect the
`DexUniCHA sewn-panel example <https://github.com/DexForce/EmbodiChain/blob/main/examples/sim/dexunicha/README.md>`__.
For a different path, :doc:`choose your next project <../index>`.
