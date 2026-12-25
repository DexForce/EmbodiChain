Change a layout and measure it
==============================

Use a checkout with Newton to compare two seeded layouts. This exercise needs no image service.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   python scripts/tutorials/scene/tabletop_recipe.py --seed 7 --output layout7.json

Read the result
---------------

The recipe fixes the bins and samples six parts. After gravity settles the
objects, the script measures their actual footprints and restores a snapshot.
Look for true values of ``stable``, ``measured_xy_layout_valid`` and ``state_restored``.

Try it yourself
---------------

Repeat with seed 8 and a different output file. Compare variant IDs and checks. A valid layout alone says nothing about arm reachability.

.. dropdown:: Complete source

   .. literalinclude:: ../../../../scripts/tutorials/scene/tabletop_recipe.py
      :language: python

Randomize a group of objects
----------------------------

To vary an exported scene, run the grouped randomization script. It
loads the policy from ``scripts/tutorials/scene/shared_scene_randomization.yaml``
and reports the number of saved layouts and pose changes per layout.

.. code-block:: bash

   python -m scripts.tutorials.scene.grouped_scene_randomization --preview

Inspect the variants in Viser and press Ctrl+C to stop. Omit ``--preview``
to save the layouts without starting a viewer. To vary an expert
demonstration, continue with :doc:`../data/expansion`.

.. _tabletop-usd:

.. dropdown:: Import or export a USD scene

   Use ``scripts/tutorials/sim/export_usd.py`` and
   ``scripts/tutorials/sim/import_usd.py`` to exchange scenes.
   The G1 walkthrough in ``scripts/tutorials/sim/import_g1_usd.py`` uses
   Default physics to preserve four closed gripper joints.
