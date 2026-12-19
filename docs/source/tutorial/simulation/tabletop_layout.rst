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

Continue with :doc:`../data/expansion` or run ``embodichain run-example expansion/scene_layout --output layout-demo`` with GPU rendering for a visual comparison.
