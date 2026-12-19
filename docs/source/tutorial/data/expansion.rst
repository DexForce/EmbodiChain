Expand a UR5 demonstration
==========================

Use a checkout with the official extensions, DexSim and LeRobot. Compare an unchanged grasp with one collection strategy.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   python scripts/tutorials/expansion/ur5_pick_place/collect.py reference --output variants
   python scripts/tutorials/expansion/ur5_pick_place/collect.py scene_first --output variants

Read the result
---------------

Open ``variants/scene_first/collection/expansion.json``. The first operator
changes object poses while the second also varies the grasp. Count committed
episodes separately for each. A sampled candidate can fail during execution.

Try it yourself
---------------

Run the second command with ``robot_first``. Compare the number of attempts
needed to fill the same quota. Check the saved expansion YAML before attributing
the difference to a changed workspace.

.. dropdown:: Complete source

   .. literalinclude:: ../../../../scripts/tutorials/expansion/ur5_pick_place/collect.py
      :language: python

Continue with :doc:`../advanced/ods` to supply online batches, inspect the :doc:`expansion demo </examples/expansion>`, or trace a scripted GenSim run in :doc:`/guides/gensim_scripted_deployment`.
