Stream expert data with ODS
===========================

Can a learner consume more trajectories than fit in memory at once?
Online Data Streaming (ODS) lets a simulator publish complete groups of
episodes to a learner. Keep the expert in control throughout this experiment
so you can study delivery independently of the student policy.

1. Generate
-----------

Use the :doc:`lab setup <index>` and run the expert-only mode.

.. code-block:: bash

   embodichain run-example learning/dagger/streaming --mode ods --output online-bc --open

The worker simulates eight arms. Each records 24 pre-action states and
seven joint targets per episode. Predict the number of labels per group.

2. Consume a group
------------------

.. literalinclude:: ../../../../examples/learning/dagger/streaming/__main__.py
   :language: python
   :pyobject: online

The engine holds two groups. Each row reserves one extra simulation
step so Gym cannot reset the arm before we read the final pose. Only
24 frames are valid. The collector copies valid records to a cumulative
dataset and acknowledges the group **after** committing it. The worker
can then reuse those rows.

3. Check training
-----------------

In the dashboard, compare **Labels in archive** with **Used for learning**.
At the chosen update, compare episodes produced with the 16 ring slots.
The learner samples 64 labels per update from all archived history. A label
may appear in many batches. Check the receipt directly.

.. code-block:: python

   import json
   from pathlib import Path

   run = json.loads(Path("online-bc/report.json").read_text())["runs"]["ods"]
   print(run["generations"], run["published"], run["used"], run["drained"])

Try it yourself
---------------

Rerun with ``--groups 3 --updates-per-group 12`` in a new directory.
Which count can you predict exactly? What changes if the producer falls behind?

.. dropdown:: Check your reasoning

   Each group has 192 labels. Three groups yield 576, even though the ring
   holds only 16 episodes. Count distinct training frames using the first-use
   events. At the update cap, training waits for the pending group. A final
   drain may archive samples after the last update.

Continue with :doc:`../learning/dagger`. See :doc:`/features/online_data`
for raw batch sampling and :doc:`/features/ods/configuration` for sizing.
