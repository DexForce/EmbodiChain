Learn from corrections with DAgger
==================================

What should the expert do if the student takes the arm to a state absent
from the original demonstrations? Dataset Aggregation (DAgger) asks the
expert to label each state the student actually visits.

Compare two collection rules
----------------------------

Use the :doc:`Panda lab setup <../advanced/index>`. Both commands train
the same network with the same budget on eight independent reach targets.

.. code-block:: bash

   embodichain run-example learning/dagger/streaming --mode bc --output offline --open
   embodichain run-example learning/dagger/streaming --mode standard --output rounds --open

Offline BC collects every expert trajectory before fitting. Standard DAgger
freezes the student each round, mixes expert and student actions, adds all
new labels to history, then trains on that history. The expert action
probability drops from 1 to 0.5 to 0. Even at zero it still supplies labels.

Read the feedback rule
----------------------

.. literalinclude:: ../../../../examples/learning/dagger/streaming/_reach.py
   :language: python
   :pyobject: Servo.label

The first three observation columns contain the joint errors. A bounded
correction drives the arm toward the sampled posture. This teacher can
respond to a deviation because it sees the latest measured state.

Try it yourself
---------------

Compare **After student** in the two final rows. It counts frames reached
after at least one student action in that episode. Predict the count for BC.
Then inspect the error after 48 updates and after 240. Does more interactive
data always imply a smaller error on these eight goals?

.. dropdown:: Check your reasoning

   BC has zero student-prefix frames. For DAgger, ``beta=0`` gives 23
   such frames per 24-step episode. The first frame still starts at reset.
   Evaluate performance separately on the same held-out targets.

.. dropdown:: Minimal CPU version without robot assets

   .. code-block:: bash

      embodichain run-example learning/dagger/standard --rounds 2 --output point-run

   The numerical point environment isolates drift correction. Inspect
   ``point-run/summary.json`` and compare the accumulated labels across rounds.

   .. literalinclude:: ../../../../examples/learning/dagger/standard.py
      :language: python
      :pyobject: AnalyticExpert.label

Next, :doc:`overlap collection with training <../advanced/streaming>`.
