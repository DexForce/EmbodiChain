Behavior cloning on CPU
========================

A joint is 0.4 radians short of its goal. An expert corrects 60% of the
remaining error per step but caps each command at 0.08 radians. Can a
network learn the cap just from observing the expert?

Run the experiment
------------------

From the repository root, choose a fresh directory for the checkpoint.

.. code-block:: bash

   python -m scripts.tutorials.learning.behavior_cloning --output bc-run

:download:`Download behavior_cloning.py <../../../../scripts/tutorials/learning/behavior_cloning.py>`
and run ``python behavior_cloning.py --output bc-run`` in the download directory.

Read the result
---------------

The model sees 100 fixed error and command pairs. For the held-out input
0.4, compare the initial command and learned command with **0.08 rad**.
Inspect ``bc-run/metrics.jsonl`` for the training loss and ``last.pt`` for
the saved learner. The simulator is never stepped in this experiment.

.. literalinclude:: ../../../../scripts/tutorials/learning/behavior_cloning.py
   :language: python
   :start-at: error = torch.linspace
   :end-before: policy = nn.Sequential
   :dedent: 4

Fit the policy
--------------

``SupervisedLearner`` connects the network, loss and optimizer.
``SupervisedTrainer`` draws minibatches from the fixed source and runs
the requested updates. Use the same probe before and after ``fit()``.

.. literalinclude:: ../../../../scripts/tutorials/learning/behavior_cloning.py
   :language: python
   :start-at: policy = nn.Sequential
   :end-before: if __name__
   :dedent: 4

Try it yourself
---------------

Repeat with ``--updates 10 --output short-run``. Try a negative error as
the probe. Does the sign change? Does the model always stay within the cap?
A small average error gives no guarantee about an individual command.

Next, add a visual input in :doc:`act` or learn from new states in
:doc:`../advanced/dagger`.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/learning/behavior_cloning.py
      :language: python
