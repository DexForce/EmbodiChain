Learn from corrections with DAgger
===================================

What should the expert do when the student takes the arm to an unfamiliar
state? Dataset Aggregation (DAgger) labels the state actually visited.
Use the :doc:`Panda setup <index>` and keep the label budget fixed.

Compare two collection rules
----------------------------

.. code-block:: bash

   python -m scripts.tutorials.advanced.imitation bc --output offline
   python -m scripts.tutorials.advanced.imitation standard --output rounds

To work outside the checkout, save
:download:`imitation.py <../../../../scripts/tutorials/advanced/imitation.py>`
and :download:`panda.py <../../../../scripts/tutorials/advanced/panda.py>`
in one directory. Run the same commands with ``python imitation.py`` in place of
``python -m scripts.tutorials.advanced.imitation``.

Behavior cloning (BC) gathers all expert trajectories before fitting.
DAgger alternates between collection and training. The probability that
the teacher drives falls from 1 to 0.5 to 0 over three rounds.
The teacher still labels every step in the last round.

Read the feedback rule
----------------------

.. literalinclude:: ../../../../scripts/tutorials/advanced/panda.py
   :language: python
   :pyobject: Servo.label

Column zero holds the measured joint error. The other seven columns
provide reference angles. Compare the bounded correction with
:doc:`../learning/supervised`. The robot expects absolute drive targets,
so the teacher adds the correction to the measured angle.

Train in rounds
---------------

``DaggerTrainer`` collects a group of episodes, adds the expert labels to
the dataset, then updates the student. The next round runs the new policy.

.. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
   :language: python
   :start-at: cfg = DaggerCfg(
   :end-at: DaggerTrainer(cfg,
   :dedent: 8

Try it yourself
---------------

Compare the count of frames **after a student action** and the mean
absolute error on the same four held-out goals. Both runs collect 192
labels. How many frames in a 16-step episode can follow a student action?

.. dropdown:: Check your reasoning

   The first observation comes from reset. At most 15 frames per episode
   have a previous student command. BC has zero such frames. The count
   measures exposure to student decisions. Use the held-out error to
   judge performance separately.

Continue with :doc:`streaming` to overlap collection and training.

.. dropdown:: Panda environment and expert

   .. literalinclude:: ../../../../scripts/tutorials/advanced/panda.py
      :language: python

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
      :language: python
