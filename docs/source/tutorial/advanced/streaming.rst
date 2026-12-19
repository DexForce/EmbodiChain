Streaming DAgger
================

When the learner finishes an update, which policy generated its data?
Combine :doc:`ods` and :doc:`dagger` and trace one label from
the producer to its first optimizer step. Use the :doc:`lab setup <index>`
and a new output directory.

Run the comparison
------------------

.. code-block:: bash

   embodichain run-example learning/dagger/streaming --output panda-run --open

Or :doc:`explore the recorded dashboard </examples/streaming>`. Select arena
one, choose update 48, and press **Play**. Compare the target gap before and
after training. The animation shows measured link origins. The score
counts all eight held-out flange positions within 25 mm after 24 steps.

Follow one group
----------------

#. At version 0, the teacher drives the first group. Training waits for it.
#. Each later version can produce one group while the learner samples
   archived history. After 48 updates the learner must refresh the snapshot.
#. Read ``streaming/snapshots/events.jsonl`` below your output directory.
   A snapshot identifies the frozen policy. An archive event identifies
   an ODS generation. A first-update event lists distinct episode/frame pairs.

.. literalinclude:: ../../../../examples/learning/dagger/streaming/__main__.py
   :language: python
   :start-at: result = StreamingDaggerTrainer(
   :end-at: ).run()
   :dedent: 8

Try it yourself
---------------

Switch between Offline BC, Standard DAgger and Streaming DAgger. At the
same update count, compare archive size and final error. Repeat with
``--mode streaming --updates-per-group 12`` in a fresh directory.

.. dropdown:: Why can some labels remain unused?

   Training can finish before the last group arrives. Draining commits
   it to storage with no further optimizer steps. Even earlier labels
   might never be drawn. Check ``drained`` and ``first_uses`` in
   ``report.json``. The streaming checkpoint supports warm start, not an
   exact restart of a live producer.

Next, move from online data loops to differentiable models in :doc:`train through FK <fk>`.
