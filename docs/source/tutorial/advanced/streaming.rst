Streaming DAgger
================

Can a learner use a label before it reaches the archive? Combine
:doc:`ods` and :doc:`dagger` to trace a label from the collecting policy
to its first optimizer update. Use the :doc:`Panda setup <index>`.

Run the experiment
------------------

.. code-block:: bash

   python -m scripts.tutorials.advanced.imitation streaming --output stream-run

To work outside the checkout, save
:download:`imitation.py <../../../../scripts/tutorials/advanced/imitation.py>`
and :download:`panda.py <../../../../scripts/tutorials/advanced/panda.py>`
in one directory. Run
``python imitation.py streaming --output stream-run`` in that directory.

The trainer owns the collector and stops the ODS worker when ``run()``
returns or raises. The lesson creates a separate Gym environment for
evaluation. Its ``with gym.make(...)`` block keeps it alive for the final
measurement and closes it afterwards.

Follow one group
----------------

Open ``stream-run/snapshots/events.jsonl`` and find three events.

#. ``snapshot`` records the frozen student sent to the worker.
#. ``archived`` records the delivered group. The learner can now sample
   the new data alongside earlier labels.
#. ``first_update`` identifies episode and frame pairs used for the first
   time. Compare its update number with the next archive event.

.. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
   :language: python
   :start-at: stream = StreamingDaggerCfg(
   :end-at: ).run()
   :dedent: 8

Try it yourself
---------------

Compare the final error and archive size with :doc:`dagger`. Each snapshot
allows up to 30 updates. Count distinct first uses. Does every archived
frame contribute to a gradient?

.. dropdown:: Why can some labels remain unused?

   Sampling may skip a frame. In addition, the final drain can archive a
   pending group after the last optimizer step. Check the printed drain
   count and compare it with the total of 192 labels.

The `Streaming DAgger example <https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/dagger/streaming/README.md>`__ extends this
idea to a three-joint reach with eight arenas and measured flange paths.
Next, :doc:`train through FK <fk>`.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
      :language: python
