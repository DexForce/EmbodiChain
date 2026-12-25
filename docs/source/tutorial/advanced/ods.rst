Stream expert demonstrations with ODS
======================================

How can four arenas supply twelve episodes through an eight-slot buffer?
Use the :doc:`Panda setup <index>`. The Online Data System (ODS) runs
the simulator in a separate process. Each arena receives a different
base-joint target. The other six joints keep their home commands.

Run the experiment
------------------

.. code-block:: bash

   python -m scripts.tutorials.advanced.imitation ods --output online-bc

To work outside the checkout, save
:download:`imitation.py <../../../../scripts/tutorials/advanced/imitation.py>`
and :download:`panda.py <../../../../scripts/tutorials/advanced/panda.py>`
in one directory. Run
``python imitation.py ods --output online-bc`` in that directory.

Follow one batch
----------------

The producer publishes four episodes at a time. Each contains 16 control
steps. A record pairs an eight-value observation with a seven-joint action.
The consumer archives the records and frees the ring slots for reuse.

.. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
   :language: python
   :pyobject: online

Look for ``buffer_size=2 * panda.ARENAS``. Four arenas write one episode
each, so the ring has space for two groups. The importable ``build_worker``
function restores the student snapshot in the producer process.

.. dropdown:: How the worker loads the student

   .. literalinclude:: ../../../../scripts/tutorials/advanced/panda.py
      :language: python
      :pyobject: build_worker

Read the result
---------------

Look for **192 archived labels** (3 × 4 × 16) and **90 updates**.
The expert drives every step. The count of frames after a student action
should be zero even while the student is training.

Try it yourself
---------------

Inspect ``online-bc/snapshots/events.jsonl``. Count the ``archived``
events. Why can the last group reach disk after training finishes?
Continue with :doc:`dagger` to let the student act, or review
:doc:`/features/ods/configuration` for buffer sizing.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/advanced/imitation.py
      :language: python
