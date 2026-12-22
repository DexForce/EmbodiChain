Predict a sequence with visual ACT
===================================

An Action Chunking Transformer (ACT) sees a single image and predicts
several future commands. Which axis represents time? Use the
:doc:`LeRobot ACT environment </guides/lerobot>`. This CPU exercise uses
synthetic inputs and random initial weights, so it needs no dataset or
pretrained backbone download.

Run the experiment
------------------

.. code-block:: bash

   python -m scripts.tutorials.learning.act --chunk 4

:download:`Download act.py <../../../../scripts/tutorials/learning/act.py>`
and run ``python act.py --chunk 4`` in the download directory.

Read the result
---------------

Each of four images contains a bright stripe at a different horizontal
position. The cursor starts at zero. The label interpolates from there
to the stripe in four equal steps. The first target ends at **−0.75**.

.. literalinclude:: ../../../../scripts/tutorials/learning/act.py
   :language: python
   :start-at: times = torch.arange
   :end-before: policy = ACTPolicy
   :dedent: 4

The predicted shape is ``(4, 4, 1)`` for four images, four future times
and one coordinate. Five updates exercise training and decoding. Compare
the printed prediction to the target before judging how well it learned.

Use ``predict_action_chunk()`` to inspect all predicted times together.
Index zero selects the first image. The last index selects the single
action coordinate.

.. literalinclude:: ../../../../scripts/tutorials/learning/act.py
   :language: python
   :start-at: policy.eval()
   :end-before: if __name__
   :dedent: 4

Try it yourself
---------------

Change ``--chunk`` to 8. Which axis doubles? Which value at the end of
the target stays fixed? The controller can still request a new image
after just one step because ``n_action_steps`` is 1.

Continue to :doc:`../advanced/index` to collect labels online.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/learning/act.py
      :language: python
