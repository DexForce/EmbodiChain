Behavior cloning on CPU
========================

Learn to predict a recorded action from recent observations. This CPU lab
uses fixed synthetic sequences and the supervised trainer. In behavior
cloning (BC), the labels come from states already in the dataset.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   embodichain run-example learning/sl_data_source --encoder bc --output bc-run

Read the result
---------------

Read the final loss and check for ``last.pt`` after 20 updates. The encoder
flattens two observations for the network. Only the targets may use future
actions. The loss mask excludes padding.

.. literalinclude:: ../../../../examples/learning/sl_data_source/__main__.py
   :language: python
   :start-at: def encode_bc
   :end-before: bridge = SequenceBatchSource

Try it yourself
---------------

Switch to ``--encoder transition --output transition-run``. Identify where the
current action enters the input and the next observation becomes the label.
The two losses measure different quantities.

.. dropdown:: Complete source

   .. literalinclude:: ../../../../examples/learning/sl_data_source/__main__.py
      :language: python

Next, try :doc:`act` with visual input or :doc:`../advanced/dagger` for interactive
imitation learning. To run offline BC on the Panda arm, see
:doc:`the comparison </examples/streaming>`.
