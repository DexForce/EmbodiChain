Predict motion across an impact
================================

Return to :doc:`the falling cube <../basics/scene>`. If you learn the
velocity change from ten steps in free flight, how far can you predict
before the model misses something important?

Run the experiment
------------------

.. code-block:: bash

   python -m scripts.tutorials.advanced.dynamics

Read the result
---------------

The CPU simulation supplies 41 measurements. Fit a constant change in
vertical speed from the first ten intervals. Starting at step 10, the
predictor uses only its own previous state. Compare both heights at
steps 15, 25 and 40.

.. literalinclude:: ../../../../scripts/tutorials/advanced/dynamics.py
   :language: python
   :start-at: delta_v = torch.diff
   :end-before: if step % 5
   :dedent: 4

The fitted acceleration is close to **−9.81 m/s²**. The simulated cube
settles near **0.425 m**. The predictor continues through the table
because its free-flight data contained no contacts.

Try it yourself
---------------

Clamp predicted height to the resting height and zero the downward speed
on impact. Where does the model still disagree with the simulation?
Compare with :ref:`the RigidFormer rollout <demo-prediction>` for a
learned model with more complex geometry.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/advanced/dynamics.py
      :language: python
