Train through forward kinematics
================================

Can a network predict joint angles when its loss sees only the position
of the tool? Use the official Panda assets and run on CPU.

Run the experiment
------------------

.. code-block:: bash

   python -m scripts.tutorials.advanced.fk

:download:`Download fk.py <../../../../scripts/tutorials/advanced/fk.py>`
and run ``python fk.py`` in the download directory.

Trace the gradient
------------------

Generate reachable targets by evaluating forward kinematics (FK) near
the home posture. The predictor maps desired tool displacement to seven
joint corrections. The same fixed FK layer maps those angles back to
Cartesian coordinates.

.. literalinclude:: ../../../../scripts/tutorials/advanced/fk.py
   :language: python
   :start-at: q = home +
   :end-at: optimizer.step()
   :dedent: 8

The optimizer sees 128 targets. The other 32 provide a held-out distance
in millimetres. Compare step 0 and step 100. Gradients pass through the
kinematic chain to the predictor while the robot geometry stays fixed.

Try it yourself
---------------

Halve the allowed joint correction in the expression for ``q``. Do all
targets remain reachable? Explain why matching a tool position need not
recover the original seven angles.

Continue with :doc:`dynamics` or explore the
`differentiable retiming example <https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/differentiable_toppra/README.md>`__.

.. dropdown:: Complete lesson

   .. literalinclude:: ../../../../scripts/tutorials/advanced/fk.py
      :language: python
