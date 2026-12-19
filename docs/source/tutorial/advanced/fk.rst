Train through forward kinematics
================================

Use the official extensions on CPU. From a checkout install the viewer dependencies, then fit a joint predictor with pose supervision.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   python -m pip install -r examples/learning/differentiable_fk/requirements.txt
   embodichain run-example learning/differentiable_fk/learn_pose_reaching --device cpu --smoke --output fk-run
   embodichain run-example learning/differentiable_fk/view_pose_reaching --run fk-run --port 8104

Read the result
---------------

Open http://127.0.0.1:8104. Compare the blue initial posture with the green
prediction for the same target. FK maps joint predictions to a tool pose.
Pose loss sends gradients back to the predictor while robot geometry stays fixed.

Try it yourself
---------------

Move the target and inspect the position error. Repeat training without
``--smoke`` in a fresh directory. Compare held-out errors, since the short
20-update run only checks the training path.

.. dropdown:: Complete source

   .. literalinclude:: ../../../../examples/learning/differentiable_fk/learn_pose_reaching.py
      :language: python

Compare the :doc:`differentiable retiming demo </examples/retiming>`, where the optimized variables are path nodes.
