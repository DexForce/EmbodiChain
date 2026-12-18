Learned dynamics and physical rollout
=====================================

How far can a model predict after the last measured frame? Start with
the :doc:`RigidFormer comparison </examples/streaming>` and look at the
left and right spheres around a collision.

Reproduce the comparison
------------------------

Install the RigidFormer extra on a CUDA host with camera rendering and
FFmpeg. Use an empty output directory. This exercise loads published
weights and a small geometry subset.

.. code-block:: bash

   embodichain run-example learning/rigidformer prepare --dataset movi_sphere --assets all --limit-per-split 1
   embodichain run-example learning/rigidformer demo --headless --output sphere-run

Read the result
---------------

Newton advances the left scene. The model observes four samples, then
rolls out freely on the right. Its visual objects do not collide with
the physical scene. Compare ``rollout.mp4`` and the final-frame centre
error in ``summary.json``.

Try it yourself
---------------

Repeat the second command with ``--frames 25`` and a new output path.
Compare the error at the two horizons. Are the largest discrepancies
near a contact? A single scene cannot establish average accuracy.
See :doc:`/resources/models/neural_dynamics/rigidformer` to train or evaluate
on a larger corpus.
