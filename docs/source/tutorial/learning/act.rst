Train a visual ACT policy
=========================

Use :doc:`the Python 3.12 ACT profile </guides/lerobot>`, official extensions and a rendering GPU. Record a small PushCube corpus before attempting full training.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   embodichain run-example learning/act/collect collect --smoke --episodes 4 --output tiny-data
   embodichain run-example learning/act/train --smoke --updates 20 --batch-size 2 --eval-every 10 --train-report tiny-data/report.json --output tiny-act

Read the result
---------------

Read the collection report before training. The policy conditions chunks of
commands on camera images and joint state. Check ``training_report.json`` and
the native LeRobot checkpoints. The short run checks data flow only.

Try it yourself
---------------

Compare the action dimension with the number of joint observations. There
are seven arm commands and one gripper command for nine joint measurements.
Full training requires fresh, qualified training and validation reports.

.. dropdown:: Complete source

   .. literalinclude:: ../../../../examples/learning/act/train.py
      :language: python

See :doc:`/guides/lerobot`, or continue to :doc:`../advanced/index` for online data streaming, DAgger and differentiable kinematics.
