Learning Infrastructure
=======================

Embodied learning trains agents to act through a robot's observations and
actions. This section describes the learning infrastructure and its policy
training and evaluation workflows.
The :doc:`supervised_learning` layer composes model-owned objectives with shared
optimizer updates, data-source adapters, validation and checkpoint recovery.
Shared Torch models live in ``learning.models``; ``learning.layers`` composes
simulation-independent kinematics from ``compute.kinematics`` as reusable network
layers. For FK/IK usage, pose losses and gradient contracts, see
:doc:`differentiable_kinematics`.

.. figure:: /_static/report_figures/policy-dynamics-learning.svg
   :alt: Demonstrations and rollouts feed policy learning. Recorded transitions feed dynamics model learning for prediction, planning, and model-based reinforcement learning.
   :class: dark-light
   :target: ../../_static/report_figures/policy-dynamics-learning.svg
   :width: 100%

   Demonstrations and rollouts train policies. Recorded transitions train
   dynamics models for prediction, planning, and model-based policy updates.
   The DAgger path illustrates the workflow in Figure 17 of the technical
   report.

.. toctree::
   :maxdepth: 1

   supervised_learning
   /overview/rl/index
   differentiable_kinematics

Related Workflows
-----------------

Use the :doc:`/overview/gym/index` to define task observations, actions, and
rewards. For demonstration-based learning workflows, see
:doc:`/tutorial/data_expansion` and :doc:`/features/online_data` for collecting
and supplying training data. See :doc:`/guides/training_frameworks` to choose
between native trainers, :doc:`/guides/rlinf` for external RL and
:doc:`/guides/lerobot` for official ACT imitation learning.
