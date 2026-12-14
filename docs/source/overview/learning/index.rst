Learning Infrastructure
=======================

EmbodiChain uses simulated interactions to train policies and dynamics models.
The same task can supply expert demonstrations, sampled policy rollouts, or
recorded state transitions, depending on the learning objective.

.. figure:: /_static/report_figures/policy-dynamics-learning.svg
   :alt: Expert demonstrations and sampled rollouts train policies. Recorded transitions train a dynamics model. Analytic policy gradients flow through a differentiable rollout to the policy.
   :class: dark-light
   :target: ../../_static/report_figures/policy-dynamics-learning.svg
   :width: 100%

   Policy and dynamics learning in EmbodiChain (technical report, Figure 17).
   Recorded transitions supervise dynamics fitting. The purple arrow shows
   the :doc:`APG path </overview/rl/model_based>`, where gradients flow through
   a differentiable rollout to the policy.

Learning Workflows
------------------

* **Imitation learning** fits a policy to expert actions. Use
  :doc:`/tutorial/data_expansion` to generate offline demonstrations or
  :doc:`/features/online_data` to stream expert labels during training.
* **Model-free reinforcement learning** uses sampled rewards to update a
  policy with PPO or GRPO. See :doc:`/overview/rl/model_free`.
* **Model-based reinforcement learning** uses a transition model to roll out
  the effects of policy actions. See :doc:`/overview/rl/model_based` for
  policy updates through known or learned differentiable transitions.
* **Dynamics model learning** fits action-conditioned state predictions to
  recorded transitions. See :ref:`learning-dynamics-models`.

.. _learning-dynamics-models:

Dynamics Model Learning
-----------------------

A controlled transition pairs the measured state, the applied control, and
the next state recorded before reset. Keep joint order, coordinate frames,
units, and control intervals consistent between data collection and model
rollout. One-step training predicts from a measured state. Autoregressive
training feeds each prediction into the next step and measures how errors
accumulate across an episode window.

:doc:`supervised_learning` provides shared optimization, validation, and
checkpoints for model-specific objectives. The
:doc:`neural dynamics catalog </resources/models/neural_dynamics/index>` links
model architectures and fitting recipes. A fitted model can score candidate
actions in a forward planner such as
:doc:`LeWM </resources/models/neural_dynamics/lewm>`, or serve as the
differentiable transition for APG when its adapter preserves gradients.

.. toctree::
   :maxdepth: 1
   :hidden:

   supervised_learning
   /overview/rl/index
   differentiable_kinematics

Related Workflows
-----------------

Use the :doc:`/overview/gym/index` to define task observations, actions, and
rewards. See :doc:`differentiable_kinematics` for the reusable FK, IK, and
retiming layers. The :doc:`/guides/training_frameworks` guide covers native
trainers, :doc:`/guides/rlinf` for external RL, and :doc:`/guides/lerobot` for
training from demonstrations.
