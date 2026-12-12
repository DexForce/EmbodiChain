Reinforcement Learning
======================

EmbodiChain trains policies from task rewards. Choose a training path based on
the environment and how the policy update uses its rollouts.

.. _rl-training-paths:
.. _architecture-diagram-example:

Training Paths
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Aspect
     - :doc:`model_free`
     - :doc:`model_based`
   * - Rollout
     - Sample trajectories with forward environment steps.
     - Predict trajectories with a differentiable transition and reward.
   * - Policy update
     - PPO and GRPO estimate gradients from sampled experience.
     - APG and APG Actor-Critic backpropagate return through the rollout.
   * - Environment
     - A simulator task in ``trainer.gym_config`` or a registered
       ``trainer.learning_env``.
     - A differentiable ``trainer.learning_env`` with graph-preserving
       actions, transitions, and rewards.

.. _example:
.. _policy-evaluation:
.. _training-components:
.. _see-also:

Train and Evaluate
------------------

* :doc:`/tutorial/rl` covers recipe configuration, launch, and checkpoint recovery.
* :doc:`/guides/policy_evaluation` covers evaluating a saved policy in simulation.
* :doc:`/resources/task/index` lists runnable deployments and task-specific metrics.

See the :doc:`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
for policy, collector, buffer, and trainer interfaces.

.. toctree::
   :maxdepth: 1
   :hidden:

   model_free
   model_based
