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
     - Roll out trajectories through a differentiable physics, kinematic, or
       learned transition.
   * - Policy update
     - PPO and GRPO estimate gradients from sampled experience.
     - APG and APG Actor-Critic backpropagate return through complete,
       segmented, checkpointed, or adaptive-horizon rollouts.
   * - Environment
     - A simulator task in ``trainer.gym_config`` or a registered
       ``trainer.learning_env``.
     - A differentiable simulator task (:class:`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv`
       in ``trainer.gym_config``) or a registered ``trainer.learning_env``
       implementing :class:`~embodichain.learning.rl.DifferentiableEnvProtocol`.

.. _example:
.. _policy-evaluation:
.. _training-components:
.. _see-also:

Train and Evaluate
------------------

* :doc:`/tutorial/rl` covers recipe configuration, launch, and checkpoint recovery.
* :doc:`adversarial_dr` shows how to train against difficult physical conditions
  and compare policies at fixed parameter values.
* :doc:`/guides/policy_evaluation` covers evaluating a saved policy in simulation.
* :doc:`/resources/task/index` lists runnable deployments and task-specific metrics.

See the :doc:`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
for policy, collector, buffer, and trainer interfaces.

.. toctree::
   :maxdepth: 1
   :hidden:

   model_free
   model_based
   adversarial_dr
