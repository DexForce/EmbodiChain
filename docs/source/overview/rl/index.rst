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

Optimizers and Muon
-------------------

Every RL algorithm configures its optimizer via ``algorithm.cfg.optimizer``
(and ``algorithm.cfg.critic_optimizer`` for :class:`~embodichain.learning.rl.algo.APGActorCritic`)
using the shared :class:`~embodichain.learning.optim.OptimizerCfg` and
:func:`~embodichain.learning.optim.build_optimizer` factory. Supported flat
optimizers are ``adam`` (default), ``adamw``, ``sgd``, and ``rmsprop``.

To apply Muon (backed by :class:`~embodichain.learning.optim.HiddenMuon`) to
interior ``nn.Linear`` weight matrices—or input plus hidden linear matrices
when ``include_input_layer: true``—while keeping the output head, biases,
convolutional encoders, normalizers, and scalar parameters on Adam or AdamW,
opt in with ``name: muon`` (requires PyTorch ``>= 2.10`` with
``torch.optim.Muon``):

.. code-block:: yaml

   algorithm:
     name: ppo
     cfg:
       optimizer:
         name: muon
         learning_rate: 3.0e-4
         kwargs:
           base_optimizer: adamw   # "adam" (default) or "adamw"
           adam_lr: 1.5e-4         # optional; defaults to learning_rate
           weight_decay: 0.01      # forwarded to base Adam/AdamW
           include_input_layer: false  # true applies Muon to [:-1] (input + hidden)
           targets: [actor]        # optional submodule paths relative to policy
           cuda_graph: false       # optional CUDA-graph Muon replay

Built-in policies (:class:`~embodichain.learning.rl.policies.ActorCritic`,
:class:`~embodichain.learning.rl.policies.ActorOnly`,
:class:`~embodichain.learning.rl.policies.TemporalActor`, and
``MotionTrackingPolicy``) expose separate logical sub-networks so sibling
input/output layers stay on Adam/AdamW. Multiplicative LR schedulers
(``linear``, ``step``, ``exponential``, and ``cosine`` with default
``eta_min: 0``), PPO adaptive KL scheduling, and
``--resume-scheduler restart`` preserve configured multi-group learning-rate
ratios; ``cosine`` with a nonzero ``eta_min`` anneals all parameter groups
toward that shared absolute floor.

See the :doc:`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
for policy, collector, buffer, and trainer interfaces.

.. toctree::
   :maxdepth: 1
   :hidden:

   model_free
   model_based
   adversarial_dr
