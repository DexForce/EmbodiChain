embodichain.learning.rl.algo
============================

.. currentmodule:: embodichain.learning.rl.algo

Overview
--------

Algorithm registry and algorithm-construction helpers for RL training. The
on-policy algorithms :class:`PPO` and :class:`GRPO` and the differentiable
algorithms :class:`APG` and :class:`APGActorCritic` all derive from :class:`BaseAlgorithm`. Each algorithm
declares a :class:`RolloutKind` that selects the compatible trainer.
:func:`build_algo` looks up a registered algorithm by name and wires it to a
policy, while :func:`compute_gae` provides generalized advantage estimation.

   .. rubric:: Classes

   .. autosummary::

      BaseAlgorithm
      RolloutKind
      APGCfg
      APG
      APGActorCriticCfg
      APGActorCritic
      HybridAPGActorCriticCfg
      HybridAPGActorCritic
      PPOCfg
      PPO
      GRPOCfg
      GRPO

   .. rubric:: Functions

   .. autosummary::

      build_algo
      get_registered_algo_names
      compute_gae
      clipped_policy_loss
      differentiable_lambda_returns
      complete_discounted_return
      segmented_discounted_return

.. automodule:: embodichain.learning.rl.algo
   :members:
   :undoc-members:
   :show-inheritance:

PPO Training Options
--------------------

These optional settings belong under ``algorithm.cfg``.

.. list-table::
   :header-rows: 1
   :widths: 32 18 50

   * - Setting
     - Default
     - Effect
   * - ``num_mini_batches``
     - ``null``
     - Split a rollout into this many minibatches. By default PPO uses ``batch_size``.
   * - ``use_clipped_value_loss``
     - ``false``
     - Clip updated values around their stored rollout estimates.
   * - ``schedule`` / ``desired_kl``
     - ``fixed`` / ``null``
     - Select ``adaptive`` with a positive target KL to adjust the learning rate.
   * - ``minimum_learning_rate`` / ``maximum_learning_rate``
     - ``1e-5`` / ``1e-2``
     - Bound the adaptive learning rate.
   * - ``normalize_advantage_per_mini_batch``
     - ``false``
     - Normalize advantages within each minibatch.
   * - ``action_bound_coef``
     - ``0.0``
     - Penalize action means outside ``[-1, 1]`` for normalized action spaces.

Adaptive KL scheduling and ``algorithm.cfg.lr_scheduler`` are mutually
exclusive. At a time limit PPO bootstraps from the pre-reset observation.

APG Update Boundaries
---------------------

Programmatic updates begin with ``begin_update()`` and finalize with
``finish_update()`` (calling ``cancel_update()`` on ``BaseException`` or
``Exception`` to release gradients and pending critic batches). Both
:class:`APG` and :class:`APGActorCritic` expose the unified
``accumulate(chunk)`` entry point consuming
:class:`~embodichain.learning.rl.bptt.DifferentiableRolloutChunk` (with
:class:`~embodichain.learning.rl.bptt.EpisodeBoundaryMode` selecting ``RESTART`` vs
``STOP`` boundary semantics); ``accumulate_segment()`` and
``accumulate_complete_rollout()`` remain backward-compatible facades.

Basic :class:`APG` accepts a graph-connected ``terminal_value`` in a complete
rollout for valid final rows without termination or truncation;
:class:`APGActorCritic` computes terminal values from its own frozen critic and
rejects external ``terminal_value``. Both APG variants default to
``skip_nonfinite_updates=True`` for actor updates with non-finite losses or
gradients, and also skip the optimizer and LR scheduler when action-adjoint
clipping discards every row and no other actor gradient remains. See
:doc:`/overview/rl/model_based` and :doc:`embodichain.learning.rl` for the
decoupled :class:`~embodichain.learning.rl.bptt.BPTTStrategy` implementations
(``segmented``, ``complete``, ``checkpointed_bptt``, and
``adaptive_truncated_bptt`` / ``ahac``).

APG Actor-Critic environment inputs
------------------------------------

``apg_actor_critic`` uses the same differentiable trainer as ``apg``. Its policy
exposes disjoint actor and critic parameter groups and a scalar ``get_value``.
The collector selects the configured actor/critic observation groups. An
auto-resetting environment returns a full, graph-preserving successor batch
in ``info["terminal_observation"]`` for value bootstrap at time truncations.
Hard termination suppresses bootstrap while retaining the final reward.

Optional per-environment ``continuation``, ``valid`` and ``next_valid`` tensors
represent soft continuation and task-data availability. The actor differentiates
through continuation and terminal-value inputs, with critic parameters and
statistics fixed. Critic regression detaches observations, lambda targets and
soft-survival weights. With ``update_critic_normalization=True``, the algorithm
updates the policy's critic normalizer after actor backpropagation and then
recomputes lambda targets under the new statistics. The default leaves statistics
unchanged.

``DifferentiableTrainer.update_once()`` collects and optimizes one update,
maintains counters and records metrics. Online model-learning workflows can
call it between supervised updates. ``train()`` also manages periodic evaluation
and checkpoints. The PointMass configuration is
``embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents/apg_actor_critic.yaml``.

Hybrid First-Order + PPO (``hybrid_apg``)
-----------------------------------------

:class:`HybridAPGActorCritic` (configured via :class:`HybridAPGActorCriticCfg`
and registered as ``hybrid_apg``) subclasses :class:`APGActorCritic` to combine
pathwise first-order actor gradients (``fo_actor_coef``) with on-policy clipped
PPO actor updates (``ppo_actor_coef``) on the same differentiable rollout
trajectories and shared TD(lambda) critic. Pure first-order
:class:`APGActorCritic` remains free of PPO-specific fields. Setting
``ppo_before_fo=True`` runs PPO epochs against the sampling policy before
applying the preserved first-order step, and ``fo_stop_update`` stops further
first-order actor updates (skipping split-graph backward replay) once that
update count is reached.
