embodichain.learning.rl
=======================

.. automodule:: embodichain.learning.rl

Overview
--------

The ``embodichain.learning.rl`` package contains algorithm registries, rollout
collection logic, policy/model builders, and training entry points.

   .. rubric:: Submodules

   .. autosummary::
      :toctree: .

      algo
      buffer
      collector
      policies
      policy_evaluation
      train
      utils

   .. rubric:: Top-level APIs

   .. autosummary::

      AdaptiveTruncatedBPTTStrategy
      AdversarialDRCfg
      BPTTStrategy
      BPTTStrategyFactory
      CheckpointedBPTTStrategy
      CheckpointedDifferentiableEnvProtocol
      DIFF_MUJOCO_PARAM_KEYS
      DIFF_MUJOCO_PRECISIONS
      DiffMuJoCoCfg
      DiffMuJoCoEnvMixin
      DiffMuJoCoParamBinding
      DiffPhysicsParamSpec
      DifferentiablePhysicsParamsProtocol
      GradAdvDRController
      DifferentiableRolloutChunk
      DifferentiableTrainer
      DifferentiableTrainerCfg
      DifferentiableRolloutSpec
      DifferentiationSpec
      DifferentiableEnvProtocol
      EpisodeBoundaryMode
      FullBPTTStrategy
      TruncatedBPTTStrategy
      build_bptt_strategy
      get_registered_bptt_strategy_names
      normalize_rollout_mode
      register_bptt_strategy
      LearningEnvProtocol
      ScheduledDifferentiableEnvProtocol
      RunningObservationNormalizer
      BatchedGradientNormStats
      build_learning_env
      clip_batched_gradient_norm
      evaluate_episodes
      get_trainer_class
      register_learning_env
      stratified_rollout_value

Algorithms
----------

.. automodule:: embodichain.learning.rl.algo
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Environments
------------

The protocols describe batched inputs and outputs through ``num_envs`` and the
single-row spaces. ``LearningVecEnv``, ``DifferentiableVecEnv`` and
``ScheduledDifferentiableVecEnv`` remain aliases of the corresponding
``*EnvProtocol`` classes for existing consumers.

.. currentmodule:: embodichain.learning.rl

.. autosummary::

   LearningVecEnv
   DifferentiableVecEnv
   ScheduledDifferentiableVecEnv

.. automodule:: embodichain.learning.rl.env
   :members:
   :undoc-members:
   :show-inheritance:

Evaluation
----------

.. automodule:: embodichain.learning.rl.evaluation
   :members:
   :undoc-members:
   :show-inheritance:

Gradient Stabilization
----------------------

.. automodule:: embodichain.learning.rl.gradients
   :members:
   :undoc-members:
   :show-inheritance:

Observation Normalization
-------------------------

.. automodule:: embodichain.learning.rl.normalization
   :members:
   :undoc-members:
   :show-inheritance:

Routing
-------

.. automodule:: embodichain.learning.rl.routing
   :members:
   :undoc-members:
   :show-inheritance:

Adversarial Domain Randomization
--------------------------------

See the :doc:`Grad-AdvDR guide </overview/rl/adversarial_dr>` for the
update rule, configuration defaults and a runnable Hover example.

.. automodule:: embodichain.learning.rl.adversarial_dr
   :members:
   :undoc-members:
   :show-inheritance:

Differentiable MuJoCo Configuration
-----------------------------------

.. automodule:: embodichain.learning.rl.diff_mujoco
   :members:
   :undoc-members:
   :show-inheritance:

BPTT Strategies
---------------

.. automodule:: embodichain.learning.rl.bptt
   :members:
   :undoc-members:
   :show-inheritance:

.. _rl-differentiable-trainer-api:

Differentiable Trainer
----------------------

.. automodule:: embodichain.learning.rl.differentiable_trainer
   :members:
   :undoc-members:
   :show-inheritance:

Rollout Buffer
--------------

.. automodule:: embodichain.learning.rl.buffer
   :members:
   :undoc-members:
   :show-inheritance:

Collectors
----------

.. automodule:: embodichain.learning.rl.collector
   :members:
   :undoc-members:
   :show-inheritance:

Policies
--------

Policy implementations and registration live in
:doc:`embodichain.learning.rl.policies`.

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.policies

Runtime Reconstruction
----------------------

.. automodule:: embodichain.learning.rl.runtime
   :members:
   :undoc-members:
   :show-inheritance:

Training
--------

.. automodule:: embodichain.learning.rl.train
   :members:
   :undoc-members:
   :show-inheritance:

Utilities
---------

.. automodule:: embodichain.learning.rl.utils
   :members:
   :undoc-members:
   :show-inheritance:
