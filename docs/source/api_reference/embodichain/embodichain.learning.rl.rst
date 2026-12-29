embodichain.learning.rl
=======================

.. automodule:: embodichain.learning.rl

Overview
--------

The ``embodichain.learning.rl`` package contains algorithm registries, rollout
collection logic, policy/model builders, and training entry points.

.. rubric:: Submodules

.. autosummary::

   algo
   buffer
   collector
   policies
   policy_evaluation
   train
   utils

.. toctree::
   :hidden:

   embodichain.learning.rl.policy_evaluation

.. rubric:: Top-level APIs

.. autosummary::

   AdaptiveTruncatedBPTTStrategy
   AdversarialDRCfg
   BPTTStrategy
   BPTTStrategyFactory
   CheckpointedBPTTStrategy
   CheckpointedDifferentiableEnvProtocol
   DifferentiableObservation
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
   check_learning_env
   get_registered_learning_env_names
   clip_batched_gradient_norm
   evaluate_episodes
   get_trainer_class
   register_learning_env
   stratified_rollout_value

Algorithms
----------

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.algo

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

BPTT Strategies
---------------

.. automodule:: embodichain.learning.rl.bptt
   :members:
   :undoc-members:
   :show-inheritance:

.. _rl-differentiable-trainer-api:

Differentiable Trainer
----------------------

Use ``state_dict()``, ``validate_state_dict()`` and ``load_state_dict()``
to include a differentiable trainer in a coordinated checkpoint. The
in-memory state includes active return and length counters, recent episode
statistics, optional normalization, and rollout and optimizer progress.
The standalone ``load_checkpoint()`` path starts a fresh rollout and clears
episode statistics.

.. automodule:: embodichain.learning.rl.differentiable_trainer
   :members:
   :undoc-members:
   :show-inheritance:

Rollout Buffer
--------------

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.buffer

Collectors
----------

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.collector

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

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.train

Utilities
---------

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl.utils
