embodichain.learning.rl.utils
=============================

.. automodule:: embodichain.learning.rl.utils

Overview
--------

The ``utils`` package contains helper utilities for RL configuration,
data conversion, and training orchestration. It exposes the
:class:`AlgorithmCfg` config and the data-conversion helpers
:func:`dict_to_tensordict` and :func:`flatten_dict_observation`, backed by the
``config``, ``helper``, and ``trainer`` submodules.

.. rubric:: Classes

.. autosummary::

   AlgorithmCfg
   LRSchedulerCfg
   OptimizerCfg

.. rubric:: Functions

.. autosummary::

   bind_scheduler_horizon
   build_lr_scheduler
   build_optimizer
   coerce_lr_scheduler_cfg
   coerce_optimizer_cfg
   dict_to_tensordict
   flatten_dict_observation
   flatten_observation_groups
   get_registered_lr_scheduler_names
   get_registered_optimizer_names
   scheduler_needs_horizon

.. rubric:: Submodules

.. autosummary::

   config
   helper
   optimizer
   trainer

Configuration Helpers
---------------------

.. automodule:: embodichain.learning.rl.utils.config
   :members:
   :undoc-members:
   :show-inheritance:

General Helpers
---------------

.. automodule:: embodichain.learning.rl.utils.helper
   :members:
   :undoc-members:
   :show-inheritance:

Optimizers and learning rate schedules
--------------------------------------

.. automodule:: embodichain.learning.rl.utils.optimizer
   :members:
   :undoc-members:

Trainer Utilities
-----------------

``Trainer`` pairs a ``SyncCollector`` and ``RolloutBuffer`` with a standard
algorithm. It coordinates collection, updates, events, metrics, checkpointing,
and evaluation. See :doc:`/tutorial/rl` for simulator and lightweight launch
settings and :doc:`embodichain.learning.rl` for the differentiable trainer.

.. automodule:: embodichain.learning.rl.utils.trainer
   :members:
   :undoc-members:
   :show-inheritance:
