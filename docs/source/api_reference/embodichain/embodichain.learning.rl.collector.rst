embodichain.learning.rl.collector
=================================

.. automodule:: embodichain.learning.rl.collector

Overview
--------

Collectors are responsible for interacting with vectorized environments and
assembling rollout data into a preallocated ``TensorDict`` layout.

.. rubric:: Classes

.. autosummary::

   BaseCollector
   SyncCollector
   DifferentiableCollector
   DifferentiableRollout
   DifferentiableTransition

.. currentmodule:: embodichain.learning.rl.collector

BaseCollector
-------------

.. autoclass:: BaseCollector
   :members:
   :show-inheritance:

SyncCollector
-------------

.. autoclass:: SyncCollector
   :members:
   :show-inheritance:

Differentiable rollouts
-----------------------

.. autoclass:: DifferentiableCollector
   :members:

.. autoclass:: DifferentiableRollout
   :members:
   :undoc-members:

.. autoclass:: DifferentiableTransition
   :members:
   :undoc-members:
