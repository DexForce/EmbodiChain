embodichain.learning.rl.buffer
==============================

.. automodule:: embodichain.learning.rl.buffer

Overview
--------

The ``buffer`` package provides the on-policy rollout buffer used by RL
algorithms. :class:`RolloutBuffer` owns the preallocated ``TensorDict`` storage
that collectors fill and algorithms consume; :func:`iterate_minibatches` and
:func:`transition_view` are helpers for slicing minibatches out of a rollout.

.. rubric:: Classes

.. autosummary::

   RolloutBuffer

.. rubric:: Functions

.. autosummary::

   iterate_minibatches
   transition_view

.. rubric:: Submodules

.. autosummary::

   standard_buffer
   utils

.. currentmodule:: embodichain.learning.rl.buffer

Rollout Buffer Classes
----------------------

.. automodule:: embodichain.learning.rl.buffer.standard_buffer
   :members:
   :undoc-members:
   :show-inheritance:

Buffer Utilities
----------------

.. automodule:: embodichain.learning.rl.buffer.utils
   :members:
   :undoc-members:
   :show-inheritance:

Rollout Layout
--------------

The shared ``TensorDict`` allocates ``[N, T + 1]`` batch slots for ``N``
environments and ``T`` transitions. The final slot stores the successor
observation and bootstrap value in ``obs`` and ``value``. Transition-only
fields such as ``action``, ``reward``, ``sample_log_prob``, ``done``,
``terminated``, and ``truncated`` use that slot as padding. The simulator and
collector write to the same preallocated storage.

Use ``start_rollout()`` to obtain the write target and ``add()`` to publish
it for consumption. ``get()`` and ``transition_view()`` select the first
``T`` steps for minibatch optimization. Algorithms can attach fields such as
advantages or return masks to the shared rollout.
