GS-World module contracts
=========================

A host binds four independent forward ports to a deployment. Motion receives
policy-visible feedback and produces one drive command. Physics owns a branch
and advances its clock. Rendering and decoding preserve the identity of the
state they read. A prediction branch may bind a different Physics implementation
from the executing robot.

.. currentmodule:: embodichain.lab

.. autosummary::

   gs_world

.. automodule:: embodichain.lab.gs_world

.. currentmodule:: embodichain.lab.gs_world

.. autosummary::

   StateFrame
   JointFeedback
   PinholeViews
   Motion
   Physics
   Renderer
   StateDecoder
   FieldDecoder

.. autoclass:: StateFrame
   :members: with_value

.. autoclass:: JointFeedback

.. autoclass:: PinholeViews

.. autoclass:: Motion
   :members: act

.. autoclass:: Physics
   :members: advance

.. autoclass:: Renderer
   :members: render

.. autoclass:: StateDecoder
   :members: decode

.. autoclass:: FieldDecoder
   :members: decode

Model adapters
--------------

The NMG adapter controls one active joint waypoint per batch row. Bind a fresh
instance for each branch or reset its action history for a new episode. The
Gaussian adapter binds the native capture capability separately from an
ordinary scene camera and preserves the autograd graph of its returned tensors.

.. autosummary::

   ~embodichain.extensions.models.policy.nmg_motion.NMGJointMotion
   ~gaussian.GaussianRenderer

.. autoclass:: embodichain.extensions.models.policy.nmg_motion.NMGJointMotion
   :members: act, reset

.. autoclass:: embodichain.lab.gs_world.gaussian.GaussianRenderer
   :members: render
