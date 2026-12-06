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
   :members: render, initial_object_to_world, initial_attributes

Gaussian render values
----------------------

After simulation preparation, use ``sim.create_gaussian_renderer(targets)``
to bind ordered visual roots. Empty targets support camera-only derivatives.
Look up a visual with ``renderer.layout.visual(target, element_id)`` and supply
per-call values in a ``GaussianRenderState``. Shared tensors accumulate gradients.
Omitted fields read published Scene values. Hold those values fixed when
comparing candidates. RGB is premultiplied in the asset SH numeric domain.

.. currentmodule:: embodichain.lab.gs_world.gaussian_types

.. autosummary::

   GaussianTarget
   GaussianVisual
   GaussianRenderLayout
   GaussianPointValues
   GaussianRenderState
   GaussianViews
   GaussianImages

.. autoclass:: GaussianTarget

.. autoclass:: GaussianVisual

.. autoclass:: GaussianRenderLayout
   :members: visual

.. autoclass:: GaussianPointValues

.. autoclass:: GaussianRenderState

.. autoclass:: GaussianViews
   :members: select

.. autoclass:: GaussianImages
