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
   :members: render, initial_object_to_world, initial_attributes, initial_visual_to_object, capabilities, require, snapshot

Gaussian render values
----------------------

After simulation preparation, use ``sim.create_gaussian_renderer(targets)``
to bind ordered visual roots. Empty targets support camera-only derivatives.
Look up a visual with ``renderer.layout.visual(target, element_id)`` and supply
per-call values in a ``GaussianRenderState``. Shared tensors accumulate gradients.
Omitted fields read published Scene values by default. For repeated candidate
evaluations call ``frozen = renderer.snapshot()``, or supply
``state_mode="snapshot"`` at creation. This freezes transforms, visibility and
gains of participating Gaussian instances, including unbound occluders. Rebind
after Gaussian topology or fixed relationship changes. Cameras and explicit
tensors remain caller-owned. Initial-value helpers read the original binding,
even when a snapshot is taken later. RGB is premultiplied in the asset SH
numeric domain. Snapshots and instance overrides require a DexSim binding
with Gaussian capture capabilities. Earlier structured bindings still accept
rigid poses and point attributes.

Use ``GaussianRigidBinding`` to drive selected Gaussian roots from rigid-body
poses. Bind each logical root to a body UID and an optional fixed root-to-body
transform. Pass a frame of body-to-world tensors keyed by ``(body_uid, env_id)``
to ``render_state()`` and give the returned frame to ``renderer.render()``.
This preserves the source frame identity and the gradient to the body pose.

.. code-block:: python

   import torch
   from embodichain.lab.gs_world.gaussian_types import (
       GaussianInstanceValues, GaussianRenderState,
   )

   frozen = renderer.snapshot()
   frozen.require(gradients=("object_scale", "color_gain", "intrinsics"))
   roots = frozen.initial_object_to_world(device="cuda")
   visual = frozen.layout.visual(target, "surface")
   gain = torch.ones(3, device="cuda", requires_grad=True)
   scale = torch.ones(len(roots), device="cuda", requires_grad=True)
   state = GaussianRenderState(
       object_to_world=roots,
       object_scale=scale,
       instances={visual: GaussianInstanceValues(color_gain=gain)},
   )
   image = frozen.render(frame.with_value(state), views, ("rgb", "alpha")).value

Scale multiplies the complete object about its root, including local translations.
An explicit rigid visual offset replaces the fixed offset. Both transform edits
require explicit root matrices. RGB and opacity gains multiply the base gains.
The intrinsics and extrinsics of each view remain explicit in GaussianViews.

.. currentmodule:: embodichain.lab.gs_world.gaussian_types

.. autosummary::

   GaussianTarget
   GaussianVisual
   GaussianRenderLayout
   GaussianPointValues
   GaussianInstanceValues
   GaussianRenderCapabilities
   GaussianRenderState
   GaussianRigidBinding
   GaussianViews
   GaussianImages

.. autoclass:: GaussianTarget

.. autoclass:: GaussianVisual

.. autoclass:: GaussianRenderLayout
   :members: visual

.. autoclass:: GaussianPointValues

.. autoclass:: GaussianInstanceValues

.. autoclass:: GaussianRenderCapabilities

.. autoclass:: GaussianRenderState

.. autoclass:: GaussianRigidBinding
   :members: render_state

.. autoclass:: GaussianViews
   :members: select

.. autoclass:: GaussianImages
