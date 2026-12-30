GS-World
========

.. autosummary::

   embodichain.lab.gs_world

embodichain.compute.geometry.gaussian
-------------------------------------

Simulation-independent placement of anisotropic Gaussian centres, positive axis scales and wxyz orientations. The transform is rigid and the separate instance scale is positive and uniform.

.. currentmodule:: embodichain.compute.geometry.gaussian

.. autosummary::

   transform_gaussian_geometry

.. automodule:: embodichain.compute.geometry.gaussian
   :members:
   :imported-members:

embodichain.compute.geometry.lie
--------------------------------

Differentiable SE(3) increments for translation/axis-angle twists. The existing simulation capture import remains a compatibility re-export of this numerical owner.

.. currentmodule:: embodichain.compute.geometry.lie

.. autosummary::

   se3_exp

.. automodule:: embodichain.compute.geometry.lie
   :members:
   :imported-members:

embodichain.lab.gs_world
------------------------

Public composition entry points. Imports stay lightweight; constructing an adapter loads its backend. Scene states bind managed visuals, while explicit point states carry their own environment membership.

.. currentmodule:: embodichain.lab.gs_world

.. autosummary::

   FieldDecoder
   JointFeedback
   Motion
   Physics
   PinholeViews
   Renderer
   StateDecoder
   StateFrame
   GaussianTarget
   GaussianViews
   GaussianRenderState
   GaussianImages
   GaussianRenderer
   GaussianPointTable
   GaussianPointState
   TensorGaussianRenderer
   SceneToPointConverter
   PoseEstimate
   fit_object_pose
   apply_visual_poses

.. automodule:: embodichain.lab.gs_world
   :members:
   :imported-members:

embodichain.lab.gs_world.conversion
-----------------------------------

Configured flat-PLY, SH0 conversion with original leaf-row provenance and checked asset transforms. Base parameters are independent per visual; explicit sharing groups use the first visual as their common initialization. Conversion freezes its instance baseline and preserves supplied pose/attribute autograd connections.

.. currentmodule:: embodichain.lab.gs_world.conversion

.. autosummary::

   SceneToPointConverter

.. automodule:: embodichain.lab.gs_world.conversion
   :members:
   :exclude-members: SceneToPointConverter
   :imported-members:

embodichain.lab.gs_world.gaussian
---------------------------------

Create managed adapters with SimulationManager.create_gaussian_renderer after preparation. Snapshots freeze the published instance baseline while geometry remains scene-owned. Topology changes, replacement and fixed-offset changes require rebinding.

.. currentmodule:: embodichain.lab.gs_world.gaussian

.. autosummary::

   GaussianRenderer

.. automodule:: embodichain.lab.gs_world.gaussian
   :members:
   :exclude-members: GaussianRenderer
   :imported-members:

embodichain.lab.gs_world.gaussian_types
---------------------------------------

Logical target and visual identities, calibrated camera rows and immutable image mappings. GaussianViews selects calibration, clipping and identity together, including duplicate rows. Image channel metadata distinguishes weighted and expected optical depth.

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
   GaussianChannelInfo

.. automodule:: embodichain.lab.gs_world.gaussian_types
   :members:
   :exclude-members: GaussianTarget, GaussianViews, GaussianRenderState, GaussianImages
   :imported-members:

embodichain.lab.gs_world.pose_fit
---------------------------------

Single-frame photometric rigid-pose fitting returns detached estimates and diagnostics. Explicit selected-root application validates the originating scene binding. Partial native writes report element outcomes and managed reconciliation instead of implying rollback.

.. currentmodule:: embodichain.lab.gs_world.pose_fit

.. autosummary::

   PoseEstimate
   VisualPoseReceipt
   VisualPoseApplicationError
   fit_object_pose
   apply_visual_poses

.. automodule:: embodichain.lab.gs_world.pose_fit
   :members:
   :exclude-members: PoseEstimate
   :imported-members:

embodichain.lab.gs_world.protocols
----------------------------------

Value-only motion, physics, decoding and observation contracts. StateFrame preserves stream, committed step and physical time; producers retain input storage through its consumers. Rendering never advances physics.

.. currentmodule:: embodichain.lab.gs_world.protocols

.. autosummary::

   StateFrame
   PinholeViews
   JointFeedback
   Motion
   Physics
   Renderer
   StateDecoder
   FieldDecoder

.. automodule:: embodichain.lab.gs_world.protocols
   :members:
   :exclude-members: FieldDecoder, JointFeedback, Motion, Physics, PinholeViews, Renderer, StateDecoder, StateFrame
   :imported-members:

embodichain.lab.gs_world.tensor
-------------------------------

CUDA FP32, first-order rendering of explicit point tables. Views are grouped by environment and scattered back into request order. Closing the adapter closes its Session; the caller keeps the World and inputs alive through backward.

.. currentmodule:: embodichain.lab.gs_world.tensor

.. autosummary::

   GaussianPointTable
   GaussianPointSource
   GaussianPointState
   TensorGaussianRenderer

.. automodule:: embodichain.lab.gs_world.tensor
   :members:
   :exclude-members: GaussianPointTable, GaussianPointState, TensorGaussianRenderer
   :imported-members:
