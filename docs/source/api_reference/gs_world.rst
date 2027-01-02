GS-World
========

.. autosummary::

   embodichain.lab.gs_world

embodichain.compute.geometry.gaussian
-------------------------------------

Simulation-independent single and batched placement of anisotropic Gaussian centres, positive axis scales and wxyz orientations, re-exported from ``gs-world-core``. The transform is rigid and the separate instance scale is positive and uniform.

.. currentmodule:: embodichain.compute.geometry.gaussian

.. autosummary::

   transform_gaussian_geometry
   batched_transform_gaussian_geometry

.. automodule:: embodichain.compute.geometry.gaussian
   :members:
   :imported-members:

embodichain.compute.geometry.lie
--------------------------------

Differentiable SE(3) increments for translation/axis-angle twists, re-exported from ``gs-world-core``. The existing simulation capture import remains a compatibility re-export of this numerical owner.

.. currentmodule:: embodichain.compute.geometry.lie

.. autosummary::

   se3_exp

.. automodule:: embodichain.compute.geometry.lie
   :members:
   :imported-members:

embodichain.lab.gs_world
------------------------

Public composition entry points built on ``gs-world-core``. Imports stay lightweight; constructing an adapter loads its backend. Scene states bind managed visuals, explicit point states carry their own environment membership, ``load_scene_bundle`` enforces R1–R4 multi-modal scene ingestion guards, and ``export_world_state`` provides a read-only bridge to canonical ``WorldState`` frames.

.. currentmodule:: embodichain.lab.gs_world

.. autosummary::

   FieldDecoder
   JointFeedback
   Motion
   Physics
   PinholeViews
   CameraViews
   RenderOptions
   DifferentiableDenoiser
   Renderer
   StateDecoder
   StateFrame
   VisualPoseApplier
   GaussianTarget
   GaussianViews
   GaussianRenderState
   GaussianImages
   RenderImages
   RenderCapabilities
   GaussianRenderer
   GaussianPointTable
   GaussianPointState
   BatchedGaussianPointState
   TensorGaussianRenderer
   SceneToPointConverter
   PointTableBuilder
   PoseEstimate
   fit_object_pose
   fit_object_poses_batched
   apply_visual_poses
   create_renderer
   create_point_renderer
   SceneBundle
   LoadedSceneBundle
   load_scene_bundle
   export_world_state
   WorldState
   RigidBodyState
   ArticulationState
   DeformableEntityState
   LightState
   MeshRenderState
   HybridRenderState

.. automodule:: embodichain.lab.gs_world
   :members:
   :imported-members:

embodichain.lab.gs_world.conversion
-----------------------------------

DexSim qualification shell for configured flat-PLY SH0 visuals delegating caching, parameter sharing, and single or batched world-space placement to ``gs_world.PointTableBuilder``. Base parameters are independent per visual; explicit sharing groups use the first visual as their common initialization. Conversion freezes its instance baseline and preserves supplied pose/attribute autograd connections.

.. currentmodule:: embodichain.lab.gs_world.conversion

.. autosummary::

   SceneToPointConverter

.. automodule:: embodichain.lab.gs_world.conversion
   :members:
   :exclude-members: SceneToPointConverter
   :imported-members:

embodichain.lab.gs_world.gaussian
---------------------------------

Create managed adapters with ``SimulationManager.create_gaussian_renderer`` after preparation. ``GaussianRenderer`` implements ``gs_world.protocols.VisualPoseApplier`` and rejects snapshot writeback. Topology changes, replacement and fixed-offset changes require rebinding.

.. currentmodule:: embodichain.lab.gs_world.gaussian

.. autosummary::

   GaussianRenderer

.. automodule:: embodichain.lab.gs_world.gaussian
   :members:
   :exclude-members: GaussianRenderer
   :imported-members:

embodichain.lab.gs_world.gaussian_types
---------------------------------------

Backward-compatible re-exports of ``gs_world.rendering.gaussian_types``: logical target and visual identities, calibrated camera rows, rigid-validated ``GaussianRigidBinding``, explicit and batched point tables, and immutable image mappings.

.. currentmodule:: embodichain.lab.gs_world.gaussian_types

.. autosummary::

   STANDARD_AOV_CHANNELS
   InputRepresentation
   GaussianTarget
   GaussianVisual
   GaussianRenderLayout
   GaussianPointValues
   GaussianInstanceValues
   RenderCapabilities
   GaussianRenderCapabilities
   GaussianRenderState
   GaussianRigidBinding
   GaussianViews
   RenderImages
   GaussianImages
   GaussianChannelInfo
   GaussianPointSource
   GaussianPointTable
   GaussianPointState
   BatchedGaussianPointState

.. automodule:: embodichain.lab.gs_world.gaussian_types
   :members:
   :exclude-members: GaussianTarget, GaussianViews, GaussianRenderState, GaussianImages, RenderImages, RenderCapabilities, GaussianPointTable, GaussianPointState, BatchedGaussianPointState
   :imported-members:

embodichain.lab.gs_world.pose_fit
---------------------------------

Backward-compatible re-exports of ``gs_world.rendering.pose_fit``: single-frame and batched photometric rigid-pose fitting returning detached estimates and diagnostics, plus explicit live-binding writeback via ``VisualPoseApplier``.

.. currentmodule:: embodichain.lab.gs_world.pose_fit

.. autosummary::

   PoseEstimate
   VisualPoseReceipt
   VisualPoseApplicationError
   fit_object_pose
   fit_object_poses_batched
   apply_visual_poses

.. automodule:: embodichain.lab.gs_world.pose_fit
   :members:
   :exclude-members: PoseEstimate, fit_object_pose, fit_object_poses_batched, apply_visual_poses
   :imported-members:

embodichain.lab.gs_world.protocols
----------------------------------

Backward-compatible re-exports of value-only motion, physics, decoding, observation, and live visual writeback contracts from ``gs_world.protocols``.

.. currentmodule:: embodichain.lab.gs_world.protocols

.. autosummary::

   CameraModel
   BvhPolicy
   StateFrame
   PinholeViews
   CameraViews
   RenderOptions
   DifferentiableDenoiser
   JointFeedback
   Motion
   Physics
   Renderer
   StateDecoder
   FieldDecoder
   VisualPoseApplier

.. automodule:: embodichain.lab.gs_world.protocols
   :members:
   :exclude-members: FieldDecoder, JointFeedback, Motion, Physics, PinholeViews, CameraViews, RenderOptions, DifferentiableDenoiser, Renderer, StateDecoder, StateFrame, VisualPoseApplier
   :imported-members:

embodichain.lab.gs_world.scene_ingest
-------------------------------------

Calibrated multi-modal ``SceneBundle`` ingestion into ``SimulationManager`` with R1 coordinate/scale guardrails (rejecting ``arbitrary_up_to_scale`` physics or deformable ingestion unless ``allow_approximate_physics=True``), SHA-256 verification across 3DGS layers, visual meshes, and colliders, atomic similarity placement, plus read-only ``export_world_state`` extraction into ``StateFrame[WorldState]``.

.. currentmodule:: embodichain.lab.gs_world.scene_ingest

.. autosummary::

   LoadedSceneBundle
   load_scene_bundle
   export_world_state

.. automodule:: embodichain.lab.gs_world.scene_ingest
   :members:
   :exclude-members: LoadedSceneBundle, load_scene_bundle, export_world_state
   :imported-members:

embodichain.lab.gs_world.tensor
-------------------------------

CUDA FP32, first-order DexSim rendering of explicit ``GaussianPointState`` and ``BatchedGaussianPointState`` tables, registered as the ``dexsim`` plugin under ``gs_world.renderers``.

.. currentmodule:: embodichain.lab.gs_world.tensor

.. autosummary::

   GaussianPointTable
   GaussianPointSource
   GaussianPointState
   BatchedGaussianPointState
   TensorGaussianRenderer
   create_dexsim_renderer

.. automodule:: embodichain.lab.gs_world.tensor
   :members:
   :exclude-members: GaussianPointTable, GaussianPointSource, GaussianPointState, BatchedGaussianPointState, TensorGaussianRenderer
   :imported-members:
