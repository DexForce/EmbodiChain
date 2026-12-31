Robotics Toolkits
=================

The :mod:`embodichain.toolkits` package provides standalone tools that you can
use in scripts, from the command line, or as part of an EmbodiChain workflow.

Available Toolkits
------------------

.. list-table::
   :header-rows: 1
   :widths: 22 36 22 20

   * - Toolkit
     - What it does
     - Typical use
     - Starting point
   * - :doc:`URDF Convex Decomposition <convex_decomposition>`
     - Decomposes concave URDF meshes into convex collision hulls, with
       optional model scaling and inertia recomputation.
     - Prepare imported URDF assets for stable physics simulation.
     - ``embodichain decompose-urdf``
   * - :doc:`URDF Assembly <urdf_assembly>`
     - Combines component URDFs, attaches sensors, normalizes names, and writes
       a unified robot description.
     - Build modular or multi-part robots such as arm-and-gripper systems.
     - ``URDFAssemblyManager`` (Python / ``URDFCfg``)
   * - :doc:`Parallel-Gripper Grasp Generation <grasp_generator>`
     - Samples antipodal contacts, constructs grasp poses, and filters
       collisions for parallel-jaw grippers.
     - Annotate graspable regions and generate candidate grasps for manipulation.
     - ``embodichain annotate-grasp``
   * - :doc:`Precision Assembly <precision_assembly>`
     - Generates clearance-preserving peg/hole, thread and gear assets; prepares
       portable manifests, USD exports and native compound/hinge configurations.
     - Build precision assembly scenes and inspect recorded physical demos.
     - ``embodichain run-example sim/assembly/visual_demo``

Choosing a Toolkit
------------------

Use convex decomposition when a source URDF already represents the complete
robot but its collision meshes are unsuitable for simulation. Use URDF assembly
when the robot is distributed across multiple component files. Use grasp
generation after the target object's mesh is ready and a manipulation workflow
needs feasible end-effector poses.

Use precision assembly for mating parts whose collision clearance must be
retained. Its guide includes native demo recordings and the original mjfit
research reference. URDF assembly instead combines robot component descriptions.

The asset tools can be chained: preprocess component collision meshes, assemble
the components into one URDF, and then load the resulting robot in a grasping
task. For model-assisted SimReady semantic/physical annotation or articulated
asset generation from images or text, use the
:doc:`Asset Engine </overview/generative_sim/asset_engine>` instead.

.. toctree::
   :maxdepth: 1

   URDF Convex Decomposition <convex_decomposition>
   URDF Assembly <urdf_assembly>
   Parallel-Gripper Grasp Generation <grasp_generator>
   Precision Assembly <precision_assembly>
