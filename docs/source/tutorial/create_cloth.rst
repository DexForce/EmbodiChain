Creating a cloth simulation
===========================

.. currentmodule:: embodichain.lab.sim

How does a mesh bend over a rigid support? In the
:doc:`ball and cloth experiment <basics/cloth_contact>` the edges were
fixed. Here a free panel drops onto a dynamic box. Change the grid
resolution while keeping its physical dimensions fixed.

The Code
~~~~~~~~

Use the CUDA physics setup from :doc:`basics/cloth_contact`. The
commands below include a bounded run and an interactive view.

.. dropdown:: Code for create_cloth.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/sim/create_cloth.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~

Generating the cloth mesh
--------------------------

The grid is 0.30 m wide and 0.30 m long. A 12 × 12 grid has
13 × 13 vertices and 288 triangles. Predict how many triangles you
will get if you double both subdivision counts.

.. literalinclude:: ../../../scripts/tutorials/sim/create_cloth.py
   :language: python
   :start-at: def create_2d_grid_mesh
   :end-at:     return verts, faces

Configuring the simulation
--------------------------

The script uses the composed DexUni kernel on CUDA.
Four solver substeps divide each 10 ms physics step. Open3D writes
the generated surface to a temporary PLY file.

.. literalinclude:: ../../../scripts/tutorials/sim/create_cloth.py
   :language: python
   :start-at: physics_cfg=NewtonPhysicsCfg(
   :end-before: visualization=visualization_cfg_from_args
   :dedent: 8

Adding a cloth object to the scene
------------------------------------

The grid mesh generated earlier is saved to disk and then passed to :meth:`SimulationManager.add_deformable_object`. The physical properties of the cloth are controlled through :class:`cfg.SurfaceDeformableObjectCfg` together with :class:`cfg.SurfaceDeformablePhysicsCfg`:

- :class:`cfg.MeshCfg` — references the ``.ply`` file written to the system temp directory
- :class:`cfg.SurfaceDeformablePhysicsCfg` — material parameters:

  - ``density`` — surface density (kg/m²)
  - ``surface_props.tri_ke`` / ``tri_ka`` — triangle elastic and area stiffness
  - ``surface_props.tri_kd`` — triangle damping
  - ``surface_props.edge_ke`` / ``edge_kd`` — bending stiffness and damping
  - ``add_springs`` / ``spring_ke`` / ``spring_kd`` — optional mesh springs

The object stores these properties in ``attrs``. Set ``particle_radius`` on
``SurfaceDeformableObjectCfg`` to control the particle contact radius.

.. literalinclude:: ../../../scripts/tutorials/sim/create_cloth.py
   :language: python
   :start-at:     cloth_verts, cloth_faces = create_2d_grid_mesh
   :end-before: padding_box_cfg = RigidObjectCfg
   :dedent: 4

Adding a rigid body for interaction
-------------------------------------

A small cubic rigid body (``padding_box``) is placed beneath the cloth so the cloth drapes over it. It is added with :meth:`SimulationManager.add_rigid_object` using :class:`cfg.RigidObjectCfg` and :class:`cfg.RigidBodyPhysicsCfg`:

- :class:`cfg.CubeCfg` — defines the box dimensions
- ``body_type="dynamic"`` — the box responds to physics; change to ``"static"`` for a fixed obstacle
- ``static_friction`` / ``dynamic_friction`` — surface friction keeps the cloth from sliding off too easily

.. literalinclude:: ../../../scripts/tutorials/sim/create_cloth.py
   :language: python
   :start-at:     padding_box_cfg = RigidObjectCfg(
   :end-at:     print("[INFO]: Add cloth object complete!")

The Code Execution
~~~~~~~~~~~~~~~~~~

To run the script and see the result, execute the following command:

.. code-block:: bash

   python scripts/tutorials/sim/create_cloth.py

A window should appear showing a cloth panel falling and draping over a small rigid box. To stop the simulation, close the window or press ``Ctrl+C`` in the terminal.

For a bounded run, use Newton with DexUni on CUDA. The solver owns the
collision pipeline, and its VBD options control the cloth particles.
Omit ``--steps`` to keep the simulation running until you interrupt it.

.. code-block:: bash

   python scripts/tutorials/sim/create_cloth.py --headless --num_envs 1 --steps 180

To view the simulated cloth surface through Viser:

.. code-block:: bash

   python scripts/tutorials/sim/create_cloth.py \
       --viser \
       --viser-soft-body-fps 5

The browser mesh uses the cloth's physical vertices and a welded mapping of
the source triangles, so its topology matches the simulated cloth surface.
Deformable updates are sampled separately from rigid-body poses; adjust
``--viser-soft-body-fps`` to balance smoothness and browser/upload cost.

See :doc:`/overview/sim/visualization/viser` for details.

Try a 24 × 24 grid. Each cell still contains two triangles, giving
1,152 triangles in total. Compare the drape at the same step. Next,
:doc:`build a deformable volume <create_softbody>`.
