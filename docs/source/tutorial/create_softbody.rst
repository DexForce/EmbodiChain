Creating a soft-body simulation
===============================

.. currentmodule:: embodichain.lab.sim

This tutorial shows how to create a soft-body simulation using ``SimulationManager``. It covers the setup of the simulation context, adding a deformable mesh (soft object), and running the simulation loop.

The Code
~~~~~~~~

The tutorial corresponds to the ``create_softbody.py`` script in the ``scripts/tutorials/sim`` directory.

.. dropdown:: Code for create_softbody.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/sim/create_softbody.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~

Configuring the simulation
--------------------------

The first step is to configure the simulation environment. This is done using the :class:`SimulationManagerCfg` data class, which allows you to specify parameters like window dimensions, headless mode, physics timestep, simulation device (CPU/GPU), and rendering options like ray tracing. Soft-body simulation requires a CUDA device and the Newton backend; the script validates both options before creating the scene.


.. literalinclude:: ../../../scripts/tutorials/sim/create_softbody.py
   :language: python
   :start-at: # Configure the simulation
   :end-at:     print("[INFO]: Scene setup complete!")

Adding a soft body to the scene
-------------------------------

With the simulation context created, we can add a soft (deformable) object. This tutorial demonstrates adding a soft-body cow mesh to the scene using the :meth:`SimulationManager.add_deformable_object` method. The object's geometry and physical parameters are defined through configuration objects:

- :class:`cfg.MeshCfg` for the mesh shape (``cow.obj``)
- :class:`cfg.VolumeDeformableMeshingCfg` for voxelization and simulation mesh resolution
- :class:`cfg.VolumeDeformablePhysicsCfg` for ``attrs`` (``youngs``, ``poissons``, volume density, and ``surface_props``)

.. literalinclude:: ../../../scripts/tutorials/sim/create_softbody.py
   :language: python
   :start-at: # add softbody to the scene
   :end-at: print("[INFO]: Add soft object complete!")

The Code Execution
~~~~~~~~~~~~~~~~~~

To run the script and see the result, execute the following command:

.. code-block:: bash

   python scripts/tutorials/sim/create_softbody.py

A window should appear showing a soft-body cow mesh falling onto a ground plane. To stop the simulation, you can either close the window or press ``Ctrl+C`` in the terminal.

Use this command to run 200 steps on CUDA. The example configures VBD
particle parameters inside Newton's DexUni solver. Omit ``--steps`` to
continue through the periodic soft-body resets.

.. code-block:: bash

   python scripts/tutorials/sim/create_softbody.py --headless --num_envs 1 --device cuda --steps 200

To inspect the deforming collision surface in a browser:

.. code-block:: bash

   python scripts/tutorials/sim/create_softbody.py \
       --viser \
       --viser-soft-body-fps 5

DexSim exposes live soft-body collision vertices but not their triangle
connectivity. The Viser preview therefore uses a stable convex-hull surface:
motion and deformation are visible, while concave details of the original cow
render mesh are intentionally simplified. Lower
``--viser-soft-body-fps`` when publishing large soft bodies or several
environments.

See :doc:`/overview/sim/visualization/viser` for details.

Now that we have a basic understanding of how to create a soft-body scene, let's move on to more advanced topics.
