Creating a soft-body simulation
===============================

.. currentmodule:: embodichain.lab.sim

How does a surface mesh become a deformable solid? Load a cow mesh,
generate a volume for physics, then compare its impact and recovery
with the :doc:`cloth panel <create_cloth>`.

The Code
~~~~~~~~

Use the CUDA physics setup from :doc:`basics/cloth_contact`. The
commands below include a bounded run and an interactive view.

.. dropdown:: Code for create_softbody.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/sim/create_softbody.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~

Configuring the simulation
--------------------------

The script uses the composed DexUni kernel on CUDA.
Six solver substeps divide each 10 ms physics step. The VBD options
control the particle solve and the contact settings govern interaction
with the ground.

.. literalinclude:: ../../../scripts/tutorials/sim/create_softbody.py
   :language: python
   :start-at: physics_cfg=NewtonPhysicsCfg(
   :end-before: visualization=visualization_cfg_from_args
   :dedent: 8

Adding a soft body to the scene
-------------------------------

The OBJ file describes the outside of the object.
``VolumeDeformableMeshingCfg`` controls the resolution of the volume
used for simulation. ``VolumeDeformablePhysicsCfg`` sets material
properties including Young's modulus, Poisson's ratio and density.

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

Try increasing ``youngs`` with the meshing parameters unchanged. Compare
the deformation on impact. Next, :doc:`press a die into clay <advanced/plasticity>`
to see what remains after unloading, or
:doc:`compare two gel stiffnesses with DexUniCHA <advanced/multiphysics>`.
