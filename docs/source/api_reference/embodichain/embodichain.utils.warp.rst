embodichain.utils.warp
=======================

Compatibility imports for computations now owned by :doc:`embodichain.compute`.
New code should use the computation domain that owns the operation. The
contact-scattering alias loads the simulation sensor package on demand.

.. automodule:: embodichain.utils.warp
   :members:
   :imported-members:

   .. rubric:: Submodules

   .. autosummary::

        kinematics
        kernels
        collision

.. toctree::
   :maxdepth: 1

   embodichain.utils.warp.kinematics

Kernel Operators
----------------

.. automodule:: embodichain.utils.warp.kernels
   :members:
   :imported-members:
   :undoc-members:
   :show-inheritance:

.. toctree::
   :maxdepth: 1

   _autosummary/embodichain.utils.warp.kernels.reshape_tiled_image

Collision
---------

.. automodule:: embodichain.utils.warp.collision
   :members:
   :imported-members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.utils.warp.collision.convex_query
   :members:
   :imported-members:
   :undoc-members:
   :show-inheritance:
