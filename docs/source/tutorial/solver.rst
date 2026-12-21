
.. _tutorial_solver:

Follow a straight line with SRS inverse kinematics
=======================================================

.. currentmodule:: embodichain.lab.sim.motion.solvers

Overview
~~~~~~~~

The ``solver`` module in EmbodiChain provides a unified and extensible interface for robot kinematics computation, including forward kinematics (FK), inverse kinematics (IK), and Jacobian calculation. It supports multiple solver backends (e.g., Pinocchio, OPW, SRS, PINK, PyTorch) and is designed for both simulation and real-robot applications.

Key Features
------------
- **Unified API**: Abstract base class (`BaseSolver`) defines a common interface for all solvers.
- **Multiple Backends**: Supports Pinocchio, OPW, SRS, PINK, PyTorch, and differential solvers.
- **Flexible Configuration**: Easily switch solver type and parameters via configuration.
- **Batch and Single Query**: Supports both batch and single FK/IK/Jacobian queries.
- **Extensible**: New solvers can be added by subclassing `BaseSolver` and implementing required methods.

The Code
~~~~~~~~

The tutorial corresponds to the ``srs_solver.py`` script in the ``scripts/tutorials/sim`` directory.

.. dropdown:: Code for srs_solver.py
    :icon: code

    .. literalinclude:: ../../../scripts/tutorials/sim/srs_solver.py
        :language: python
        :linenos:

Compare the target and the solution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After :doc:`robotics/reach`, try a seven-joint W1 left arm with the official
extensions and a display. The script samples a straight line while preserving
the starting orientation.

.. code-block:: bash

   python scripts/tutorials/sim/srs_solver.py --num-steps 50

.. literalinclude:: ../../../scripts/tutorials/sim/srs_solver.py
   :language: python
   :start-at: arm_name = "left_arm"
   :end-at: target_poses[:, :3, 3] += interpolation.unsqueeze(1) * offset

Each waypoint can have multiple IK solutions. Inspect the joint changes and
the translation error after computing FK on the selected solution.
Repeat with 100 waypoints. Does the largest joint change get smaller?
The same TCP pose can be achieved with different elbow configurations.

For a single FK → IK → FK comparison run
``embodichain run-example sim/motion/solvers/srs_solver`` with a viewer.
See :doc:`/overview/sim/motion/solvers/index` for solver configuration.

See Also
~~~~~~~~
- :ref:`tutorial_motion_generator` — Motion Generator
- :ref:`tutorial_create_basic_env` — Basic Environment Setup
