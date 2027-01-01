MCP and DexSim session API
==========================

See :doc:`../../guides/mcp` to connect a client and inspect the tool request
and response contract.

Server lifecycle
----------------

.. currentmodule:: embodichain.mcp.server

.. autosummary::

   create_server
   serve

.. autofunction:: create_server
.. autofunction:: serve

The command-line adapter is :func:`embodichain.cli.mcp.main`.

.. autofunction:: embodichain.cli.mcp.main

Host measurements
-----------------

A control-part observation contains aligned joint names, measured positions,
measured velocities, and position units. A DexSim Session result adds object
identity, topology-specific DOF indices, and the available clock to those
same fields.

.. autoclass:: embodichain.lab.observations.joints.ControlPartJointState

.. autoclass:: embodichain.lab.observations.joints.SessionJointState

.. currentmodule:: embodichain.lab.sim.dexsim_session.robot_state

.. autosummary::

   read_robot_state
   run

.. autofunction:: read_robot_state
.. autofunction:: run

The package-level aliases :func:`embodichain.lab.sim.dexsim_session.read_robot_state`
and :func:`embodichain.lab.sim.dexsim_session.run` preserve the original
Python and Runtime invocation paths.

.. currentmodule:: embodichain.lab.sim.dexsim_session

.. autosummary::

   read_robot_state
   run

Control-part inverse kinematics
-------------------------------

.. autofunction:: embodichain.lab.sim.dexsim_session.ik.run

Session robot controllers
-------------------------

Policy Adapters that DexSim's ``ControlHub`` runs on one robot of a Runtime
session; see :doc:`../../guides/dexsim_session_controllers`. The host imports
each adapter by its full ``module:Class`` path; capability YAMLs declare which
ones a deployment enables.

.. currentmodule:: embodichain.lab.sim.dexsim_session.capabilities

.. autosummary::

   attach_capability
   capability_controls
   describe_command
   ground_skill
   load_capability
   run

.. autofunction:: attach_capability
.. autofunction:: capability_controls
.. autofunction:: describe_command
.. autofunction:: ground_skill
.. autofunction:: load_capability
.. autofunction:: run

The standalone DexPilot plugin in ``dexpilot-plugins/plugins/embodichain``
supplies capability YAMLs and launches the SDK's MCP server. Other clients can
pass their own YAML directory with ``--capabilities``.

.. currentmodule:: embodichain.mcp.capabilities

.. autosummary::

   create_server
   main

.. autofunction:: create_server
.. autofunction:: main

.. currentmodule:: embodichain.lab.sim.dexsim_session.policies

.. autosummary::

   attach_motion_profile
   run

.. autofunction:: attach_motion_profile
.. autofunction:: run

.. currentmodule:: embodichain.lab.sim.dexsim_session.skills

.. autosummary::

   AtomicSkillAdapter
   SessionRigidObject
   assemble_robot_urdf
   bind_session_robot
   resolve_session_robot_cfg
   session_rigid_objects
   skill_fields

.. autoclass:: AtomicSkillAdapter
.. autoclass:: SessionRigidObject
.. autofunction:: assemble_robot_urdf
.. autofunction:: bind_session_robot
.. autofunction:: resolve_session_robot_cfg
.. autofunction:: session_rigid_objects
.. autofunction:: skill_fields

.. currentmodule:: embodichain.lab.sim.dexsim_session.act

.. autosummary::

   ACTAdapter

.. autoclass:: ACTAdapter

.. currentmodule:: embodichain.lab.sim.dexsim_session.rp1

.. autosummary::

   RP1ClipAdapter

.. autoclass:: RP1ClipAdapter
