.. _read-a-robot-in-an-existing-dexsim-world:

MCP
===

Connect a Model Context Protocol (MCP) client to EmbodiChain over local
stdio. EmbodiChain exposes read-only tools and resources over MCP: the catalog
describes installed robot presets, task deployments and physics backends, while
a connected DexSim Runtime session supplies live measurements from a specific
robot.

Install the server
------------------

Install the MCP extra and the official extensions in the environment that
will run the server and the example client.

.. code-block:: bash

   python -m pip install -e '.[mcp]' -e ./extensions

Check the catalog without a World
----------------------------------

Set your client's server executable to ``embodichain`` and its arguments to
``mcp --catalog``. Ask the client to call ``embodichain_list_robots`` or
``embodichain_list_tasks``. Check that the expected presets or deployments
appear. If you run the command in a terminal, it waits for MCP messages
on standard input.

Locate the session and the robot
--------------------------------

For live measurements, install the same EmbodiChain revision in the
DexSim Runtime host environment. Start the host and finalize a scene
containing the robot. The host can serve these queries without a separate
DexSim MCP server.

.. code-block:: bash

   python -m pip install -e . -e ./extensions

List local Runtime sessions and choose the ID for the running host. Replace
the example ID below. Copy the object's exact scene path from the listing:

.. code-block:: bash

   dexsim session list
   export SESSION_ID=dsws_example
   dexsim session status "$SESSION_ID"
   dexsim session exec "$SESSION_ID" 'scene.get_paths()'

If the scene contains two UR5s at paths ``ur5_a`` and ``ur5_b``, select B
with ``object_ref="ur5_b"``. The configuration ID ``URRobot`` and variant
``ur5`` describe the model; ``arm`` selects its six-joint control part.
For another scene, substitute its actual path. An empty session list means
there is no discoverable host in the selected directory; check the host's
session ID and discovery location. Finalize a pending scene on its owner
before querying joints.

Connect, query and reconnect
----------------------------

Run this Python example in the server environment. The client starts the
stdio server and handles the MCP handshake and tool discovery:

.. code-block:: python

   import asyncio
   import os
   import sys

   from mcp import Client, StdioServerParameters

   async def read_once():
       server = StdioServerParameters(
           command=sys.executable,
           args=["-m", "embodichain", "mcp", "--session", os.environ["SESSION_ID"]],
       )
       async with Client(server) as client:
           print([tool.name for tool in (await client.list_tools()).tools])
           reply = await client.call_tool("embodichain_get_robot_state", {
               "object_ref": "ur5_b", "robot_cfg": "URRobot",
               "variant": "ur5", "control_part": "arm",
           })
           if reply.is_error:
               raise RuntimeError(reply.content)
           return reply.structured_content

   print(asyncio.run(read_once()))

Check that ``object_ref`` matches the selected robot. For the UR5 arm,
``joint_names``, ``qpos`` and ``qvel`` should each have six entries. Rerun the
example after moving that robot in the host. The new connection should
report the same session ID and updated measurements.

For another stdio client, use ``embodichain`` with ``mcp --session <ID>``.
Add ``--catalog`` to browse the catalog and read the World manifest over
the same connection. For a custom discovery directory, use
``dexsim session --directory DIR list`` and pass ``--session-directory DIR``
to the EmbodiChain server.

Tools and resources
-------------------

The server flags determine what a client can discover.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Server options
     - Available capabilities
   * - ``--catalog``
     - Service discovery, robot and task metadata, and physics backend
       names. No running World is required.
   * - ``--session ID``
     - ``embodichain_get_robot_state`` reads a live robot by scene path
       and control part. Use ``embodichain_solve_ik`` to check target poses
       without moving the robot.
   * - ``--catalog --session ID``
     - Both sets of tools plus the World manifest for that session.

With the catalog enabled, ``embodichain_list_service_capabilities`` reports
the tools, resources, templates and prompts on the current connection.
The JSON resources include ``embodichain://tasks/catalog`` and
``embodichain://robots/{robot_id}/config``. The combined mode adds
``embodichain://worlds/{session_id}/manifest`` for the connected World.

How a live query reaches the World
-----------------------------------

DexSim Runtime owns the World and executes requests on its owner thread.
EmbodiChain MCP resolves the robot configuration and control part. DexSim
MCP exposes native scene, articulation and simulation operations. Either
server can connect independently to the same Runtime session.

The diagram follows a joint-state request through either server. Each server
connects using the same session ID and selects a host-side handler
through ``Session.invoke()``.

.. mermaid::

   flowchart TB
       client["MCP client process"]
       subgraph ec["EmbodiChain MCP server process"]
           ecTool["embodichain_get_robot_state"]
       end
       subgraph ds["DexSim MCP server process"]
           dsTool["dexsim_get_articulation_state"]
       end
       subgraph host["DexSim Runtime host process"]
           queue["Shared Runtime Session<br/>command queue"]
           subgraph owner["World owner thread"]
               ecRead["EmbodiChain host adapter<br/>Resolve control part and DOF order"]
               dsRead["DexSim native handler<br/>Resolve requested joints or DOF IDs"]
               joints["World / current scene / articulation<br/>get_current_qpos() and get_current_qvel()"]
           end
       end

       client -->|stdio| ecTool
       client -->|stdio| dsTool
       ecTool -->|Session.invoke| queue
       dsTool -->|Session.invoke| queue
       queue --> ecRead
       queue --> dsRead
       ecRead --> joints
       dsRead --> joints

The owner thread dispatches each request to its selected handler. For the
same articulation, both handlers read measured joint positions and velocities.
EmbodiChain returns them in configured control-part order. Each result goes
back through the requesting server; closing its stdio connection leaves the
World running.
See the :doc:`architecture overview <../overview/architecture/index>` for
the project map.

Robot state
-----------

``embodichain_get_robot_state`` returns one measurement without stepping the
World or changing drive targets. This tool supports scalar angular and linear
joint positions and velocities on the DexSim backend, Newton MuJoCo-Warp,
and DexUni scenes whose diagnostics report an enabled MuJoCo solve.

.. code-block:: json

   {"object_ref": "ur5_b", "robot_cfg": "URRobot", "variant": "ur5", "control_part": "arm"}

``object_ref`` selects the live scene instance. ``robot_cfg`` selects the
registered configuration and ``variant`` optionally selects a declared model
variant. ``control_part`` supplies the configured joint selectors and their
order. These checks establish that the selected joints can be read.

The two-UR5 test on Newton MuJoCo-Warp returned the following structured
result with rounded measurements.

.. code-block:: json

   {
     "session_id": "dsws_f02e5024064f4059a9ec76d117cc7519",
     "object_ref": "ur5_b", "topology_revision": 0, "control_part": "arm",
     "joint_names": ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
     "dof_ids": [0, 1, 2, 3, 4, 5],
     "qpos": [-0.60, 0.50, -0.40, 0.30, -0.20, 0.10],
     "qvel": [-0.21, 0.22, -0.23, 0.24, -0.25, 0.26],
     "units": ["rad", "rad", "rad", "rad", "rad", "rad"],
     "step_index": 0, "simulation_time_s": 0.0
   }

At each array index, ``joint_names``, ``dof_ids``, ``qpos``, ``qvel`` and ``units``
describe the same joint. DOF IDs are public state-buffer offsets and can be
nonconsecutive. The host reads current position and velocity in one call on the
World owner thread, without advancing physics between reads. For an angular
joint, ``units[i]`` is ``rad`` and velocity is in rad/s; for a prismatic joint
it is ``m`` and velocity is in m/s. An unavailable measurement fails the call.
The topology revision identifies the scene layout. The native DexSim backend
returns JSON null for both clock fields.

An unknown object path, incompatible control part, overlapping joint
selectors, or a selected multi-DOF joint returns a tool error. Use the
session's current object paths and the selected model's control groups to
diagnose the mismatch.

Control-part IK
---------------

Call ``embodichain_solve_ik`` on a finalized, unscaled URDF articulation.
The host resolves the configured joint selectors and forwards their names
and the current scene limits to DexSim. Targets are in Arena coordinates.

.. code-block:: json

   {
     "object_ref": "ur5_b", "robot_cfg": "URRobot", "variant": "ur5",
     "control_part": "arm", "end_link": "wrist_3_link",
     "targets": [{"position": [0.4, 0.0, 0.3], "rotation_euler_deg": [0, 90, 0]}]
   }

Each target also accepts a rigid 4×4 ``pose``. Optional ``tcp_offset``
is a translation in end-link metres. Each result reports reachability,
pose errors, reached pose and joint positions in the requested control-part
order. The query leaves the robot and clock unchanged. It checks kinematics
only. Collision clearance and trajectories require separate planning.

To send commands to the robot, follow the
:doc:`DexSim Runtime guide <dexsim_session_controllers>`.
