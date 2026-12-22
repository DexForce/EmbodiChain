.. _read-a-robot-in-an-existing-dexsim-world:

MCP
===

Connect a Model Context Protocol (MCP) client to EmbodiChain over local
stdio. You can inspect the installed catalog immediately. To read measured
joint positions and velocities, connect to an existing DexSim World.
See :doc:`EmbodiChain MCP <../features/mcp/index>` for the available tools,
resources and response fields.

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

To send commands to the robot, follow the
:doc:`DexSim Runtime guide <dexsim_session_controllers>`.
