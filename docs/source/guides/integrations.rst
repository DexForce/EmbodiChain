Integrations
============

Train a policy with an external framework, query a robot from an agent, or
run a controller in an existing simulation.

Learning Frameworks
-------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: LeRobot
      :link: lerobot
      :link-type: doc

      Collect demonstrations, train an ACT policy and evaluate it in simulation.

   .. grid-item-card:: RLinf
      :link: rlinf
      :link-type: doc

      Connect RLinf training workers to EmbodiChain environments.

Runtime & Agent Integration
---------------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: MCP
      :link: mcp
      :link-type: doc

      Connect an MCP client to browse the catalog or read a robot's joint state.

   .. grid-item-card:: DexSim Runtime
      :link: dexsim_session_controllers
      :link-type: doc

      Attach a policy or an Atomic Skill controller to a robot in a running World.

.. toctree::
   :hidden:
   :maxdepth: 1

   lerobot
   rlinf
   mcp
   dexsim_session_controllers
