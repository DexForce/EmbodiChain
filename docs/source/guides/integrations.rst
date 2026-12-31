Integrations
============

Connect a model or scene generator to GenSim, train a policy with an
external framework, or control a running simulation from an agent.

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

Generative Simulation
---------------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: External Scene Providers
      :link: scene_providers
      :link-type: doc

      Bring a complete scene generator into a GenSim run and qualify its output.

   .. grid-item-card:: Configure Model Services
      :link: gensim_model_services
      :link-type: doc

      Choose models for individual roles, configure profiles or supply an adapter.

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
   scene_providers
   gensim_model_services
   mcp
   dexsim_session_controllers
