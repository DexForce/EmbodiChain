Tutorials
=========

Use four short experiments to make a Panda arm reach above a cube.
Then choose a project. Run the scripts from a :doc:`source checkout </quick_start/install>`.
With an installed SDK, you can also :doc:`try a demo </examples/index>`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      .. image:: /_static/tutorials/panda_tabletop.png
         :alt: Panda mounted on a table next to the red cube.

   .. grid-item::

      **Start with one cube**

      #. :doc:`Build a simulation <basics/scene>`
      #. :doc:`Control a robot <basics/control>`
      #. :doc:`Reach a target <basics/reach>`
      #. :doc:`Run four arenas <basics/parallel>`

      All four use Newton with DexUni on CPU. Add the official extensions for lesson two.
      You can skip rendering throughout.

Choose a project
----------------

.. grid:: 1 1 3 3
   :gutter: 2

   .. grid-item-card:: Build a task
      :link: manipulation/index
      :link-type: doc

      Plan a grasp, describe a sequence and expose observations in Gym.

   .. grid-item-card:: Generate data
      :link: data/index
      :link-type: doc

      Capture RGB-D, replay one trajectory and vary a scene.

   .. grid-item-card:: Train a policy
      :link: learning/index
      :link-type: doc

      Learn from rewards, action labels or camera observations.

Ready for online learning? Follow :doc:`Advanced Tutorials <advanced/index>`
or :doc:`inspect a recorded Streaming DAgger run </examples/streaming>`.
For cloth, sensors, USD and custom solvers, see :doc:`simulation/index`.

.. toctree::
   :hidden:
   :maxdepth: 2

   basics/index
   manipulation/index
   data/index
   learning/index
   advanced/index
