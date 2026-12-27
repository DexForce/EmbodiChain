Extensions
==========

The ``embodichain-extensions`` source package provides these packages under
``embodichain.extensions``. Follow the
:ref:`installation instructions <official-task-environments>` to install
the matching SDK and extensions.
Use ``embodichain doctor`` to check both versions and import paths.

.. grid:: 1 2 2 2
   :gutter: 2

   .. grid-item-card:: Robots

      Robot presets, configuration classes, and catalog resolution.

      +++

      :doc:`Robot API <../robot_catalogs>`

   .. grid-item-card:: Tasks

      Task environments, deployment configurations, and reusable components.

      +++

      :doc:`Task deployments </resources/task/deployments>` ·
      :doc:`Locomotion API <../locomotion_tasks>`

   .. grid-item-card:: Models

      Policy and dynamics models with inference and training interfaces.

      +++

      :doc:`Model API <../model_catalogs>`

   .. grid-item-card:: Benchmarks

      Evaluation suites for motion planning, Atomic Skills, and affordance reaching.

      +++

      :doc:`Motion generation benchmark API <../benchmarks>`

   .. grid-item-card:: Sensors

      The bundled VLP-16 preset for configuring a 16-channel ray LiDAR.

      +++

      :ref:`Sensor preset API <official-sensor-presets>`

   .. grid-item-card:: Solvers

      Native Newton adapters for deploying learned dynamics models.

      +++

      :py:class:`~embodichain.extensions.solvers.physics.nerd.provider.NeRDProvider` ·
      :py:class:`~embodichain.extensions.solvers.physics.worldparticle.provider.WorldParticleProvider`

.. toctree::
   :maxdepth: 2
   :hidden:

   Robots <../robot_catalogs>
   Locomotion Tasks <../locomotion_tasks>
   Models <../model_catalogs>
   Benchmarks <../benchmarks>
