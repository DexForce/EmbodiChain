.. _tutorial_modular_env:

Creating a Modular Environment
==============================

.. currentmodule:: embodichain.lab.gym

Use the official W1 preset, a stereo camera and a fork to compare
reset events with interval events. Install the official extensions and a
rendering runtime. The first run may download robot, tableware and texture
assets. The script performs five resets with 100 zero-action steps each.

.. code-block:: bash

   python scripts/tutorials/gym/modular_env.py --headless --seed 7

:download:`Download modular_env.py <../../../scripts/tutorials/gym/modular_env.py>`
and run ``python modular_env.py --headless --seed 7`` in the download directory.

Choose the observation
----------------------

A manager can publish a field on every step. ``SceneEntityCfg(uid="fork")``
selects a scene object. The name ``fork_pose`` selects the key you will
read from the observation.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :pyobject: ObsCfg

Decide when the scene changes
-----------------------------

``ExampleEventCfg`` registers three operations. At reset the environment
selects a fork and samples its mass between 0.1 and 2.0 kg. Every 25
control steps it changes the table's visual material. The seed makes
the initial selection reproducible.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :pyobject: ExampleEventCfg

Read a pose after reset and after one step
------------------------------------------

``ExampleCfg`` binds the event and observation terms to the W1 scene.
The pose tensor contains a 4 × 4 transform per arena. The slice
``[:, :3, 3]`` reads its translation in metres. Zero actions keep the
commands fixed while the scene evolves.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :start-at: with gym.make(
   :dedent: 4

Try it yourself
---------------

Rename the observation to ``utensil_pose`` and update the two readouts.
Which identifier should stay unchanged?

.. dropdown:: Check your prediction

   Keep the scene UID ``fork``. Renaming an observation changes the
   dictionary key, while the manager still reads the same object.

Change ``interval_step`` from 25 to 50. Predict how many material changes
you will see in 100 steps and compare them with the reset events.

.. dropdown:: Robot, camera and scene configuration

   .. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
      :language: python
      :pyobject: ExampleCfg

.. dropdown:: Complete code for modular_env.py

   .. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
      :language: python

Continue to :doc:`task_program` to bind a task to an environment, or
:doc:`data/record` to save and replay an episode.
