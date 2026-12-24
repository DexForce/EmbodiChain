
.. _tutorial_create_basic_env:

Creating a Basic Environment
============================

.. currentmodule:: embodichain.lab.gym

Build a Gymnasium loop around a UR10. The script samples commands near
a starting pose and moves a visual target. You will inspect the observation
returned by ``step()`` before introducing a policy.

Expect ten episodes of 100 control steps. Each prints the first measured
cube position in metres and the number of steps per second.

.. code-block:: bash

   python scripts/tutorials/gym/random_reach.py --headless

:download:`Download random_reach.py <../../../scripts/tutorials/gym/random_reach.py>`
and run ``python random_reach.py --headless`` in the download directory.

Declare the robot
-----------------

A registered environment connects a Gym ID to a class. During scene
construction, declare the UR10 before preparing physics. Once the model
exists, read the joint limits to define the action space.

.. literalinclude:: ../../../scripts/tutorials/gym/random_reach.py
   :language: python
   :start-at: def _declare_robot
   :end-at: return robot
   :dedent: 4

Connect actions and observations
---------------------------------

The environment moves a visual cube on every step. The example sends
random joint commands near the initial pose. It does not train a policy.

.. literalinclude:: ../../../scripts/tutorials/gym/random_reach.py
   :language: python
   :start-at: def _update_sim_state
   :end-at: return obs
   :dedent: 4

Run the Gym loop
----------------

The environment owns the simulation. ``gym.make()`` opens it, ``reset()``
starts an episode, and ``step()`` advances it by one control interval.
Leaving the block releases the environment and simulation together.

.. literalinclude:: ../../../scripts/tutorials/gym/random_reach.py
   :language: python
   :start-at: with gym.make(
   :end-at: print("Cube positions
   :dedent: 4

Try it yourself
---------------

Run with ``--num-envs 4``. How many XYZ rows do you expect in
``obs["cube_position"]``? Which axis changes when you double the
number of arenas?

.. dropdown:: Check your prediction

   One row represents one arena. The tensor grows from ``(4, 3)`` to
   ``(8, 3)``. The six UR10 joint commands belong to the action tensor.
   Print ``action.shape`` to see the difference.

.. dropdown:: Complete Gym loop

   .. literalinclude:: ../../../scripts/tutorials/gym/random_reach.py
      :language: python

See :doc:`/overview/gym/runtime` for episode boundaries and partial resets.
Use :doc:`modular_env` to add reset and interval events. To save an
episode continue with :doc:`data/record`.
