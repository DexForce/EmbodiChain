
.. _tutorial_create_basic_env:

Creating a Basic Environment
============================

.. currentmodule:: embodichain.lab.gym

Build a Gymnasium loop around a UR10. The script samples commands near
a starting pose and moves a visual target. You will inspect the observation
returned by ``step()`` before introducing a policy.

**Expected result** — Ten episodes of 100 control steps, with step counts
and throughput printed after each episode.

.. code-block:: bash

   python scripts/tutorials/gym/random_reach.py --headless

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

Try it yourself
---------------

Uncomment the assignment in ``_extend_obs`` and print
``obs["cube_position"].shape`` after the first step. Compare one arena with
``--num-envs 4``. You should see one XYZ row per arena. Move the readout
before the next call to ``step()`` and check that it still describes the same
observation.

Move the observation into configuration
---------------------------------------

When several tasks need the same observation, declare a manager term.
This W1 example adds a fork pose under a user-selected key.

.. literalinclude:: ../../../scripts/tutorials/gym/modular_env.py
   :language: python
   :pyobject: ObsCfg

Use ``with gym.make(...) as env:`` around the episode loop. The environment
owns its simulation. When the block ends, Gym finishes pending writes and
releases the simulation.

.. dropdown:: Complete Gym loop

   .. literalinclude:: ../../../scripts/tutorials/gym/random_reach.py
      :language: python

See :doc:`modular_env` to add reset and interval events. To save an
episode continue with :doc:`data/record`.
