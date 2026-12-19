Reach four different targets
============================

**Challenge** — Position one cube per arena, move each flange 25 cm above
its own cube and report the errors in millimetres. Use the official extensions
and run from the repository root.

.. code-block:: bash

   python -m scripts.tutorials.basics.parallel

Predict the four rows
---------------------

Imagine an overhead view. The cubes start at different Y positions between
−0.10 m and +0.10 m. Each table has its own origin. Should the spacing
between arenas appear in the targets?

.. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
   :language: python
   :start-at: poses = cube.get_local_pose
   :end-at: reach(sim, robot, targets)
   :dedent: 8

After settling, each measured centre has three coordinates. Adding 0.25 to
the Z column preserves the association between rows. The same :doc:`reach`
function now receives a tensor with shape (4, 3). It measures every result.

Try it yourself
---------------

Change only the first row's Y coordinate to -0.05. Which target should change?
Then compute the largest error across the four rows.

.. dropdown:: Check your answer

   The other three goals stay in their local frames. Arena spacing only
   changes the world view. Use ``error.max() * 1000`` inside ``reach()``.
   In the reference CPU run the largest error was about 3.1 mm. Use your
   own measurements when changing the targets.

.. dropdown:: Complete batch script

   .. literalinclude:: ../../../../scripts/tutorials/basics/parallel.py
      :language: python

Choose :doc:`robot manipulation <../manipulation/index>`, :doc:`data generation <../data/index>` or :doc:`learning <../learning/index>`.
The :doc:`Streaming DAgger demo </examples/streaming>` also evaluates
multiple goals in parallel.
