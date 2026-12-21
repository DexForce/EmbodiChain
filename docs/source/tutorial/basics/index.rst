Fundamentals
============

Run these four scripts from the repository root in order, or start with any
lesson. Each builds its own scene and stops after a fixed step budget. Keep the
same table frame and check the printed measurements before changing a parameter.

The shared ``make_sim()`` selects Newton with the DexUni solver on CPU.
One update advances 10 ms of simulated time. The camera exercise also
needs a GPU for rendering.

.. toctree::
   :maxdepth: 1

   01 · Build a simulation <scene>
   02 · Control a robot <control>
   03 · Reach a target <reach>
   04 · Parallel simulation <parallel>

The first lesson needs only the core SDK. Install the paired extensions
before adding the arm. All four run without a display or camera.
