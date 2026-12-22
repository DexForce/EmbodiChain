Follow one experience
---------------------

#. Choose the UR5 baseline and a combined run. Compare the starting layout
   and measured joint and TCP paths at the same task phase.
#. Switch to the Franka carton example. This source uses recorded human
   demonstration data. Inspect the original and retimed trajectories.
#. Compare the RGB and depth views. Appearance variations can share a
   physical rollout. Count physical episodes using the confirmed receipts.

See :doc:`/overview/generative_sim/expansion_engine` for the job lifecycle
and :doc:`/overview/generative_sim/expansion/visual` for how to count
camera observations separately from physical episodes.

The gallery command requires all four selected jobs and their replays to
pass. It leaves the full-suite verdict intact. The existing ``--mode quick``
command returns 2 while required full-suite checks remain unrun. Run
``--mode full`` in a fresh directory for the complete qualification suite.
