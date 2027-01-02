:orphan:

Rigid manipulation benchmark
============================

The Gym environments in the ``manipulation`` suite implement the
``DifferentiableEnv`` interface. The same task and physics configuration
serve APG, SHAC and PPO. Use the suite registry for task names, held-out
random streams and episode criteria. Validation during training uses a
different stream from the final checkpoint evaluation.

.. code-block:: bash

   embodichain benchmark model-based-rl validate --suite manipulation
   embodichain benchmark model-based-rl run --suite manipulation --tasks gear --methods apg shac ppo --seeds 11 --output outputs/gear

Assembly
--------

The gear tasks use absolute alignment. FORGE gear also tests load,
separation, support and settling during the second after the fingers open.
The Factory pin and FORGE nut keep the pre-timeout measurement in their
terminal success flag. The NIST task runs one policy across a mixed batch
of twelve part types.

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_automate

.. autosummary::

   DiffAutomateEnv

.. autoclass:: DiffAutomateEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_disassemble

.. autosummary::

   DiffDisassembleEnv

.. autoclass:: DiffDisassembleEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_gear

.. autosummary::

   DiffForgeGearEnv

.. autoclass:: DiffForgeGearEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_nut

.. autosummary::

   DiffForgeNutEnv

.. autoclass:: DiffForgeNutEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_pin

.. autosummary::

   DiffForgePinEnv

.. autoclass:: DiffForgePinEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_gear

.. autosummary::

   DiffGearEnv

.. autoclass:: DiffGearEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_nist

.. autosummary::

   DiffNistEnv

.. autoclass:: DiffNistEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_nut

.. autosummary::

   DiffNutEnv

.. autoclass:: DiffNutEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_pin

.. autosummary::

   DiffPinEnv

.. autoclass:: DiffPinEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_rizon4s

.. autosummary::

   DiffRizon4sEnv

.. autoclass:: DiffRizon4sEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_ur10e_140

.. autosummary::

   DiffUr10e140Env

.. autoclass:: DiffUr10e140Env

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_ur10e_85

.. autosummary::

   DiffUr10e85Env

.. autoclass:: DiffUr10e85Env

Lifting
-------

The Panda cube records whether the target was reached at least once.
OpenArm and sheet lifting require opposing contact, height and target
conditions over the final hold window.

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_cube

.. autosummary::

   DiffCubeEnv

.. autoclass:: DiffCubeEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_openarm

.. autosummary::

   DiffOpenarmEnv

.. autoclass:: DiffOpenarmEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_sheet

.. autosummary::

   DiffSheetEnv

.. autoclass:: DiffSheetEnv
