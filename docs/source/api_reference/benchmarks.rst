Motion generation benchmarks
============================

The optional ``embodichain.extensions.benchmarks.motion_generation`` extension evaluates
shared motion generation across two execution modes — **Offline Planning**
(:class:`~embodichain.extensions.benchmarks.motion_generation.OfflinePlanner`) and
**Online Reactive Control**
(:class:`~embodichain.extensions.benchmarks.motion_generation.OnlineController`) — on
deterministic static ``.safetensors`` workload tiers (``smoke``, ``standard``, ``full``)
across five builtin robots (``franka``, ``piper``, ``ur5``, ``tianji_left``, ``w1``).

Calling from another project
----------------------------

.. code-block:: python

   from embodichain.extensions.benchmarks.motion_generation import (
       format_markdown_report,
       load_suite,
       run_benchmark,
   )

   suites = load_suite("franka_standard")
   report = run_benchmark(
       suites,
       methods=("nmg_offline", "toppra", "nmg_online", "dls_servo"),
       device="cuda",
       compile=False,
       output_dir="./evaluation_results",
   )
   print(format_markdown_report(report))

Installed suite resources and calibrated MorphIt collision spheres resolve
independently of the working directory. Pass ``compile=True`` (or ``--compile``
on the CLI) to pre-warm TorchInductor kernels for batched kinematics and
``pt2``/``weights`` NMG policies before timed trials begin.

The CLI entrypoint is ``embodichain benchmark motion-generation``; the module
form is ``python -m embodichain.extensions.benchmarks.motion_generation``.

API reference
-------------

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation
---------------------------------------------------

.. automodule:: embodichain.extensions.benchmarks.motion_generation
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.cli
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.cli
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.collision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.collision
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.config
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.config
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.contracts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.contracts
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.dataset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.dataset
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.evaluator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.evaluator
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.base
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.curobo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.curobo
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.nmg
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.nmg
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.servo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.servo
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.toppra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.toppra
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.reporting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.reporting
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.robots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.robots
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.runner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.runner
   :members:
   :undoc-members:


embodichain.cli.benchmark
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.cli.benchmark
   :members:
   :undoc-members:
