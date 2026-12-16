Motion generation benchmarks
============================

The optional ``embodichain.extensions.benchmarks.motion_generation`` extension evaluates
Motion Planning, Atomic Skills and Affordance Reaching suites from another
Python project. The
benchmark owns case generation, simulation, lifecycle timing, evaluation and
artifact persistence. It consumes the simulation, planning and Atomic Skill
APIs in ``embodichain`` and ships with the
:ref:`official extensions <official-task-environments>`. Callers select a suite and provide planner configuration.

Calling from another project
----------------------------

.. code-block:: python

   from embodichain.extensions.benchmarks.motion_generation import (
       PlannerSpecCfg,
       load_suite,
       run_benchmark,
   )

   suite = load_suite("motion_panda_free_space_smoke")
   suite.protocol.measured_trials = 5
   result = run_benchmark(
       suite,
       planners=[PlannerSpecCfg(id="toppra", adapter="toppra")],
       device="cuda",
       output_root="./evaluation_results",
   )
   print(result.aggregates)
   print(result.report_path)

Installed suite resources resolve independently of the working directory. An
external YAML file resolves its component references relative to that file.
The caller's suite and planner specifications are copied. Explicit ``planners``
replace the suite's planner list and are enabled; omitting the argument selects
the suite's enabled algorithms.

Pass ``adapters={"my_method": MyPlannerAdapter}`` and a matching
``PlannerSpecCfg(adapter="my_method", ...)`` to evaluate a class defined in
another repository. The mapping applies to one call, including overrides of
registered adapter names. Implement ``build()``, ``plan(case)`` and ``close()``;
use ``prepare()`` for distinct lazy initialization. Declare supported
capabilities and return a canonical batched ``PlanResult``. Atomic Skills also
require an exposed ``MotionGenerator`` and the ``atomic_skill`` capability.

Calls own their simulation and return structured results after teardown. Run
host calls serially within a process. ``workers>1`` uses isolated spawned
processes for quality throughput; ``worker_threads`` bounds each worker's CPU
pools. ``prepare_case_manifest()`` freezes inputs without executing a planner.
Parallel execution retains per-worker artifacts and recomputes full-population
metrics from raw trials. Performance replay remains serial, and contended
quality timings are excluded from timing aggregates. Backend-owned randomness
can change stochastic solver outputs across schedules despite matching inputs.
Install the selected backend and resolve its
robot assets as for ordinary EmbodiChain use. The installed command is
``embodichain benchmark motion-generation``; the module form is
``python -m embodichain.extensions.benchmarks.motion_generation``.

Public entry points
-------------------

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation

.. autosummary::

   BenchmarkCase
   BenchmarkRunResult
   PlannerAdapter
   PlannerContext
   PlannerSpecCfg
   SuiteCfg
   load_suite
   run_all_benchmarks
   run_benchmark
   prepare_case_manifest
   resolve_quality_devices

.. autofunction:: embodichain.extensions.benchmarks.motion_generation.run_benchmark

.. autofunction:: embodichain.extensions.benchmarks.motion_generation.prepare_case_manifest

.. autofunction:: embodichain.extensions.benchmarks.motion_generation.load_suite

.. autofunction:: embodichain.extensions.benchmarks.motion_generation.resolve_quality_devices

.. autoclass:: embodichain.extensions.benchmarks.motion_generation.BenchmarkRunResult

.. autoclass:: embodichain.extensions.benchmarks.motion_generation.PlannerAdapter
   :members:

Implementation reference
------------------------

The modules below expose the suite schema, extension contracts, evaluators and
reporting helpers used by the shared runner. Motion Planning geometry and
solved-timing rankings remain separate; Atomic Skills use measured physical
success. Unsupported populations have explicit coverage semantics. Raw trials,
the frozen case manifest, resolved suite, environment metadata and aggregate
schema are persisted together with each report.


embodichain.extensions.benchmarks.motion_generation.aggregation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.aggregation
   :members:
   :undoc-members:
   :exclude-members: aggregate_generalization

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.aggregation

.. autosummary::

   aggregate_generalization


embodichain.extensions.benchmarks.motion_generation.api
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.api

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.api

.. autosummary::

   run_benchmark
   prepare_case_manifest


embodichain.extensions.benchmarks.motion_generation.artifacts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.artifacts
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.atomic_skill
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.atomic_skill
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.cli
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.cli
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.config
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.config
   :members:
   :undoc-members:
   :exclude-members: load_suite

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.config

.. autosummary::

   load_suite


embodichain.extensions.benchmarks.motion_generation.contracts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.contracts
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.embodiments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.embodiments
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.evaluation
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.generalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.generalization
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.limits
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.metrics

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.metrics

.. autosummary::

   TimedCall
   compute_case_outcomes
   compute_waypoint_errors
   get_pose_err
   make_failure_outcomes
   match_ordered_waypoints
   timed_call


embodichain.extensions.benchmarks.motion_generation.metrics.performance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.metrics.performance
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.metrics.stats
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.metrics.stats
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.metrics.trajectory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.metrics.trajectory
   :members:
   :undoc-members:
   :exclude-members: resolve_dynamic_limit, resolve_velocity_limits

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.metrics.trajectory

.. autosummary::

   resolve_dynamic_limit
   resolve_velocity_limits


embodichain.extensions.benchmarks.motion_generation.models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.models
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.parallel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Validate explicit visible CUDA devices before creating quality workers or a
simulator. The package-level ``resolve_quality_devices`` export is the public
entry point for external benchmark hosts.

.. automodule:: embodichain.extensions.benchmarks.motion_generation.parallel
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.planners

.. autosummary::

   CuroboAdapter
   IkInterpolateAdapter
   NmgOnnxAdapter
   PlannerAdapter
   PlannerContext
   ToppraAdapter


embodichain.extensions.benchmarks.motion_generation.planners.base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.base
   :members:
   :undoc-members:
   :exclude-members: PlannerAdapter

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.planners.base

.. autosummary::

   PlannerAdapter


embodichain.extensions.benchmarks.motion_generation.planners.curobo
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.curobo
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.ik_interpolate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.ik_interpolate
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.nmg_onnx
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.planners.toppra
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.planners.toppra
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.registry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.registry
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

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.robots

.. autosummary::

   DualArmProvider
   FrankaPandaProvider
   FrankaPgiProvider
   FrankaRobotiqProvider
   RobotProvider
   UR5PgiProvider
   UR5Provider


embodichain.extensions.benchmarks.motion_generation.robots.base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.robots.base
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.robots.dual_arm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.robots.dual_arm
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.robots.franka
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.robots.franka
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.robots.ur5
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.robots.ur5
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.runner
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.runner
   :members:
   :undoc-members:
   :exclude-members: BenchmarkRunResult

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.runner

.. autosummary::

   BenchmarkRunResult


embodichain.extensions.benchmarks.motion_generation.scenarios
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios

.. currentmodule:: embodichain.extensions.benchmarks.motion_generation.scenarios

.. autosummary::

   AffordanceReachingScenario
   AtomicObjectHandle
   AtomicSkillCaseProvider
   AtomicSkillScenario
   atomic_object_kind_names
   atomic_skill_provider_names
   create_atomic_object
   create_atomic_skill_provider
   FreeSpaceScenario
   register_atomic_object_kind
   register_atomic_skill_provider
   ScenarioEvaluation
   ScenarioProvider


embodichain.extensions.benchmarks.motion_generation.scenarios.affordance_reaching
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Projects hash-bound Atomic task geometry into complete ordered reaching requests.
The independent geometry verdict excludes hand actions and object dynamics;
AxisAlign retains its frozen full-pose realization. Original Atomic evidence
remains a separate protocol.

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.affordance_reaching
   :members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_case_utils
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_case_utils
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_contact_cases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_contact_cases
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_evaluation
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_grasps
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_grasps
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_manipulation_cases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_manipulation_cases
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_motion_cases
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_motion_cases
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_objects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_objects
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_policy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_policy
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_replay
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_replay
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.atomic_skill
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.base
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.base
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.scenarios.free_space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.scenarios.free_space
   :members:
   :undoc-members:


embodichain.extensions.benchmarks.motion_generation.video
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.extensions.benchmarks.motion_generation.video
   :members:
   :undoc-members:


embodichain.cli.benchmark
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: embodichain.cli.benchmark
   :members:
   :undoc-members:
