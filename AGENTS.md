# EmbodiChain — Developer reference

## Project context

Read `agent_context/MAP.yaml` first for project context or code navigation,
then follow [.agents/skills/project-dev-context/SKILL.md](.agents/skills/project-dev-context/SKILL.md).
Load only the matched overview; follow its detail links when the request needs
them. Verify relevant facts against current code before recommending a change.
`MAP.yaml` is the sole topic inventory; conventions are loaded for context
maintenance, not ordinary reads. Skip `docs/source/` during ordinary code
navigation unless the user asks for Sphinx documentation or the change
requires user-facing Sphinx documentation review (below).

Canonical skills live under `.agents/skills/`. `.claude/skills/` and
`.github/copilot/` contain thin adapters, not independent instructions.

## Package and architecture

The distribution and primary import package are **`embodichain`**, lowercase
and one word. The repository directory is `EmbodiChain`. The optional
`embodichain-extensions` distribution ships the official `tasks`, `robots`,
`scenes`, `models`, `playground`, `solvers`, `sensors`, and `benchmarks` packages. Put their
sources and resources in `extensions/src/embodichain/extensions/<name>/` and import them as
`embodichain.extensions.<name>`. Declare their packaged resources and entry points
in `extensions/pyproject.toml`. Install the paired workspace with
`python -m pip install -e . -e ./extensions` or `uv sync --locked --all-packages`.
Keep the shared `VERSION`, plugin entry points, and installed data paths aligned.

| Area | Owner |
|---|---|
| CLI dispatch / task discovery | `embodichain/cli/` |
| Shared numerical algorithms | `embodichain/compute/` |
| Shared asset downloads, cache and registry | `embodichain/data/` |
| Online datasets and depth video | `embodichain/data_pipeline/` |
| Scene Engine and SimReady generation | `embodichain/gen_sim/` |
| Planner registration and provider discovery | `embodichain/planner_registry.py` |
| Pure-metadata robot, policy, scene, and demo catalogs | `embodichain/{robot,policy,scene,demo}_registry.py` |
| Tensor graph execution and neural planner contracts | `embodichain/learning/inference/` |
| Simulation world, objects, sensors, solvers, planning, scene services | `embodichain/lab/sim/` |
| Gym environments and manager functors | `embodichain/lab/gym/` |
| Task Program language, semantics, compiler, runtime and integrations | `embodichain/lab/task_program/` |
| Robot-policy composition, scene validation, and Playground sessions | `embodichain/lab/policy/` |
| Camera display and browser visualization | `embodichain/lab/visualization/` |
| RL algorithms, policies, collectors and trainers | `embodichain/learning/rl/` |
| Real-device controllers / standalone tools | `embodichain/lab/devices/`, `embodichain/toolkits/` |
| Shared config and math utilities | `embodichain/utils/` |
| Official task entry points / components / deployments | `extensions/src/embodichain/extensions/tasks/` |
| Official reusable scenes, prefabs, and domain scene providers | `extensions/src/embodichain/extensions/scenes/` |
| Official model implementations and policy adapters | `extensions/src/embodichain/extensions/models/` |
| Official Playground providers, demos, scenarios and presentations | `extensions/src/embodichain/extensions/playground/` |
| Official sensor presets | `extensions/src/embodichain/extensions/sensors/` |
| Concrete robot configurations / model-owned asset definitions / calibrated defaults | `extensions/src/embodichain/extensions/robots/` |

Generic robot runtime/configuration and dual-arm composition remain in
`embodichain/lab/sim/`; lightweight catalog resolution lives in
`embodichain/robot_registry.py`. Concrete robot presets register
through the `embodichain.robots` catalog entry point. Concrete presets and migrated model-owned asset definitions use vendor/model
namespaces in `embodichain.extensions.robots`. Shared download/cache machinery stays in
`embodichain/data`; the `embodichain.assets` entry point registers robot assets.
Concrete presets import from `embodichain.extensions.robots`; `embodichain.lab.sim.robots` owns only generic
dual-arm composition.

Reusable scene contracts follow the same core/extension split. Pure-metadata
catalogs live in `embodichain/scene_registry.py` (`embodichain.scenes` entry
point) and `embodichain/demo_registry.py` (`embodichain.playground_demos` entry
point) with zero runtime imports (`torch`, `dexsim`, `open3d`, `embodichain.lab`,
`embodichain.data`). Policy-free provider protocols and cross-subsystem bridges
(`provider.py`, `providers.py`, `gym_adapter.py`, `expansion_bridge.py`) live
in `embodichain/lab/sim/scene/`. Official reusable scenes, prefabs, and domain
providers live in `embodichain.extensions.scenes` and must never import
`embodichain.lab.policy`, `embodichain.extensions.playground`, or
`embodichain.extensions.tasks`. Host-owned Playground execution (`DirectSceneSession`,
`validate_scene_spec`, `run_scene_playground`, `run_demo_playground`) remains
in `embodichain/lab/policy/` with no parallel `lab/playground` runtime.

Shared numerical algorithms belong to `compute/<domain>/`, with Warp kernels
under private `_warp/` packages. Compute must not import `lab`, simulation
objects or environment managers. Stateful solvers remain in `lab/sim/motion/solvers`;
contact-data adaptation belongs to sensors. New trajectory consumers import
`embodichain.compute.trajectory`; existing `utils/warp` and pure
`lab/sim/utility/action_utils` exports remain compatibility surfaces.

Simulation motion APIs live under `embodichain.lab.sim.motion.{solvers,planners,workspace,expansion}`.
`motion/motion_generator.py` owns `MotionGenerator`, `MotionGenCfg`, and
`MotionGenOptions`, composing the planner backends. Planners do not re-export it.
The motion parent and workspace analyzer exports remain lazy to preserve Robot
initialization. Trajectory augmentation owns candidates, operators, coverage and
generation bookkeeping; execution, reset and persistence belong to host integrations.

## Task ownership

Official robot defaults and examples name end-effector control groups `eef`
(single arm) or `left_eef` / `right_eef` (dual arm), alongside `arm` or
`left_arm` / `right_arm`. This is a naming convention, not a schema restriction:
custom control-part names remain valid and must not be automatically rewritten.
URDF component, link and joint names are separate identifiers and retain their
asset-defined spelling. Capabilities come from explicit configuration, not names.

Organize official tasks by family, optional subdomain and task identity.
Keep import registration in the task-named module at
`extensions/src/embodichain/extensions/tasks/<category-path>/<task>.py`; configs belong
under `extensions/src/embodichain/extensions/tasks/configs/tasks/<category-path>/<task>/`. Do not add a
same-named Python package for one entry point or `scenario` / `mdp` modules when
existing config fields and manager functors express the task.

Physical environments, robot/sensor embodiments, and Task Program semantic
integration have separate owners. Component selections cannot duplicate the
inline fields they own. A supported configuration-defined Task Program may
omit the Python task module. Follow the authoritative
[configuration and registration contract](agent_context/topics/env-framework/configuration.md)
and `/add-task-env` before adding a deployment.

Every inline runnable Gym config and reusable physical environment declares
exactly one `physics: default|newton` backend. An environment component owns
its optional matching `physics_config`; a deployment cannot repeat or override
either field. Launcher `--physics` may confirm the file-owned backend but does
not switch it. Use a separate environment config for each backend.

## Code and validation

- When task analysis identifies algorithmic complexity, data layout, batching,
  memory use or synchronization costs as material to the implementation,
  design and implement from a systems and HPC engineering perspective using
  [implement-performance](.agents/skills/implement-performance/SKILL.md).
  Preserve numerical correctness and public contracts; validate material
  performance claims with representative measurements using `/benchmark`.
- Run **`black==26.10.1`**, using `black .`, before every commit.
- Use `/pre-commit-check` for proportional checks. Production fixes/features
  need focused behavioral coverage; existing tests may suffice. Before and after
  adding or extending tests, apply the
  [test necessity review](.agents/skills/add-test/SKILL.md#test-necessity-review).
  Add only cases that close meaningful coverage gaps.
- Treat `scripts/tutorials/**` as examples, not production API test targets. Do
  not create or expand tests whose primary subject is a tutorial, and do not
  import tutorial scripts into new tests, unless the user explicitly requests
  tutorial test coverage.
- When a change affects both a tutorial and production code, test the underlying
  production contract instead. For tutorial-only changes, use existing
  syntax/import/static checks and do not add a new test file unless requested.
- For new, original source files, default to `The EmbodiChain Project Developers`
  and the creation year in the [Apache-2.0 header](CONTRIBUTING.md#licensing-contributions).
  Leave existing headers unchanged and preserve third-party notices.
- Add `from __future__ import annotations`; fully annotate public APIs, prefer
  `A | B`, and guard circular imports with `TYPE_CHECKING`.
- Use `@configclass` for configuration objects. Annotated `MISSING` defaults
  require `cfg.validate()` after assembly; construction may leave them unresolved.
- Define `__all__` for public modules. Use Google-style docstrings with Sphinx
  directives where they explain non-obvious behavior.
- Manager functors have manager-specific signatures; use `/add-functor`.
- Update public API docs with `/update-api-docs`; the read-only coverage gate is
  `python docs/scripts/check_api_docs.py`. Sphinx sources live in `docs/source/`;
  build with `pip install -r docs/requirements.txt`, then `make -C docs html`.
  For locale errors use `LC_ALL=C.UTF-8` and `LANG=C.UTF-8`.
- When routed behavior changes, review affected context and mapped user docs in
  the same change:
  `python .agents/skills/project-dev-context/scripts/context.py affected --base origin/main --explain`.
  Follow the context skill's no-update/revise/add decision. Review does not
  require an edit when guidance remains accurate and sufficient; state the
  reason in the PR or task result.
- When a change introduces or materially alters user-facing capabilities, CLI
  commands or flags, configuration schemas or defaults, workflows, training or
  simulation modes, supported capability matrices, or breaking behavior, update
  the owning Sphinx documentation under `docs/source/` (`overview/`, `guides/`,
  `tutorial/`, `features/`, `resources/`) in the same PR. Do not substitute
  standalone `docs/architecture/*.md` design notes for user-facing Sphinx
  documentation; `docs/architecture/` owns architecture-explorer data and
  internal cross-subsystem design records, not user guides. Validate changed
  Sphinx pages with `python -m sphinx -b dummy docs/source docs/build/docs-check`
  when Sphinx is available.

## Contribution routes

Use `.github/ISSUE_TEMPLATE/bug.md` for `[Bug Report]` issues with a minimal
reproduction and commit/OS/GPU/CUDA/driver details; check duplicates first.
Use `.github/ISSUE_TEMPLATE/proposal.md` for `[Proposal]` motivation and scope.
Keep branches and PRs focused on one logical change and use the PR template.

| Skill | Use |
|---|---|
| `/project-dev-context` | Navigate, read, refresh or add project context |
| `/add-task-env` | Select environment-only, handwritten expert, Task Program or RL task route |
| `/add-task-program` | Author, integrate, deploy, validate or repair a program |
| `/debug-task-program` | In a staged Codex job only; otherwise use the [operator CLI](embodichain/gen_sim/task_program_agent/README.md#usage) |
| `/add-embodiment-component` | Reuse a robot, sensors and optional skill profile |
| `/add-semantic-call` | Expose an Atomic Skill as a Semantic Call |
| `/add-atomic-skill` | Add typed action planning/execution |
| `/tune-dexuni` | Diagnose and tune DexUni physics for examples and Task Programs |
| `/add-robot` | Add robot config and kinematic-chain wiring |
| `/add-solver` | Add IK/FK solver, docs, tests and benchmark |
| `/add-functor` | Add observation, reward, event, action, dataset or randomization operation |
| `/add-test` | Add focused tests with project conventions |
| `/benchmark` | Write a benchmark using project patterns |
| `/implement-performance` | Design and implement performance-sensitive computation |
| `/update-api-docs` | Synchronize public API documentation |
| `/pre-commit-check` | Validate readiness proportionally |
| `/review-pr` | Review a change for evidence-backed regressions |
| `/pr` | Draft or create a single or stacked PR |
| `/release` | Prepare or publish release artifacts |
