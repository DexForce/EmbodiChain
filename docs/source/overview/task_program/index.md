(task-programs)=

# Task Program

Task Program describes **what a robot should do and what counts as success**.
A program declares Semantic Calls, their order, named targets, and the checks
on each segment. A deployment binds the program to a physical scene, a robot,
and an execution policy. Start by reusing an existing deployment and changing
its program YAML.

**Start with {doc}`quickstart`: run a Franka example, change two moves, check the
cube's resting position, and save one trajectory.**

```{toctree}
:hidden:

quickstart
authoring
recipes
deployment
troubleshooting
validation
architecture
scene_registry
robot_profiles
```

## What can I make?

The official repeated Pick/Place program moves a cube between two targets.
Its `repeat` node chooses A → B → A; each repetition contains a Pick segment
and a Place segment. You can change the repetition count, targets, step order,
and language descriptions in **one local `program.yaml`**. An existing deployment
supplies the scene, robot, available calls and execution settings.

The {doc}`quickstart` uses `repeated_pick_place/task.franka.yaml`, an FR3 arm
and Panda hand in the Newton environment with DexUni. A short program
override uses two checked placements without trajectory expansion.
The complete original file is available as a
{download}`download <../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task_program/program.yaml>`.

## What do I need?

- An installed SDK and compatible DexSim/GPU environment: {doc}`/quick_start/install`.
- The selected deployment's robot assets: {doc}`/resources/assets`.
- A text editor and a directory for your program and outputs.

The tutorial uses an installed package reference for the deployment. A source
checkout is only needed for the separate maintainer checks.

## Choose a route

| Your goal | Start here | Continue with |
|---|---|---|
| Interpret an instruction and photograph into an unbound semantic task graph | {doc}`/overview/generative_sim/task_engine` | {doc}`scene_registry` and {doc}`robot_profiles` for runtime binding |
| Customize a trajectory in an existing task | {doc}`quickstart` | {doc}`recipes` for common changes |
| Write or generate a program | {doc}`authoring` | [Choose a YAML or JSON form](authoring.md#choosing-a-form) and [define segment checks](authoring.md#define-segments-and-their-outcomes) |
| Use a coding agent to implement or debug a task | [Choose a repository skill](authoring.md#implement-a-task-with-repository-skills) | [Diagnose a failing deployment](troubleshooting.md#debug-with-a-repository-skill) |
| Select components, validate a deployment, or track policy progress | {doc}`deployment` | {doc}`troubleshooting` for failures |
| Learn the language without starting simulation | {doc}`/tutorial/task_program_python` | {doc}`architecture` |
| Bind a new scene, robot or skill | {doc}`/tutorial/task_program` | {doc}`scene_registry`, {doc}`robot_profiles` |
| Trace the system architecture, callable modules, and execution workflow | {doc}`architecture` | {doc}`/api_reference/embodichain/embodichain.lab.task_program` |

## How do I know it worked?

**Command execution completed** means the requested motion finished. **Measured
checks passed** means the observed state satisfied the checks you wrote. They
are different results: the example's `projected` policy updates expected task
state after motion, without measuring every grasp or release.

In the Quickstart you add a wait for stability and a position check after each
Place. Inspect those results as well as episode completion, and confirm that
the saved episode can be read. Passing these checks establishes position and
stability for that run; it does not establish every possible physical property.
See [assurance and acceptance](architecture.md#effect-assurance-is-mandatory).

## Concise programs, scaffolding, and demonstration skills

See {doc}`authoring` for concise YAML 1.2 shorthand (optional `targets`,
inferred target kinds, identity/`yaw_deg`/`euler_xyz_deg` pose shorthands,
built-in `simulation.*` call shorthands, and measured holds), named Demo Skills,
and explicit AST forms. See {doc}`deployment` for named component references
(`embodiment: franka_panda`, `execution_policy: open_loop`), smart
`integration.yaml` defaults, and CLI scaffolding (`embodichain task-program init`,
`list-components`, `inspect`, and `schema`).

## What stays with the integration?

Programs can only name objects and calls supported by their selected integration.
Changing an `instruction` changes the description and language annotation;
the structured calls determine the actions. A new object, robot, unregistered
call or different motion policy needs integration/deployment work. Follow
{doc}`/tutorial/task_program` for those changes.

Task Engine produces candidate declarations and a semantic graph for inspection.
Its image workflow requires a later scene/robot integration before Task Program
execution; declaration coverage does not establish physical task success.

For later workflows, see {doc}`/guides/offline_expert_datasets` for recording and
consumption, {doc}`/guides/run_task` for expansion and launcher options, and
{doc}`/overview/generative_sim/index` for scene generation. These are optional follow-ups.

## Previous architecture sections

The implementation reference has moved to {doc}`architecture`. Existing section
links remain available below.

<a id="ownership-boundaries"></a>

[Ownership boundaries](architecture.md#ownership-boundaries)

<a id="semantic-layer"></a>

[Available calls and services](architecture.md#what-a-program-can-call)

<a id="program-schema"></a>

[Program schema](architecture.md#program-schema)

<a id="load-and-compile"></a>

[Load and compile](architecture.md#load-and-compile)

<a id="configure-a-simulation-environment"></a>

[Configure a simulation environment](architecture.md#configure-a-simulation-environment)

<a id="runtime-lifecycle"></a>

[Runtime lifecycle](architecture.md#runtime-lifecycle)

<a id="effect-assurance-is-mandatory"></a>

[Effect assurance is mandatory](architecture.md#effect-assurance-is-mandatory)

<a id="parallel-programs"></a>

[Parallel programs](architecture.md#parallel-programs)

<a id="registered-calls"></a>

[Registered calls](architecture.md#registered-calls)

<a id="reference-tasks"></a>

[Reference tasks](architecture.md#reference-tasks)

<a id="recommended-change-sites"></a>

[Recommended change sites](architecture.md#recommended-change-sites)

<a id="focused-validation"></a>

[Focused validation](architecture.md#focused-validation)

<a id="further-reading"></a>

[Further reading](architecture.md#further-reading)

<a id="embodied-task-program"></a>

[Embodied Task Program architecture](architecture.md)
