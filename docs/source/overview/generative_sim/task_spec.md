# Task Specification

A **TaskSpec** records what must be true for a task to succeed. Different
robots or different sequences of calls can satisfy the same specification.
[Task Engine](task_engine.md) can author a specification alongside a
candidate graph. [Task Program](../task_program/index.md) uses a concrete
deployment to carry out the calls.

## Read the requirements

For “Pick up the red cup and place it on the tray”, distinguish the initial
scene, any required intermediate state and the final result.

| Part of the contract | Question to ask | Cup and tray example |
| --- | --- | --- |
| `roles` | Which entities need bindings? | Identify one red cup and the destination tray. |
| `init` | What must hold before execution? | If the source specifies a table, check that the cup starts there. |
| `milestones` | What must happen along the way? | If acquisition is required, observe the cup in the gripper before release. |
| `goal` | What must hold at the end? | Check the cup's placement on the specified tray. |
| `invariants` and `temporal` | What must hold throughout a given interval? | Check continued support or stability only where the task requires it. |

A scene generator needs to supply the objects and sufficient space for
the action. Starting with the cup already on the tray could satisfy a
final-state predicate while skipping the required pickup. Explicit
milestones capture that distinction.

## Inspect a published plan

Start with `task_plan_manifest.json` from the
[default planning route](task_engine.md#read-the-default-publication).
It identifies the frozen `task_spec_v1.json` document and the selected
`semantic_task_graph.json`. The document contains the task contract.
The graph proposes calls that can satisfy it. Check `coverage.json` for
requirements that lack a corresponding call.

Use `embodichain.gen_sim.workflow.load_task_plan` to verify a publication
before consuming it. A plan that is ready for qualification still needs a
matching scene, robot and execution policy. See
[Continue to execution](task_engine.md#continue-to-execution).

## Evaluate evidence

The caller supplies observations for the bound entities. TaskSpec evaluates
these observations against the declared conditions. For an ordered
milestone, its predicates must hold together at a snapshot after its
predecessors. A missing reading or an incomplete time window can leave the
result unresolved.

For example, a successful Place call and a final image of the cup on the
tray cannot establish that the gripper held the cup earlier. Inspect the
measurements from the relevant steps. Only a fully satisfied evaluation
can set `certificate_ready`. A Gym run can report task success using its
own checks even when a separate TaskSpec evaluation lacks evidence.

## Expansion jobs

Automatic propagation of TaskSpec constraints into the
[Expansion Engine](expansion_engine.rst) is planned. Today, declare the
allowed variations and the acceptance checks in the deployment and job.
For the cup example, you might vary the starting pose while requiring a
measured pickup and release on the tray in every accepted episode.

## Reuse a specification

The semantic hash identifies the normative conditions. The instruction,
task ID and metadata provide provenance. Construct a new specification
when you change a condition and keep the original document with its
evidence. See the {ref}`TaskSpec protocol API <gensim-task-spec-api>`
for `TaskSpec`, `TaskSpecCache`, `validate_task_spec` and `evaluate_task_spec`.
