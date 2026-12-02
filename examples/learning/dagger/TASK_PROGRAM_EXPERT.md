# Task Program expert for DAgger

The same adapter can consume existing configured Task Programs across robots and
manipulation tasks. Task-specific scene bindings, grasp models, tracking policies,
measured effects and acceptance remain in their existing deployment components.
Neither DAgger nor ODS owns task motion logic.

## Design and control contract

`TaskProgramExpert` owns the program cursor and a cached current proposal.
`expert.environment` submits the selected full-joint `ControllerAction` to the
real environment, confirms the actual command to the bridge, then advances
tracking and validators using the measured world. Repeating `label()` at the
same boundary neither steps the world nor acknowledges a command. The label is
an owned tensor; modifying it cannot change the cached proposal.

Use one environment per process and `DaggerCollector(auto_reset=False)`:

```python
from embodichain.learning.il import (
    DaggerCollector, TaskProgramExpert, TaskProgramExpertCfg,
)

expert = TaskProgramExpert(env, TaskProgramExpertCfg(mode="feedback"))
collector = DaggerCollector(
    expert.environment, auto_reset=False, max_episode_steps=3000,
    observation_views=observation_views,
)
# student must output [1, expert.action_width] full-joint targets on env.device.
# request sets beta, seed, policy version and episode budget.
try:
    records = collector.collect(student, expert, request)
    for record in records:
        consume(record)
finally:
    expert.close()  # caller still owns env.close()
```

For `joint_command_mode="position"`, actions contain all robot joints in the
robot's canonical qpos order. For `position_velocity`, actions concatenate full
qpos and full qvel. The adapter does not translate these targets into unrelated
Cartesian delta actions. Student observation/action encoding remains model-owned.

`nominal` mode requires beta=1 and rejects a different command before stepping.
It supports projected and timed programs for demonstration generation, subject
to the original program's validators. `feedback` mode requires verified effects
and in-flight tracking for every call, and excludes fixed nominal sources,
unqualified registered calls and parallel workflows. It uses the existing
tracking and recovery budgets, which may still be zero. These checks are
necessary admission conditions, not proof of recovery from arbitrary drift.

The adapter begins at the declared program start after reset. It does not infer
that a student has already grasped an object, pick an arbitrary suffix, create
new recovery skills, or label future actions by stepping a hidden simulator.
An unavailable plan or failed validator raises `TaskProgramExpertUnavailable`;
it is never silently relabelled as a valid expert action. A failed collection
round follows the existing DAgger recovery contract. Source-task success and
program completion remain distinct; projected completion alone is not measured
physical success.

## ODS and delayed activation

The adapter implements the existing expert protocol and has no ODS dependency.
An ODS worker factory constructs its environment, this expert, the collector
bound to `expert.environment`, and the student with a matching joint codec.
Current labels retain the same step masks and policy-version provenance as other
DAgger experts. ODS publication, full-history aggregation, acknowledgements and
warm-up scheduling retain their existing owners. A training recipe can collect
nominal demonstrations first and construct a qualified feedback expert when its
DAgger activation condition is reached.

## Reproducible qualification

The inventory command expands every runnable manipulation configuration and each
declared physical backend. It retains RL-only, policy-owned and incompatible
rows rather than silently dropping them. It invokes production composition,
strict decoding, scene-binding validation and catalog preflight. A static pass
does not establish live planning or physical success.

```bash
python -m scripts.benchmark.task_program.expert_qualification \
  --inventory "$PWD" --output /tmp/task-program-inventory.json

SDL_VIDEODRIVER=offscreen CUDA_VISIBLE_DEVICES=2 \
EMBODICHAIN_SIM_EXIT_PROCESS=0 \
python -m scripts.benchmark.task_program.expert_qualification \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.dual_ur5_dh_pgi_140_80.yaml \
  --mode feedback --student-hold-every 17 --seed 0 --max-steps 3000 \
  --headless --renderer hybrid --gpu_id 0 \
  --filter_dataset_saving --filter_visual_rand \
  --output /tmp/task-program-feedback.json
```

The physical command retains task sensors and disables movie recording and
optional dataset output. Each process runs one bounded seed without retries;
run each deployment/backend in an isolated process with an external wall-time
limit. `student-hold-every` periodically substitutes measured qpos (and zero
qvel), testing actual-action feedback. It is a controlled perturbation, not a
trained student or statistical generalization experiment. JSON preserves
completion, task acceptance, steps, intervention count, query invariance and
failure details; Markdown separates time, metrics and qualification scope.

See [the recorded inventory and trials](qualification/README.md) for measured
coverage and remaining gaps.
