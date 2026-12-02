# Online ACT and DAgger for two-cube Panda stacking

Run from the repository checkout using the ACT/LeRobot and native simulation
environment. Supply a Panda URDF with its meshes and the link/joint names in
`expert/embodiment.yaml`. The policy uses two 256-pixel RGB cameras resized
to 224 pixels, proprioception and absolute control time. ACT predicts 20
actions and replans every five controls.

For the cold-start comparison of offline BC, roundwise DAgger, nominal ODS,
streaming ODS + DAgger, and a frozen DAgger-corpus reference, use the separate
[matched comparison entry](MATCHED_COMPARISON.md). It fixes the feedback expert,
q1, objective and collection budgets across its applicable controls; the staged
entry below retains its existing behavior.

Each input JSON is an object with a `requests` array. Each request contains
a unique `request_id`, an integer `seed`, seven `arm_joint_offsets`, and an
`objects` mapping with `blue` and `red` entries. Each object has a `position`
in the robot-base frame and a `yaw_rad`. Supply ten-scene batches with adequate
separation and reachable cube poses. Keep training, calibration and evaluation
requests disjoint. Staged training expects exactly 50 calibration scenes.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m examples.learning.act.stack_cube.train \
    --panda-urdf "$PANDA_URDF" --requests train.json --calibration calibration.json \
    --mode staged --output runs/stack-dagger

python -m examples.learning.act.stack_cube.evaluate \
    --panda-urdf "$PANDA_URDF" --manifest held_out.json \
    --checkpoint runs/stack-dagger/ck24000/weights.pt \
    --stats runs/stack-dagger/norm_stats.json --output runs/stack-eval
```

Use `--mode nominal` for the complete-expert control. With `staged`, the
producer initially alternates one short student intervention request batch
with three nominal batches. The expert establishes a grasp, the student acts
for five controls and a geometry-based placement expert resumes on recoverable
lanes. The producer evaluates a new collection snapshot on the calibration
requests; at 15 qualified grasps it switches to autonomous student roll-ins.
After switching, the four request batches are grasp intervention, nominal,
hover intervention and nominal. `--mode autonomous` starts that schedule
after the first nominal group. Set `--collection-steps` to the desired update
indices, or pass it with no values to freeze the collecting student. A warm start accepts `--initial-weights` and
`--stats` together. A fresh run freezes normalization from its first ten
online demonstrations and starts with an ImageNet-initialized visual backbone.

The DAgger adapter records pre-action observations with valid expert targets
and physical outcomes. It retains original frame indices when a fragment begins
mid-episode. Incomplete batches wait for distinct additional requests. A
`LabelledGroup` validates the contiguous intervals before publication.
The trainer samples 32 anchors per update from the 20 live CPU slots and the
learner-owned RAM history. Recycling requires 192 committed live draws per
displaced trajectory. The collection snapshot and group receipts record policy
identity, request IDs, action intervals and terminal outcomes. Independent
evaluation runs the student alone for 300 controls and scores the final 20.

Dated experimental evidence, archived per-scene data and current progress: [experiment log](reports/README.md).
