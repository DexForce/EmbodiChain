# Image-to-execution GenSim workflow

For the 20 released Task Program scenes, the [Task20 YAML migration candidates](task20/README.md)
show the standard launcher configuration and the remaining native validation gates.

For the fixed-input dual-UR5 table/cube reproduction, use the
[scripted pick/place example](scripted_pick_place/README.md). It requires no live
model services, rebuilds its inputs/deployment in each new process, and saves
the semantic-graph frontend, execution verdict and complete worker wall time.
Check the current execution report for pickup and placement outcomes.

```bash
embodichain run-example gensim/scripted_pick_place --output outputs/gensim-scripted-a
```

The [Blender tray repair example](blender_pick_place/README.md) demonstrates
independent physical evaluation and an automatic collision correction.
The [RoboHome cup-on-tray example](robohome_pick_place/README.md) generates a
room through the optional RoboHome provider and executes a dual-UR5 task in it.
The [RP1 room pick-and-place example](rp1_room_pick_place/README.md) runs four
PartyMimic tasks in a prepared room and renders the recorded rollouts.

The [RoboSyn stock-CLI demonstrations](../../extensions/src/embodichain/extensions/tasks/configs/tasks/gensim/robosyn/README.md) use pinned generated
scene assets and configured Task Programs. Tasks 01 through 10 each have a
dual-arm Franka and a Tianji deployment in the showcase catalog.

The live-service route below uses your photograph and configured model services.

Configure the required [model services](../../embodichain/gen_sim/services/README.md),
install the GenSim optional dependencies, and supply a real tabletop photograph:

```bash
embodichain gensim run --config examples/gensim/run.yaml \
  --image /absolute/path/to/table.png \
  --instruction "Put the cup on the tray" \
  --output outputs/gensim-run-001
```

For an existing scene export, add `--scene /absolute/path/to/scene-workspace`
and supply its corresponding original photograph. The scene stays read-only;
the new run receives its own task, native assets, deployment and execution report.

The live example keeps the `hybrid` renderer for generation and execution because
DexSim's renderer selection belongs to the process, even after a temporary World
is closed. On a server without a display, prefix the command with `xvfb-run -a`.

`runtime.dual_ur5.yaml` supplies the environment timing and an existing robot
component with declared resources, gripper commands, grasp generation and measured
grip evidence. Its installation pose is an example: adjust the component's allowed
`init_pos`/`init_rot` overrides to put the generated scene in reach. The selected
execution policy must have a matching embodiment contract and
`effect_assurance: verified`. The workflow keeps the file-owned physics backend.

The photograph, service outputs and robot installation determine whether native
planning and physical execution succeed. A failed grasp, unavailable capability,
unsupported target or exhausted episode remains a failed run with diagnostics.
These example coordinates do not constitute physical qualification of arbitrary
generated scenes.

See the [command and output guide](../../embodichain/gen_sim/README.md) for the
supported automatic bindings, optional task-owned binding declarations and the
distinction between execution results and normative TaskSpec certificates.
