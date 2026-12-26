# Repair a shallow tray in a dual-UR5 placement

Run from a Linux checkout with the GenSim dependencies, DexSim, and Blender
4.5 LTS. Robot assets may be downloaded on first use.

```bash
python -m pip install ./tools/blender_provider
export EMBODICHAIN_BLENDER_EXECUTABLE=/opt/blender/blender
python -m examples.gensim.blender_pick_place --output outputs/tray-repair
```

Choose a new output directory. The example makes three GLBs and a recipe.
A placeholder image and scripted model responses fix the instruction, role
bindings and Pick → Place program. The right arm picks a 4 cm cube. The first
tray collider spans an 8 mm rim. A loose pose check may pass despite the
cube resting above the physical goal surface. The independent check can
propose a triangle mesh on the same static tray. A second attempt repeats
the original task with an unchanged 4 mm support-gap limit.

Compare `run/attempt-01/physical_report.json` with
`run/attempt-02/physical_report.json`. The window contains the contact patches,
poses and timing. The root `run/run_manifest.json` records each decision and
its input hashes. Only the outer result represents physical acceptance.
Inspect the reports on failure. This exercise does not evaluate vision or model quality.

[Worker settings and feedback options](../../../docs/source/guides/scene_providers.md#blender-and-3dcodefactory)
