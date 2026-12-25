# Elastic recovery and permanent deformation

Each example places an elastic specimen on the left (blue) and an
elastoplastic specimen on the right (orange). Both receive the same loading
in zero gravity. Watch the objects after the load is removed. The last frame
shows the orange specimen reset in arena 0.

Use an NVIDIA CUDA device with the DexSim 0.7.1 material and batch reset APIs.
Run from the repository root for the native viewer.

```bash
python -m examples.sim.plasticity.sheet_bending
python -m examples.sim.plasticity.clay_stamp
python -m examples.sim.plasticity.wire_bending
```

| Experiment | Load | Measurement after unloading |
|---|---|---|
| [Sheet](sheet_bending.py) | A roller follows each free edge around the crease | Angle in degrees, positive downward |
| [Clay](clay_stamp.py) | A cylindrical die indents each tetrahedral block | Mean depth in mm around the center |
| [Wire](wire_bending.py) | A 0.018 N·m torque acts on each last segment for 0.15 s | Last segment center displacement along X in mm |

The [Advanced physics lesson](../../../docs/source/tutorial/advanced/plasticity.rst)
uses the same blocks and dies. Run it from a source checkout to compare
the depth under load with the depth after release and after reset.

```bash
python -m scripts.tutorials.advanced.plasticity
python -m scripts.tutorials.advanced.plasticity --yield-strain 0.12
```

## Record the native camera

```bash
python -m examples.sim.plasticity.sheet_bending --video output/sheet.mp4
python -m examples.sim.plasticity.clay_stamp --video output/clay.mp4
python -m examples.sim.plasticity.wire_bending --video output/wire.mp4
```

The viewer and the offscreen camera use the standard EmbodiChain renderer
selection. Recording requires ImageIO with FFmpeg. It writes the RGB image
of arena 0 at 1280 × 720 and 30 fps. Each moving frame spans ten physics
steps, so the sheet and clay play at half speed and the wire at quarter
speed. Holds at the beginning, before reset and after reset do not advance
the physics clock. The table, stands and clamps are visual objects. The
rollers and dies are kinematic rigid bodies that make contact.

For a physics-only run, use `--headless` without `--video`. Add
`--no-graph` to disable CUDA Graph replay. The two rows printed by the
script are the elastic and plastic measurements. The columns are arenas
0 and 1. Only the second row's first value should return to its starting
value after reset. Compare each arena with its own pre-reset measurement.
