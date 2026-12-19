# DexUniCHA examples

These examples use one Newton Arena on CUDA device 0 with full-surface
rigid–soft contact. Follow the [installation guide](../../../docs/source/quick_start/install.md)
to install EmbodiChain with a matching DexSim wheel.

The examples select `solver_type="dexuni"` and `kernel="cha"` in
`NewtonPhysicsCfg.solver_cfg`. The resolved solver name is `dexunicha`.
Keep the external `collision_cfg` enabled for full-surface contacts.
See the [kernel selection guide](../../../docs/source/overview/sim/sim_manager/physics/newton/dexuni.md)
and [panel material fields](../../../docs/source/overview/sim/sim_surface_deformable_object.md).

Run without presentation flags for the native window. Use `--viser` for
the browser scene or `--web` for the native WebRTC stream. Both modes
run without a native window. Use WebRTC only on trusted networks because
the native server listens on all IPv4 interfaces.

Use `--headless` for physics only or
`--video path.mp4` for offscreen 1280 × 720 recording at
30 fps. Recording requires OfflineRT, ImageIO and imageio-ffmpeg with libx264.
The output path is relative to the caller's working directory. Use
`--no-cuda-graph` to disable graph replay and `--steps N` for a shorter run.
Both examples advance physics at 60 Hz and verify the selected kernel.

## Cloth and gel

```bash
embodichain run-example sim/dexunicha/cloth_and_gel
embodichain run-example sim/dexunicha/cloth_and_gel --viser --steps 900
embodichain run-example sim/dexunicha/cloth_and_gel --video outputs/cloth.mp4
```

This example generates its own meshes. Each cloth face has a matching
triangle in the developed 2D material. The two inner edges start 4 mm apart.
Ordered particle pairs define a seam with zero damping and rest lengths
inferred from that gap. The orange cube has a tetrahedral interior.

The default 180 steps show the cloth settling on the beam and the cube
compressing on impact. Runs of at least 90 steps check the seam gap, drape
and compression. The example resets the Arena and checks both meshes against
their initial positions without rewinding the physics clock.

## W1 gift bag

Use the V030 parallel-gripper URDF and its sibling mesh directories from
DexSim's `dexuni_w1_bag_packing_assets` bundle. The installed DexSim package
must include `examples/physics/multiphys/demo_dexunicha_w1_gift_bag.py` and
its helper modules. They provide the fixed-stance W1 preparation, IK, jaw
coupling, motion controller, bag geometry and physical success checks.

```bash
W1=/path/to/dexuni_w1_bag_packing_assets/w1_v030/robot.urdf
embodichain run-example sim/dexunicha/w1_gift_bag --w1-urdf "$W1" --headless
embodichain run-example sim/dexunicha/w1_gift_bag --w1-urdf "$W1" --video outputs/w1.mp4
```

EmbodiChain creates the articulation, worktop, sewn panels and free jar.
The right gripper transfers the jar while the left holds the rim and lifts
the loaded bag. A cylinder with the reference collision dimensions keeps
the scene independent of Blender. The original URDF remains unchanged.

For the W1 viewer and video only, DexSim starts with
`raytrace_config.specular_normal_correction = True` and up to 16 bounces.
This costs extra rendering time but helps shade folds in the two-sided
film. The SDK supplies a separate UV mesh and maps for the print, roughness
and transmission. Its duplicated seam vertices follow the same physical
particles. Physics-only runs skip texture generation.

Run all 960 steps for the four physical checks covering pickup, deposit,
loaded lift and final retention. Shorter runs check only completed stages.
The reported times are simulated seconds. Planning and simulation can take
longer than playback.
