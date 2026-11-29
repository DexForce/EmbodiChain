# In-process Alloy examples

These examples reproduce six simulations from [Alloy 0.1.11, commit 2dd548c](https://github.com/argonrobotics-ai/alloy/tree/2dd548c9bcbac5b42f0783c1352ccef47faa096d/examples). The gripper URDF and scene parameters are adapted from Alloy, copyright 2026 The Alloy Authors, Apache-2.0.

## Runtime

The examples were run on Linux with CPython 3.12, Newton 1.8.0, MuJoCo 3.17.0, MuJoCo Warp 3.17.0, Warp 1.18.0 and the **source/JIT DexSim dev build b817b5c59** on an RTX 5090. Use an isolated environment with a working JIT DexSim installation and its simulation dependencies. Alloy and the host must import the same Warp runtime. The DexSim 0.6.1rc1 AOT package locked by EmbodiChain checks its compiled Warp 1.17 ABI at startup. Use the JIT build for this experiment. The base EmbodiChain installation keeps Alloy optional.

In the isolated JIT environment, install the matched Warp 1.18.0 and Alloy 0.1.11 (or add the pinned Alloy checkout to its Python path). Install this worktree with `python -m pip install --no-deps -e .` to refresh the `dexsim.newton_solvers` entry points while retaining the explicitly prepared dependencies. The review renderer additionally uses NumPy, SciPy, OpenCV, Pillow, FFmpeg with libx264, and the system DejaVu Sans fonts.

## Execution

Run from the worktree root. Each command starts a fresh interpreter for one simulation. All physics steps execute in the same process as their host.

```bash
demo=examples/sim/alloy
python "$demo/drop_box.py" results/01_drop_box
python "$demo/gripper_lift.py" results/02_gripper_lift
python "$demo/many_worlds.py" results/03_many_worlds --worlds 16
for scene in cloth_on_ball cloth_and_rigid soft_fluid_cup tilt_pour floating_box; do
    python "$demo/particles.py" "$scene" "results/$scene"
done
python "$demo/drop_box.py" results/bare_table --bare-table
```

* **Rigid bridge.** The drop, lift and parallel drops use EmbodiChain SimulationManager and its native rigid/articulation APIs. The named `alloy` provider shares the host model arrays and steps the host State buffers. The gripper case preserves the source joint axes, box inertias, gains, friction and three phases of the position command, with the elliptic friction cone and impedance ratio 300. Parallel drops use seeded NumPy density draws over the upstream range and per-arena variants. The upstream random generator may draw different masses. The examples use eager execution.
* **Authored particle scenes.** The particle examples use the same named extension through the SDK's public Newton World and SceneBuilder, following the particle-provider deployment pattern. The scene recipe owns materials, colliders, private state, kinematic drives and the physical solve. A preview build supplies the actual cooked particle order and faces for host declarations. Only the provider instance advances dynamics. Host particle positions and velocities and an optional free body's state pass through device arrays on each step. The examples read back the published state, and use Alloy for its route report, health and the jug drive. This route covers one world, one complete fixed-size particle set and at most one published free body. Native contact reports, solver resets, host parameter randomization, runtime controls, external wrenches, gradients and CUDA Graph replay are outside the authored provider's capability contract. The existing SimulationManager DexUni-specific fluid API is separate.
* **Two controls.** The bare-table case measures the ball trajectory without the sheet. The floating-box case is a supplementary buoyancy check: a free 600 kg/m³ block falls into a tank of water. Mean late-time draft accounts for the water's displaced volume and is compared with the upright Archimedes prediction. This additional scene is independently authored.

## Review

Use an Alloy checkout at the pinned commit for the comparison source. Capture each reference at its example's own sample times:

```bash
for name in 01_drop_box 02_gripper_lift; do
    CUDA_VISIBLE_DEVICES='' python examples/sim/alloy/reference.py "$ALLOY_SRC" "$name" reference
done
for name in 04_cloth_on_ball 10_cloth_and_rigid soft_fluid_cup 06_tilt_pour; do
    python examples/sim/alloy/reference.py "$ALLOY_SRC" "$name" reference
done
python examples/sim/alloy/verify.py results reference > acceptance.json
python examples/sim/alloy/render_review.py results reference comparison.mp4
```

The 24-second review shows host trajectories at left and upstream trajectories at right with matching cameras. It draws geometry and particle positions offline. Time is relative to the first recorded frame, including after settling for tilt-pour. Playback selects the nearest recorded frame on each timeline. End-state readouts remain visible throughout each scene.

### Official camera rendering

`render_official.py` reopens the pinned upstream scene declarations and renders
both trajectories using Alloy's GPU `Camera` and `camera_scene(quality="full")`.
The renderer uses the studio area lights and material presets from the upstream
deformable and liquid camera gates. On the two liquid examples, the gate's slate
tabletop finish is mapped to the ground beneath the pale cup. Shape assignments and review viewpoints are
adapted for these six physics examples, whose original scripts save trajectories
or metrics. Both columns use identical geometry, cameras, material assignments,
sample counts and noise seed. Recorded states are sampled at **common timestamps**.
The reference palm is located from the prismatic fingers and the tilt jug follows
its prescribed pivot motion. The renderer reconstructs water surfaces on the GPU.

To produce reference files with matching particle sampling, rerun the four
particle references using `reference.py --sample-dt .02` with the same arguments
as above. Keep the original recording interval for the rigid cases. Then run:

```bash
for name in 01_drop_box 02_gripper_lift cloth_on_ball cloth_and_rigid soft_fluid_cup tilt_pour; do
    python examples/sim/alloy/render_official.py "$ALLOY_SRC" results reference native-frames "$name"
done
python examples/sim/alloy/compose_official.py native-frames native-video
```

For the delivered review, all frames used 128 spp at 640 × 400. All cases
except the drop used `--denoise oidn`. Set `OIDN_LIB_DIR` to an OIDN 2 library
directory with its CUDA device module when using this option.

For direct camera capture **during a simulation**, the particle driver also
accepts `--camera-checkout`. It renders the live Alloy state after the host
World updates. For the pouring clip:

```bash
python examples/sim/alloy/particles.py tilt_pour live-pour --camera-checkout "$ALLOY_SRC" --camera-denoise oidn
ffmpeg -framerate 25 -i live-pour/native-camera/%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart tilt-pour-live.mp4
```

### DexSim renderer against the Alloy reference

For a renderer-to-renderer comparison, pass `--dexsim-camera "$ALLOY_SRC"` to
the EmbodiChain examples. This starts **DexSim OfflineRT** and reads its RGB
during simulation. The Alloy extension remains the physics solver. The rigid
examples use SimulationManager camera sensors; the particle examples capture
a DexSim Scene camera after each selected World update. Cloth uses the live
host surface and water uses DexSim's GPU mesh-surface reconstruction and
transmitting PBR material. The renderer-neutral triangles and instance
transforms of the reference model supply the visual fixtures. The kinematic
jug's actual body pose drives its render meshes.

```bash
demo=examples/sim/alloy
python "$demo/drop_box.py" dexsim-results/01_drop_box --dexsim-camera "$ALLOY_SRC"
python "$demo/gripper_lift.py" dexsim-results/02_gripper_lift --dexsim-camera "$ALLOY_SRC"
for name in cloth_on_ball cloth_and_rigid soft_fluid_cup tilt_pour; do
    python "$demo/particles.py" "$name" "dexsim-results/$name" --dexsim-camera "$ALLOY_SRC"
done
python "$demo/compose_official.py" native-frames cross-renderer-video --dexsim dexsim-results
```

`native-frames` contains the official Alloy camera renders produced above. The
composer pairs their timestamps with the live DexSim captures and writes
`dexsim-vs-alloy.mp4` (left DexSim, right Alloy) and `embodichain-dexsim.mp4`
(DexSim only). Each image is 640 × 400. The cameras share eye, target, up
direction and vertical field of view. Material response, illumination units,
denoising and liquid reconstruction vary between these renderers. The material
and studio settings in `render_dexsim.py` match their appearance approximately.

Add `--case tilt_pour` (or another example ID) to the composer command to export one labeled comparison. Use a separate output directory for each case.
