`AlohaMiniCfg` loads the complete `AlohaMini/alohamini2pro.urdf` asset without
renaming its joints or assembling separate arms.

<a href="../../_static/robots/aloha_mini_2_pro.png">Reference render · Aloha Mini 2 Pro · 15 DOFs across five control groups</a>

The image uses the registered `AlohaMini` preset in a display pose, rendered
with `RenderCfg(renderer="rt")` (OfflineRT). Three soft area lights reveal
the dark arm details while retaining the white body's surface definition.

**Image rendering settings**

960 × 1200; 1 sample per pixel; DLSS offscreen reconstruction (quality 2);
tone mapping off; exposure 1.0. The default ground and environment emission
are supplemented by neutral key, fill and rim rectangular lights. Exact
camera, lighting and joint settings are recorded in the
[render manifest](../../_static/robots/aloha_mini_render.json).

```python
from embodichain.extensions.robots import AlohaMiniCfg

cfg = AlohaMiniCfg.from_dict({"uid": "aloha_mini"})
robot = sim.add_robot(cfg=cfg)
```

| Control part | DOF | Joints / endpoint |
| --- | --- | --- |
| `left_arm` | 6 | Shoulder through wrist; `left_tcp` |
| `right_arm` | 6 | Shoulder through wrist; `right_tcp` |
| `left_eef` | 1 | `left_gripper` |
| `right_eef` | 1 | `right_gripper` |
| `torso` | 1 | `vertical_move` |

The arms use `SSIKSolverCfg(backend="warp")` on CPU or CUDA with the TCP
frames authored in the asset. The torso retains its position-only
`PytorchSolverCfg`; the hands use joint-space commands. Explicit solver
replacements remain supported; see the [original numerical solver settings](../../overview/sim/motion/solvers/ssik_solver.md#selecting-the-numerical-solver).
The source's three planar base joints and three wheel joints remain outside
these control parts, with position drives that hold their initial positions.
Drive gains follow the CobotMagic simulation preset and can be overridden
through `joint_drive_props`.

`cfg.build_pk_serial_chain()` returns all five parts. Each chain is local to
its part: arm poses are relative to `left_Base` / `right_Base`, hand poses to
the fixed jaws, and torso poses to `base_cad_link`. Arm chains do not include
torso or planar base motion. Hand chains describe moving-jaw poses, while the
arm chains describe the grasp TCPs.

Run a headless construction smoke check with:

```bash
python -m embodichain.extensions.robots.alohamini.aloha_mini.cfg --headless --device cpu
```

Omit `--headless` for the interactive simulation window. Select the physics
backend with `--physics newton` for DexUni or `--physics default` for Constraint Dynamics.

**Right gripper for tabletop grasps**

The standalone `AlohaMini` gripper uses the right jaw subtree. Its tabletop
TCP and contact frame share the same origin at `[2.5, 0, 97]` mm in
`right_Fixed_Jaw` coordinates, with the same orientation as that link.
The fingers extend about 7 mm past this origin. The full robot keeps the
original `left_tcp` and `right_tcp` solver frames.

The `AlohaMiniV2.zip` runtime URDF assigns 80 g to each wrist camera.
Each camera uses a uniform-density estimate based on the union of its
collision hulls. The local center of mass is `[-0.086, -0.015, 7.695]` mm.
The standalone hand inherits the right camera's mass, center of mass and
inertia from this URDF. The other links retain their original masses, so
the modeled total is 15.76 kg.

To test a 32 mm cube with the [pivoting jaw calibration](../../guides/parallel_jaw_grippers.md#measuring-a-pivoting-jaw), run

```bash
python scripts/tools/gripper_open_length.py --gripper AlohaMini --open-length 0.032 --test-block
```

See the {doc}`API reference </api_reference/aloha_mini>`.
