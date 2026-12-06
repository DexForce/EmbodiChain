# Office ping-pong predictor swap

The Office example holds the execution dynamics, NMG controller, stereo
Gaussian renderer and cup decoder fixed across two closed-loop runs. A
deployment supplies the reference prediction and execution bindings. The
included analytical predictor integrates gravity, drag and Magnus lift until
the ball descends to the cup rim.

Provide a local Python factory using `--runtime module:factory`. It is
called with the initial FlightSeed (SI units) and the FR3 URDF path. Its
context manager yields the CatchRuntime interface in __main__.py and owns
all solver resources and cleanup. Supply the initial execution StateFrame,
a Physics instance, a joints_for target-to-joints function, an independent
prediction factory accepting (seed, stream), and a stable runtime identity
including the backend version/configuration. ArmState contains nine joint
positions and the fixture's rigid poses in world XYZ and quaternion XYZW
(arm links 0–6, fingers 7–8, ball 9).

Both runs need the released Franka NMG v1 ONNX actor, Office PLY, FR3 mesh
tree and a DexSim build providing `Scene.bind_gaussian_capture` and
`dexsim.render.gaussian.GaussianCaptureInputs`. The stereo fit evaluates
bright and dark SH values on a single binding. Both calls preserve the same
source frame and their own autograd graph. A separate
renderer environment can be selected with --render-python and --render-path.

```bash
common=(--runtime "$CATCH_RUNTIME" --policy "$NMG_ONNX"
        --office-ply "$OFFICE_PLY" --robot-urdf "$FR3_URDF")
embodichain run-example sim/gs_world/ping_pong --predictor external --output output/reference "${common[@]}"
embodichain run-example sim/gs_world/ping_pong --predictor analytical --output output/analytical "${common[@]}"
embodichain run-example sim/gs_world/ping_pong/compare output/reference output/analytical
```

The checker compares the shared execution bindings and pre-decision state
prefix, then replays the analytical model on the reference run's saved stereo
estimates. Each live trial also reports rim offset and end-of-episode retention.
