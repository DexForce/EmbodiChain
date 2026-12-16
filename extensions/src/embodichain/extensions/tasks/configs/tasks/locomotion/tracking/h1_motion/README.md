# DexForce H1 motion tracking

`DexForceH1MotionRL-v1` uses the floating, self-colliding H1 with the spherical
foot model. It requires the matching official extensions, a CUDA device and a
DexSim build with the native DexUni MuJoCo adjoint. Prepare the local reference
library once with `learning/motion_tracking/prepare_lafan1.py` followed by
`learning/motion_tracking/retarget_h1.py`. Both run through
`embodichain run-example`. Keep the same `EMBODICHAIN_DATA_ROOT` across commands.

Use the dedicated motion runner for the four recipes in `agents/`. It owns the
online model/replay cycle, Gaussian PPO exploration, SHAC statistics and the
common checkpoint layout.

```bash
embodichain run-example learning/motion_tracking/train_h1.py \
  --recipe model_based_full --output ./h1-rwm
embodichain run-example learning/motion_tracking/evaluate_h1.py \
  ./h1-rwm/best.pt --output ./h1-eval --runs 3 --trajectories
embodichain run-example learning/motion_tracking/replay.py \
  ./h1-eval/run-1/trajectory.npz --output ./h1.mp4 --clips dance1_subject1
```

Use `--recipe model_based_recovery` for the hard-start curriculum, `ppo` for
on-policy optimization, or `shac` to differentiate the native simulation
directly. Each recipe defaults to 4,096 environments and 24,000 policy
updates. The number of physical steps per update differs. Start with
`--num-envs 64 --updates 2 --eval-cap 96` for a bounded check.

The 51 local frame anchors in `anchors.json` are diagnostics for the 50 Hz
LAFAN1 H1 conversion. They are applied only to matching clip names and lengths.
Each anchor uses nine starting offsets and a 100-frame follow-through. At least
eight starts must succeed to mark that anchor solved. No reference poses,
policy binaries, or private training inputs are bundled.
