# DexForce H1 motion tracking

`DexForceH1MotionRL-v1` uses the floating, self-colliding H1 with the spherical
foot model. It requires the matching official extensions, a CUDA device and
MuJoCo Warp for forward-only physical sampling. Prepare the local reference
library once with `learning/motion_tracking/prepare_lafan1.py` followed by
`learning/motion_tracking/retarget_h1.py`. Both run through
`embodichain run-example`. Keep the same `EMBODICHAIN_DATA_ROOT` across commands.

To check the [pretrained ONNX policy](https://huggingface.co/DexForceAI/embodichain_model/tree/91fc38ab46030238eeb8762d38b3f3aac618ae18/policies/dexforce-h1-motion-rwm-dexuni)
without training, follow the [H1 inference example](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md#try-the-pretrained-dexforce-h1-policy).
Use `download_pretrained.py --robot h1` to select the H1 bundle.

The `model_based_full` recipe uses 4,096 environments and 10,000 policy
updates. It replays the world-model loss and backward pass with CUDA Graphs.
Set `trainer.workflow.wm_cuda_graph: false` to disable replay before starting a run. The actor learns through a frozen world model during policy updates.

```bash
AGENTS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/h1_motion/agents
embodichain train-rl --config "$AGENTS/model_based_full.yaml" --output ./h1-rwm
embodichain eval-policy ./h1-rwm --checkpoint best

# Export trajectories for FastRT.
embodichain run-example learning/motion_tracking/evaluate_online.py \
  ./h1-rwm/best.pt --output ./h1-eval/evaluation.json --trajectories ./h1-eval/trajectory.npz
embodichain run-example learning/motion_tracking/replay.py \
  ./h1-eval/trajectory.npz --output ./h1.mp4 --clips dance1_subject1
```

Start with
`--num-envs 64 --updates 2 --eval-cap 96` for a bounded check.

The 51 local frame anchors in `anchors.json` are diagnostics for the 50 Hz
LAFAN1 H1 conversion. They are applied only to matching clip names and lengths.
Each anchor uses nine starting offsets and a 100-frame follow-through. At least
eight starts must succeed to mark that anchor solved. No reference poses,
policy binaries, or private training inputs are bundled.
