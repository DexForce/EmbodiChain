# Differentiable manipulation experiments

- [Reproduce the 22 seed-11 comparisons](REPRODUCE.md)
- [Setup, assets and experiment commands](MANIPULATION.md)
- [Franka cable lift with native rods and two-way proxy coupling](NATIVE_CABLE.md)

These examples add table lifts, insertion and deformable manipulation to the
shared RL trainer. The standalone entry points are `run_manipulation` and
`run_gradient_study`. The standard differentiable tasks and their CUDA graph
strategy remain in the main task and training packages.

Use a CUDA build of DexSim with the pure MuJoCo forest adjoint, Newton,
MuJoCo, MuJoCo Warp, PyTorch, TensorDict and the EmbodiChain learning
dependencies. Prepare the assets before invoking a configuration.

```bash
python -m examples.learning.diff_mujoco_rl list-configs
python -m examples.learning.diff_mujoco_rl train-config --config configs/panda_lift/shac.yaml
```

The optional ordered contact overlay and trained policies are external to
the package. Use the same engine revision, precision, contact settings and
evaluation states when comparing gradients.
