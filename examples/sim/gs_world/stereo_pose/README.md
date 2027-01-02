# Stereo Gaussian pose recovery

From a source checkout installed with the locked DexSim 0.7.1rc1 and CUDA
PyTorch environment, run:

```bash
export SDL_VIDEODRIVER=dummy
export CUDA_VISIBLE_DEVICES=<one GPU UUID>
export PYTHONPATH="$PWD:$PWD/extensions/src"
python -m examples.sim.gs_world.stereo_pose --output output/stereo_pose/run1 --seed 11
```

Choose a new output directory for every invocation. The included six-point,
asymmetric SH0 PLY is authored in metres; it needs no robot assets, policy or
download. Two environments contain different rigid poses of that same asset,
with a calibrated stereo pair per environment (64x64, focal length 80 pixels,
0.12 m baseline). The seed changes only the signs of fixed initialization
perturbations, not a training distribution.

The example runs Scene-to-Scene, Tensor-to-Tensor and Scene-to-Tensor fits with
matched initialization. Only rigid pose parameters are updated. Ground-truth
poses generate the synthetic observations and independent geometric scores;
the optimizer receives images, calibration and initial guesses.

Same-backend acceptance requires reduced translation, rotation and both-eye
reprojection errors in each environment, with final errors at most 0.005 m,
1 degree and 0.5 pixels. Cross-backend errors and the true-pose image discrepancy
are reported separately. These small-fixture checks do not establish accuracy
on arbitrary assets or noisy images.

By default the Scene-to-Scene estimate for environment A is explicitly applied.
The example checks that B, the physics clock and the earlier snapshot remain
unchanged. Use --no-apply to inspect estimates without committing them. The
underlying production integration suite additionally checks rigid bodies,
joints, multi-element roots and partial application failures.

The output contains initial/reference/recovered images, per-environment pose
and reprojection errors, loss history, convergence reason and cost diagnostics.
Each fit uses at most 160 Adam updates at learning rate 0.02; --steps and
--learning-rate expose these solver settings. Fitting does not train a Gaussian
asset or advance physics. Initialization, optimizer setup, forward/backward and
writeback costs are diagnostics, not planner latency benchmarks.

The current conversion path requires configured flat-PLY SH0 elements and
positive uniform fixed/instance scale. Higher-order SH rotation and native USD
asset-transform conversion fail explicitly pending their own qualification.
Native USD visuals remain supported by the Scene adapter where managed capture
supports them. The Tensor adapter currently exposes the standard profile.
