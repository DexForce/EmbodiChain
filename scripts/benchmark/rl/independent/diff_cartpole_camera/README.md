# Camera CartPole at 4,096 training environments

## PPO

[Training config](ppo/train.yaml) · seed 0 · 4,096 environments · 8 steps per
update · 32,768 transitions per update. The earlier 512-environment run used
64 steps and scored 253/256 at 1,638,400 transitions. Both runs used the same
number of samples per update. This run starts from random weights.

| Update | Transitions | Validation, seed 2731 | Benchmark, seed 777 |
| ---: | ---: | ---: | ---: |
| 25 | 819,200 | 1/256 | — |
| 50 | 1,638,400 | 218/256 | 220/256 |

The passing checkpoint was written 11 min 54 s after launch on a shared GPU,
including startup. Recording the benchmark replay reproduced all 256 outcomes.
Checkpoint SHA-256
`71833941e01e2117951cab5580fa90ca3f974bf393f79d108934f28b4b272345`.

## Training only

Use a separate checkout of `f46109adb` with the simulation dependencies
installed. Apply the [image recomputation patch](recompute.patch) there.
Use the files from this directory with `RECIPE` pointing to its absolute
path. Run from the root of that training checkout.

```bash
git apply "$RECIPE/recompute.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/ppo/train.yaml"
```

The patch is specific to the default differentiable, two-frame RGB
observation. Use one environment instance per training process. It binds
that instance's image generator to the image network for the lifetime of
the process. Keep the renderer and task deployment from the recipe.

A single 64-step FP32 image buffer at 4,096 environments would occupy 54 GiB.
The rollout stores the four physical values that determine both frames. At
each actor call the task rebuilds the two mean-centered 96 × 96 RGB images
in blocks of 1,024 and recomputes activations during backpropagation. The
actor reads only the six image channels, starting at offset four. The
asymmetric critic reads the same four physical values as in the base task.

A CPU comparison across 4,096 sampled states gave identical pixels, actor
outputs and input gradients for one actor step. The maximum difference in
weight gradients was 2.33e-10. Changing the first four entries of the full
observation while keeping its pixels fixed left the actor output unchanged.

## Evaluation

Start a fresh process in the **unpatched** checkout. Use the training YAML
with the original `env.yaml`, 256 evaluation environments and deterministic
actions. The full observation contains the four state values followed by
55,296 RGB values. Load the policy state strictly. Count only each world's
first episode. All worlds must finish. Select the first checkpoint scoring
at least 205/256 on seed 2731, then evaluate those exact weights once on
seed 777 with the same threshold.
