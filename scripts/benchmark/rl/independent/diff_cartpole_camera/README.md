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

## APG

[Initial config](apg/train.yaml) · [Continuation](apg/continue.yaml) ·
seed 0 · 4,096 environments · 64 steps per update · 262,144 transitions per
update. The initial run started from random weights. The continuation used
only its own APG checkpoint and optimizer state. Both stages used the
original task reward. The earlier 256-environment run scored 243/256 at
3,276,800 transitions.

| Stage | Update | Transitions | Validation, seed 2731 | Benchmark, seed 777 |
| --- | ---: | ---: | ---: | ---: |
| Initial | 60 | 15,728,640 | 210/256 | 200/256 |
| Continued | 70 | 18,350,080 | 226/256 | 226/256 |

Validation runs every 10 updates. The first checkpoint to qualify for the
benchmark fell five episodes short there. The second stage restarted the
cosine schedule at 0.0002. Ten more updates passed both checks. The two
training intervals took 51 min 9 s and 6 min 53 s through each listed
checkpoint, including startup and excluding evaluation. The EC replay
reproduced all 256 outcomes. The two checkpoints have these SHA-256 digests.

- Update 60 · `daa524910cf0d203e7e521b2b16eb50f0a763704972c6f51fd36042a15501238`
- Update 70 · `b34e245eaf835e82fdc611a3ed161464cfa17c6d4bfabb9cd84b4e7c9f7df60c`

## SHAC (eager)

[Training config](shac_eager/train.yaml) · [Evaluation config](shac_eager/eval.yaml) ·
seed 0 · 4,096 environments · 32 steps per update · 131,072 transitions per
update. Training started from random weights. The training deployment
adds the cart centering cost. Evaluation uses the original reward. The
actor sees the two RGB frames. Only the critic reads the state.

| Update | Transitions | Validation, seed 2731 | Benchmark, seed 777 |
| ---: | ---: | ---: | ---: |
| 220 | 28,835,840 | 77/256 | — |
| 240 | 31,457,280 | 161/256 | — |
| 260 | 34,078,720 | 106/256 | — |
| 280 | 36,700,160 | 236/256 | 246/256 |

Validation runs every 20 updates. The first qualifying checkpoint took
54 min 59 s from launch on a shared GPU, including startup. The mean
absolute final angle was 0.0783 rad. EC replay reproduced all 256 results.
The earlier run at 256 training environments scored 239/256 at 2,621,440
transitions and is retained for comparison.

Checkpoint SHA-256
`75753f12c14e5948a319ab97fdc7cc8e915571893cf5e3687f1f3b6776f4899a`.

## Training only

Use a separate checkout of `f46109adb` with the simulation dependencies
installed. Apply the [image recomputation patch](recompute.patch) there.
Use the files from this directory with `RECIPE` pointing to its absolute
path. Run from the root of that training checkout.

```bash
git apply "$RECIPE/recompute.patch"
# Run the chosen method in its own process.
python -m embodichain.learning.rl.train --config "$RECIPE/ppo/train.yaml"
python -m embodichain.learning.rl.train --config "$RECIPE/shac_eager/train.yaml"
```

For APG, start with the initial configuration. Set `APG60` to the absolute
path of its `v4096_cart_apg_step_15728640.pt` file. Continue from that
checkpoint using the same training checkout.

```bash
python -m embodichain.learning.rl.train --config "$RECIPE/apg/train.yaml"
python -m embodichain.learning.rl.train --config "$RECIPE/apg/continue.yaml" \
    --resume "$APG60" --resume-scheduler restart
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

Start a fresh process in the **unpatched** checkout. Use the PPO or APG
training YAML for the relevant stage or the SHAC evaluation YAML with the
original `env.yaml`, 256 evaluation environments and deterministic actions. The full observation contains the four state values followed by
55,296 RGB values. Load the policy state strictly. Count only each world's
first episode. All worlds must finish. Select the first checkpoint scoring
at least 205/256 on seed 2731, then evaluate those exact weights once on
seed 777 with the same threshold.
