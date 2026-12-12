# Newton Neural integration results

The standalone Newton Neural provider runs Cartpole, Ant, and the ANYmal-C flat
benchmark. The ANYmal-C experiments still leave two open requirements for
deployment. Policies trained in Newton Neural failed when transferred to
official DexUni, and the measured end-to-end PPO speedup fell below the
1.20× target.

The [experiment data snapshot](https://github.com/DexForce/EmbodiChain/tree/d02a572a6feaabdc92d1acc2dd15f9efe3b17de3)
contains the trajectory shards, model and policy checkpoints, fixed-action
captures, diagnostics, timings, configs, logs, and restore instructions. Its
[manifest](https://github.com/DexForce/EmbodiChain/blob/d02a572a6feaabdc92d1acc2dd15f9efe3b17de3/MANIFEST.json)
provides checksums and the original published NeRD references.
The selected [JSON reports](experiment_results/) keep the numeric evidence
reviewable in the code branch. The archive retains the complete generated data.

## Runtime coverage

The tested stack used Python 3.12, DexSim Engine 0.7.0rc1, Newton 1.8.0,
CUDA 12.8, and Newton Neural revision `4aaba296492df4fa3a1b642c034be7d7b5ea685b`.
The GPU experiments ran on NVIDIA RTX PRO 5000 72 GB Blackwell devices.
The [Cartpole audit](experiment_results/cartpole-audit.json) includes a native
comparison with published NeRD weights. The [Ant audit](experiment_results/ant-audit.json)
records the legacy physics-signature mismatch on the tested SDK.

## Rollout snapshots and teacher qualification

Disabling `episode_context_in_info` removed the whole-batch metadata snapshot
from the two PPO benchmark configs. In the 4,096-arena A/B, DexUni improved
from 59.8k to 205.2k steps/s and Newton Neural from 86.1k to 333.3k steps/s
over 12 measured updates. Terminal flags and reset row IDs matched. The
largest DexUni policy observation difference was 4.2e-5.
[Snapshot A/B](experiment_results/episode-context-ab.json)

Resampling from a mature DexUni policy expanded the observed speed range.
Live-contact autoregressive fine-tuning reduced the 64-step yaw tracking ratio
from 1.650× to 1.098× at seed 142. That candidate passed the frozen-teacher
replay and cross-evaluation used for the second full PPO run. The independent
seed 417 result was 1.133×, above the same 1.10× limit.
[Coverage and qualification variants](experiment_results/teacher-resampling-qualifications.json)
· [Seed 142](experiment_results/yaw-qualification-142.json)
· [Seed 417](experiment_results/yaw-qualification-417.json)

## Completed PPO comparison

Both solvers used 4,096 arenas, 24 rollout steps, 500 updates including
three warmups, and seeds 42, 43, and 44. Each policy was evaluated for
256 episodes in official DexUni. The paired median speedup was **1.034×**.
The first 12 measured updates yielded 1.240× and the last 12 yielded 1.022×.
The first full comparison on the earlier checkpoint yielded 1.016×.
[Protocol](experiment_results/full-ppo-protocol.json)
· [Initial comparison](experiment_results/anymal-initial-ppo-comparison.json)
· [Second comparison](experiment_results/full-ppo-comparison.json)
· [Timing by phase](experiment_results/full-ppo-phase-timings.json)

The three Newton Neural PPO policies failed in **768 of 768** official DexUni
episodes. Failure in the training solver was 0–0.39%. With identical initial
states and applied joint targets from those policies, all 64 Newton Neural
arenas survived through step 64 for each seed. DexUni survivors were 7, 15, and 7.
Calibration limits applied during official evaluation left 97.7–100% failures.
[Transfer diagnosis](experiment_results/full-ppo-transfer.json)

## PPO action qualification

Controlled replay from failure-adjacent and early states tested 1,265
matched windows. Changing joint target combinations while holding the
absolute per-joint changes fixed reduced the eight-step state error by
8.2–10.5%. Halving the changes at fixed direction reduced it by 2.5–4.1%.
Replacing the contact inputs alone reduced it by 1.7–3.0%. Providing the
full reference state reduced it by about 70%, showing the scale of error
accumulation during autoregressive stepping.

DexUni labeling added 794,191 valid frames drawn from PPO reset replay,
model-visited states, and pre-failure branches. The seed-44 PPO tape was
held out of data collection and training.
[Recording provenance](experiment_results/ppo-replay-recording.json)
· [Feature coverage](experiment_results/ppo-feature-coverage.json)
· [Normalization parity](experiment_results/ppo-normalization-parity.json)

| Candidate | Teacher yaw ratio | Held-out PPO failure gap | Frozen teacher cross-evaluation |
|---|---:|---:|---|
| Baseline | 1.098× | 89.1 percentage points | Pass |
| Mixed fine-tuning with widened state normalization | 1.423× | 1.6 percentage points | Pass |
| Joint update on teacher and PPO batches | 1.246× | 3.1 percentage points | Pass |
| Closest joint candidate | 1.112× | 7.8 percentage points | Pass |

The teacher replay still uses the 1.10× tracking limit and the five-percentage-point
failure margin. Frozen PPO actions also require failure agreement within five
percentage points in either direction. The best PPO agreement reproduced 58 of 64
falls against 57 of 64 in DexUni with the same state and applied targets. Each
candidate falls short on at least one replay criterion, so this round's full
PPO comparison remains pending the combined qualification.
[Controlled comparisons and all qualification reports](experiment_results/ppo-replay-and-qualification.json)
· [Closest candidate](experiment_results/ppo-near-qualification.json)
