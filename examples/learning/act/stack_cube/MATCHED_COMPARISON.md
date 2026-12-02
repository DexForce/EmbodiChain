# Matched offline, batch DAgger and ODS comparison

This entry separates the source workflow from the feedback expert and learner.
It does not change the existing staged `train.py` entry.

| Arm | Dataset and workflow |
|---|---|
| N | Feedback-expert nominal trajectories supplied through ODS |
| D | ODS with dense expert labels on the collecting student's real states |
| B | Roundwise DAgger: pause training, collect to disk, aggregate, then train; no `OnlineDataEngine` |
| F | Cold offline BC on the exact complete trajectory set used by N |
| FD | Cold offline BC on the exact complete trajectory set used by D |

F and FD have their entire source dataset before update one. They measure data
availability and replay utilization; FD is not an interactive DAgger algorithm.
Their source collection cost is shared with N or D and must be reported
separately. D versus B compares the complete streaming and roundwise supply
schedule, including the unlocked live rows. It does not isolate one engine
implementation detail. FD versus F also changes data coverage and collection
cost, so it is not an equal-data-size ablation.

## Shared recipe

- Fresh ACT per learning seed, with only ImageNet visual pretraining. Within a
  seed, all arms load the same fresh initial weights, normalization and first
  ten newly qualified nominal demonstrations. No task-trained warm start.
- Original dual 256-pixel cameras and RGB-derived descriptors, 224-pixel model
  images, proprioception and absolute control time. The model still outputs
  20 actions; evaluation and student collection replan every control (q1).
- The feedback expert uses a fixed wrist orientation, actual grasp geometry and
  support-triggered release, with no cube-yaw requirement. Privileged poses and
  phase labels are excluded from student inputs.
- Nominal expert rollouts provide H20 targets. Expert queries at actual student
  states provide H1 targets, preserving original control indices and valid
  fragment boundaries. Executed student actions never become expert targets.
- The objective averages errors per anchor and phase before applying G/T/S
  weights 0.5/0.375/0.125. This keeps H1 corrective anchors from being diluted by
  H20 nominal sequences. Missing phases renormalize the remaining weights.
  Nominal phase tags use the qualified-grasp tracker and expert opening;
  corrective tags use the expert's current grasp/lift/support classification.
  These are supervision tags, and the common recipe is evaluated as a bundle.
- Action normalization uses zero mean and standard deviations
  `[0.048, 0.048, 0.048, 0.24, 0.24, 0.24, 1]`. The evaluated translation and
  rotation request norms are bounded by 0.048 and 0.24, corresponding to 24 mm
  and 0.12 rad in the configured manager. The expert uses a 12 mm translation
  bound near contact.
- N collects 300 accepted nominal episodes. B and D each collect 300 nominal
  and 240 corrective episodes, from frozen per-kind candidate orders. The
  first ten nominal episodes count toward these quotas. Attempts, invalid
  labels and effective supervision are reported rather than assumed equal.
- Collection-policy epochs are fixed by generation and refreshed every 1,000
  updates. B and D query the same epoch number for a given generation, using
  their own policy weights. The expert execution probability on corrective
  rollouts is `max(0, 0.5 * (1 - snapshot_update / 6000))`; it is zero at and
  after the 6k snapshot. Expert target queries continue through all 300 controls.
- All formal runs complete exactly 24,000 successful updates, batch 32. Data
  coverage gates require the complete declared corpus by update 22k, then allow
  the remaining updates without further collection.
- N/D retain ten producer environments, twenty live slots and a minimum of 192
  committed live draws before a slot group is replaced. Their batches contain
  eight live and twenty-four historical anchors. B uses the same recent/history
  sampling proportions from resident disk-backed episodes without ODS credits.
  F/FD sample uniformly over the complete source episode set. Every episode
  sampler draws uniformly among valid frames within its selected episode.

## Protocol and execution

The GPU10 study excludes physical GPU indices **6 and 7**, and their recorded
UUIDs. Selection, pinned jobs and direct worker/evaluator entry points enforce
the exclusions. Admission requires no compute-process rows, less than 500 MiB
device memory and low utilization, followed by a global GPU lease recheck.
Two experiment slot locks bound concurrent single-card jobs. A collector and
learner share that job's single visible GPU; no DDP is used.

Create a new output directory with a frozen checkout at `OUTPUT/src`. `prepare`
reads a preceding input panel directory containing `protocol.json` with
`panda_urdf`, and `manifests/{train,calibration,development}.json`. Requests use
the format described in the parent README. Historical roots are read to exclude
attempted or diagnosed starts from the new confirmation candidates.

```bash
python -m examples.learning.act.stack_cube.compare prepare \
  --root "$STUDY_OUTPUT" --previous "$PREVIOUS_PANEL" \
  --history "$PREVIOUS_PANEL" "$OTHER_HISTORY"

CUDA_VISIBLE_DEVICES="" python -m examples.learning.act.stack_cube._study_preflight \
  fixtures --root "$STUDY_OUTPUT"

python -m examples.learning.act.stack_cube.compare preflight --root "$STUDY_OUTPUT"
python -m examples.learning.act.stack_cube.compare run --root "$STUDY_OUTPUT"
```

The prepared protocol freezes three new learning seeds and a new 500-scene
confirmation panel. Each seed has separate, deterministic nominal/corrective
candidate orders. Existing calibration/development scenes remain excluded from
training. The real-simulation preflight uses disposable weights and smaller
budgets; it checks expert qualification, all five workflows, original-frame
H1/H20 masks, owned publication/recycling, stored-versus-queried labels and exact
initial camera/state bytes after loading the shared initial checkpoint.

## Persistence, evaluation and interpretation

N/D/B preserve every accepted episode's RGB, state, queried expert targets,
executed actions, expert-control mask, phase and original control indices.
Archives are lossless Zstandard streams with compressed-file and training-tensor
SHA256 receipts. They are complete before publication or batch readiness.
Floating training inputs and labels represent both signed zeros as `+0.0`
before archiving, with no change to their numerical values. ODS copies their
bytes directly, and the raw native physical traces remain unchanged. The digest
still distinguishes zero sign bits; no numeric tolerance replaces byte checks.
The learner's public owned ODS snapshot must match its archived training bytes.
Retained training tensors have a 64 GiB bound; decompression has a separate
2 GiB temporary-group bound. Process RSS additionally includes models, live
buffers, archive temporaries and native allocations.

Source failure, exhausted candidate lists, nonfinite updates or audit failures
stop an attempt with evidence. Live credit is committed only after successful
optimizer work. Frozen online studies do not promise exact sampler recovery or
accept a silent restart. Failed preflight snapshots are retained independently
of formal runs.

Each policy is evaluated alone for 300 controls and requires continuous native
physical stability over the final twenty. A fresh process constructs each
fifty-scene batch. Each batch holds one allowed GPU across all fifteen
seed/arm combinations and requires exact initial state/front/wrist RGB digests.
Motion guards compare issued requests, TCP targets and actual object motion;
the final time-limit reset is disabled during this fixed-horizon evaluation.
The EEF observation stores signed left/right finger positions. Descriptive
hover checks use both joint-position magnitudes. This reporting convention
does not change the native released/stable acceptance conditions.

The final report contains three tables for time/memory, stage outcomes and the
complete five-method leaderboard. Per-seed results and paired scene intervals
are retained. Shared-scene bootstrap intervals condition on the three trained
policies and do not estimate training-seed uncertainty. GPU hours are child-job
wall reservations rather than utilization-integrated compute. Device memory is
global telemetry and cannot be attributed to one process when contexts coexist.
Performance and collection costs are reported separately from policy success.
