# Configure ODS from measured throughput

Use `embodichain.data_pipeline.configuration` to compute a static cache, reuse,
and pacing plan from two measured rates: accepted trajectory production (`g`)
and active learner demand (`t`). Apply the returned `ODSConfiguration` to
`OnlineDataEngineCfg`, then optionally attach `ODSFlowController` for
owner-side refill and pacing.

For cache mechanics, causal context layout, and delivery-budget / error rules,
see [Architecture and data flow](architecture.md).

## Inputs and units

| Input | Meaning and ownership |
| --- | --- |
| `accepted_episodes_per_second`, `g` | Accepted/published trajectories per active production second (including failed attempts and retries). Measure across complete refill intervals. |
| `training_chunks_per_second`, `t` | Completed training selections per active learner second (sampling, copies, feature conversion, transfer, and optimizer step), excluding deliberate pacing and evaluation waits. If probing updates/s, multiply by batch size `B`. |
| `ODSReuseProfileCfg` | Caller-supplied protection bounds `K_min <= K_max <= K_hard`, `qualified` flag, scope, and latency safety factor `s >= 1`. |
| `ODSRuntimeCfg` | Measured batch `B`, producer concurrency `P`, `first_publication_p95_seconds`, minimum cache diversity, measurement scope, and optional episode-storage memory allowance. |

Measurement notes:

- **Measure under concurrent placement**: producer-only or paced wall rates do
  not reflect active capacity when sharing CPU/GPU resources. Re-measure after
  changing `B`, `P`, representation, placement, or rendering.
- **Use `measure_ods_throughput(production, training)`**: converts two
  `ODSRateMeasurementCfg` records over a shared monotonic window into active
  and wall rates. Avoid taking mid-refill ratios from `get_stats()`, because
  counts and active durations advance on different boundaries.
- **Profile qualification**: throughput alone cannot prove learning-safe reuse
  bounds. New or unvalidated profiles may set `qualified=False` (preserved in
  the plan diagnostics) and require revalidation after material model, horizon,
  or distribution changes.

## Balance, cache, and rate formulas

The planner holds `B` and `P` fixed at their measured values and computes:

```text
K_balance = t / g
K = clamp(floor(K_balance), K_min, K_max)

L_safe = first_publication_p95_seconds * s
C_base = round_up_to_P(max(2*P, min_cache_episodes, P + ceil(B/K)))
C_desired = round_up_to_P(max(C_base, P + ceil(t*L_safe/K)))
```

If both episode-storage memory allowance `M` and per-episode bytes `E` are
provided (covering episode payloads only—reserve model, simulator, and
allocator memory separately):

```text
C_memory = P * floor(M / E / P)
C = min(C_desired, C_memory)        # raises if C < C_base
```

Effective pacing and refill targets account for usable unlocked cache quota:

```text
unlocked_budget = (C - P) * K
t_active_cap = min(t, unlocked_budget / L_safe)
t_target = min(t_active_cap, g * K)
u_target = t_target / B
g_target = t_target / K
refill_remaining_chunks = max(B, ceil(t_active_cap * L_safe))
initial_max_updates = floor(C * K / B)
learner_duty_estimate = t_target / t
producer_duty_estimate = g_target / g
```

When demand exceeds bounded supply, pace the learner; when supply exceeds
demand, request fewer refills while retaining the profile's budget. Use the
returned plan fields directly (the planner rounds conservative bounds down
internally) and treat cache sizing as a latency heuristic to verify at runtime.

## Calculate a plan

Complete CPU-only example with illustrative (unqualified) rates:

```python
from dataclasses import asdict
from embodichain.data_pipeline.configuration import (
    ODSReuseProfileCfg,
    ODSRuntimeCfg,
    configure_ods,
)

profile = ODSReuseProfileCfg(
    profile_id="illustrative-v1",
    scope="Illustrative numeric chunk workload; requires learning validation",
    qualified=False,
    min_chunks_per_episode=200,
    max_chunks_per_episode=600,
    hard_max_chunks_per_episode=1000,
)
runtime = ODSRuntimeCfg(
    batch_size=64,
    producer_envs=4,
    first_publication_p95_seconds=2.0,
    min_cache_episodes=8,
    measurement_scope="Illustrative concurrent rates, not a hardware result",
)
plan = configure_ods(1.0, 1000.0, profile=profile, runtime=runtime)
assert plan.episode_sample_budget == 600
print(asdict(plan))
```

Invalid rates, out-of-range profiles, or infeasible memory limits raise
immediately rather than disabling delivery protection.

## Apply the plan

| Plan field | Runtime owner |
| --- | --- |
| `buffer_size`, `batch_size`, `producer_envs` | Host configures engine cache, `gym_config["num_envs"]`, and consumer batch size. |
| `episode_sample_budget`, `episode_sample_hard_limit` | Passed to `OnlineDataEngineCfg` and enforced under the shared lock (see [Delivery budgets](architecture.md#delivery-budgets-and-error-semantics)). |
| `active_chunks_per_second_cap`, `training_chunks_per_second_target` | `ODSFlowController.prepare_batch()` spaces batch starts at the smaller rate (no catch-up credits after slow updates or eval pauses). |
| `refill_remaining_chunks` | Compared against coarse unlocked quota by `ODSFlowController` to trigger manual refill (distinct from legacy `sample_threshold` `refill_threshold`). |
| `publication_episodes_per_second_target` | Target production rate for runtime comparison; refills are scheduled as whole caches. |

```python
from embodichain.data_pipeline.datasets import OnlineDataSource, SequenceSpecCfg
from embodichain.data_pipeline.engine import OnlineDataEngine, OnlineDataEngineCfg
from embodichain.data_pipeline.runtime import ODSFlowController, ODSFlowControllerCfg

engine_cfg = OnlineDataEngineCfg(
    gym_config={**your_gym_config, "num_envs": plan.producer_envs},
    state_dim=your_state_width,
    action_dim=your_action_width,
    buffer_size=plan.buffer_size,
    buffer_device="cpu",
    refill_policy="manual",
    episode_sample_budget=plan.episode_sample_budget,
    episode_sample_hard_limit=plan.episode_sample_hard_limit,
    include_provenance=True,
)

with OnlineDataEngine(engine_cfg) as engine:
    source = OnlineDataSource(
        engine, schema=your_schema, observation_transform=your_feature_transform
    )
    flow = ODSFlowController(
        engine,
        ODSFlowControllerCfg(max_generated_episodes=3 * plan.buffer_size),
        plan=plan,
    )
    sequence = SequenceSpecCfg(history_length=2, prediction_horizon=64)
    for _ in range(1000):
        if not flow.prepare_batch(plan.batch_size):
            break  # Final supply cannot fund another complete batch.
        batch = flow.sample_context(source, plan.batch_size, sequence)
        train_step(batch)
```

Key controller contracts:

- **Ownership & validation**: `ODSFlowController` requires
  `refill_policy="manual"`, runs only in the creator process/thread, accepts
  only an `OnlineDataSource` bound to that engine, and validates `buffer_size`,
  `num_envs` (must divide `buffer_size` when a plan or `max_generated_episodes`
  is set), and budgets against `plan`. It does not start/stop the engine or
  snapshot/restore pacing state.
- **Planned vs. manual rounds**: with `plan`, call `prepare_batch(batch_size)`
  before every `sample_context()`—it schedules refills within
  `max_generated_episodes` (counting initial fill), waits for unlocked quota,
  and paces starts. Without `plan`, `prepare_batch()` only polls health/events
  and refills stay explicit via `flow.request_refill()`.
- **Bounded waits & callbacks**: `ODSFlowControllerCfg` defaults to `30 s`
  data/quota wait, `1800 s` full-generation wait (`flow.wait_for_generation()`
  accepts an optional shorter monotonic `deadline`), and `0.02 s` poll
  interval. Waiting loops check `check_health()`, read lightweight
  `get_flow_status()` counters, drain lifecycle events (also callable via
  `flow.drain_events()` after stop/failure), and invoke optional synchronous
  callbacks:

| Callback | Meaning |
| --- | --- |
| `progress()` | Check application deadlines or cancellation; raise to interrupt. |
| `on_events(events)` | Receive drained publication/eviction records (events are still drained if omitted). |
| `on_refill(generation, requested_at)` | Fires once per newly requested generation in host monotonic seconds (not when adopting an already pending refill). |
| `on_interval(kind, started, ended)` | Reports `data_wait`, `quota_wait`, and `usage_throttle` intervals in host monotonic seconds (including zero-duration waits). |

## Verify the plan

Observe several complete refills under concurrent load and cross-check:

| Check | What to record |
| --- | --- |
| Supply and consumption | Accepted episodes/s, completed chunks/s, and first/full-publication latency (keep active service rates separate from paced wall rates). |
| Protected reuse | Per-source delivered chunks vs. `K`, completed optimizer chunks, generation shares, and unused credits retired on replacement (retain history in the application; engine snapshots show active rows only). |
| Frame exposure | Unique anchors and valid supervised-frame counts via `loss_mask`. |
| Waiting and resources | Data/quota waits, intentional pacing, episode cache bytes, and total CPU/GPU memory. |

## Troubleshooting

| Observation | Check before changing configuration |
| --- | --- |
| Learner waits at zero quota | Separate intentional protection from under-provisioned supply; re-measure joint `g` before raising `P` and keep profile bounds. |
| Quota remains but sampling fails | Check write locks, continuity boundaries, sequence length, and segment/generation filters—positive unlocked quota alone does not guarantee an eligible window. |
| New trajectories retire unused | Inspect residence time, replacement cadence, and refill timing; higher production can increase waste. |
| First-generation data dominates | Inspect startup allowance, gaps, source age, and post-production drain; average targets do not constrain every tail. |
| Quality regresses at healthy throughput | Audit actual frame exposure and evaluation rollouts; throughput rates cannot guarantee convergence. |
| More producers lower throughput | Re-measure learner capacity and CPU/NUMA/GPU contention under joint load. |
