# Run exported locomotion actors

Install the paired SDK and extensions and an ONNX Runtime distribution.
For a checkout with CPU ONNX Runtime, run the following from the repository root.

```bash
python -m pip install -e . -e ./extensions onnxruntime
```

Both actors below accept NumPy inputs on CPU. Create one instance per robot
stream, reset at episode boundaries and close it when finished. A controller
owns simulation timing, joint ordering, observation construction and sending
commands. Running an actor alone does not advance a simulator.

## MicroDuck

The actor accepts 61 observation values and returns 14 raw actions.
It checks the ONNX signature and initializes any LSTM memory from the exported
state widths. The optional standby graph must be feed-forward. During standby,
the primary memory is preserved. With no standby configured, the main actor
remains active.

```python
from embodichain.extensions.models.policy.microduck_actor import MicroDuckActor

actor = MicroDuckActor("policy.onnx", fallback="velstand.onnx")
try:
    actor.reset()
    for observation, standby in observations:
        action = actor.step(observation, use_fallback=standby)
        apply_action(action)
finally:
    actor.close()
```

The example assumes the host supplies observations and applies the raw
actions at 50 Hz. See `examples/learning/microduck_policies/_replay.py`
for an integration with the motion policy evaluator.

## RP1 PartyMimic

`PartyMimicPolicy.from_onnx(path)` reads the matching deployment YAML
next to the actor. The adapter assembles a ten-sample history, uses a reference
window of eleven frames and scales raw actions into joint targets. The caller
supplies measured state and reference poses in policy order.

```python
from embodichain.extensions.models.policy.partymimic import (
    PartyMimicPolicy, sparse5_window,
)

policy = PartyMimicPolicy.from_onnx("rp1_sparse5.onnx")
try:
    policy.reset(read_state(), sparse5_window(clip, 0))
    for frame in range(len(clip)):
        targets = policy.step(read_state(), sparse5_window(clip, frame))
        apply_joint_targets(targets)
finally:
    policy.close()
```

Here `clip` has shape (frames, 6, 7) with xyz positions and xyzw quaternions.
`read_state()` supplies a `PartyMimicState`. A policy constructed with an
existing ONNX Runtime session leaves that session under caller ownership.

## Integrate another exported policy

Use `embodichain.learning.inference.TensorGraphExecutor` with an explicit
`TensorSignature` for a known interface. For ONNX, the executor can also read
the signature from the session it opens. Check input and output names, dtypes
and shapes before acting. `run_numpy()` handles CPU inference and keeps
returned arrays valid across calls. The host passes any recurrent outputs back
as inputs on the next tick. Use tensor calls for CUDA or PT2 input gradients.

Native training checkpoints still need their model definitions and
normalization state. Load them in the original policy code before exporting
an evaluation actor. TorchScript has a separate loader.
