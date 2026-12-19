# Tensor graph inference

`embodichain.learning.inference` exposes `TensorGraphExecutor`, `TensorSpec`,
`TensorSignature` and `GraphCapabilities`. The public facade lives in
`learning/inference/executor.py`; `types.py` owns immutable value contracts,
while `_onnx.py` and `_torch_export.py` own backend adaptation. The executor accepts a
resolved graph file and a generic tensor signature. Callers own manifest parsing,
model factories, input preprocessing and robot/task state.

The opt-in submodule `embodichain.learning.inference.nmg` owns NMG deployment
without importing the simulator or official extensions. `NeuralMotionGenerator`
owns the verified graph, physical limits and single-step integration. It accepts
per-tick targets and caller-owned `NMGState` via `step()`. Fixed-goal `rollout()`
and borrowed `MotionRuntime` sessions keep waypoint progress separate and
reuse that executor. See [neural provider routing](../motion-planning/planner-details.md#neural-provider-adapter)
for scene binding and retiming.

Inputs and outputs are flat named tensor mappings. Signature validation checks
exact names, supported dtypes, ranks, fixed dimensions and shared symbolic axes;
it does not silently cast. Tuple PT2 outputs follow declared signature order;
dict PT2 and ONNX outputs bind by name. Artifact constraints remain authoritative.
Capabilities report device, input/output names, batch restrictions, autograd and
output ownership. Do not infer policy-specific joints or goal counts from them.

Outputs own storage across later calls. ONNX uses inference-only execution and
has no input-gradient contract. PT2 preserves Torch autograd for supported graph
operators; that is not a claim that every exported operator is differentiable.
State/input-mutating PT2 programs are rejected. Use native model loading outside
this executor for weight-only artifacts.

CUDA execution uses a compute stream fixed at executor construction; ONNX also
binds that stream to its session and IOBinding.
ORT treats the default stream's zero handle as absent; the ONNX host therefore
uses an owned non-default stream for that case and verifies the session's actual
stream binding. Explicit non-default streams remain unchanged.
ORT's normal run-end synchronization and pinned-buffer cleanup remain enabled.
IOBinding avoids host tensor copies; it does not promise a synchronization-free
deployment loop. Disabling provider synchronization also defers internal buffer
cleanup and can cause unbounded retention and unsafe session destruction.
Each call waits for its caller's current stream, retains input storage while work
is pending and connects output readiness back to that stream. Callers must make
their inputs ready on that current stream first. Do not assume a session rebinds
itself to whichever stream happens to be current. CPU execution uses CPU values;
backend capability and signature errors remain explicit.

Focused production coverage belongs to `tests/learning/inference/`. Keep import
isolation, named mixed-dtype inputs, dynamic shape boundaries, output stability,
PT2 gradients and CUDA stream dependencies separate from model-quality tests.
