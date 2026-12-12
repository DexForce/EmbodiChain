# Newton Neural experiment data

This branch stores the data from the EmbodiChain Newton Neural integration and
ANYmal-C PPO transfer experiments. The archives contain the generated
trajectory shards, dynamics and policy checkpoints, fixed-action tapes,
diagnostic captures, benchmark timings, evaluation reports, settings, and
run logs. `MANIFEST.json` gives the SHA-256 digest and size of each archive.
`file-index.json` lists the complete set of archived files and symlinks.

| Archive | Contents |
|---|---|
| `reference-tasks` | Cartpole and Ant reference recordings, learned checkpoints, and audits |
| `anymal-initial` | Initial ANYmal-C recording, scaling pilots, paired PPO runs, and diagnostics |
| `anymal-teacher-resampling` | Snapshot A/B, mature teacher recordings, and qualification variants |
| `anymal-yaw-trajectories` | Balanced-start and matched-action-bound training shards |
| `anymal-yaw-runs` | Yaw diagnostics, refinements, and the completed three-seed PPO comparison |
| `anymal-ppo-trajectories` | DexUni labels on PPO actions, model-visited states, and pre-failure branches |
| `anymal-ppo-transfer-runs` | PPO action tapes, controlled diagnostics, mixed fine-tuning, and qualification results |

The numerical arrays and experiment checkpoints retain their original bytes.
Text reports replace workspace paths with placeholders and GPU identifiers
with consistent aliases. The two published Ant and Cartpole NeRD baseline
weights are available from the pinned links and checksums in
`MANIFEST.json`. The original exported manifests are included.

## Download and restore

Run this from a clean checkout of the Newton Neural implementation. The data
restore expects Git LFS, GNU tar with Zstandard support, and Python 3.

```bash
set -eu
embodichain_root="$PWD"
data_checkout="$(mktemp -d)/newton-neural-data"
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch codex/newton-neural-experiment-data \
  https://github.com/DexForce/EmbodiChain.git "$data_checkout"
(
  cd "$data_checkout"
  git lfs pull --include='archives/*'
  sha256sum -c SHA256SUMS
)
for archive in "$data_checkout"/archives/*.tar.zst; do
  tar --zstd --keep-old-files -xf "$archive" -C "$embodichain_root"
done
python - <<'PY'
from pathlib import Path

repo = Path.cwd().resolve()
for file in (repo / "outputs/newton_neural").rglob("*"):
    if file.is_file() and file.suffix in {".json", ".yaml", ".md", ".log", ".py"}:
        text = file.read_text()
        if "@EMBODICHAIN_ROOT@" in text:
            file.write_text(text.replace("@EMBODICHAIN_ROOT@", str(repo)))
PY
```

To fetch a single archive, set `git lfs pull --include` to the corresponding
`archives/<name>.tar.zst` path and compare its digest with `SHA256SUMS`.
Configs that share data or checkpoints may also need another archive.
Runtime versions are recorded in the metadata alongside each experiment.
The SDK and third-party binaries come from the normal installation sources.
