# Record a DexTrove grasp grid

This example records the top-ranked grasp for each compatible DexTrove object
and each of the seven bundled grippers. It requires CUDA, a DexSim build with
FastRT offscreen cameras, the GraspBenchmark gripper assets, and FFmpeg with
libx264 and ffprobe on PATH.

To record one complete physical round for the first 256 pairs, pass the local
download directory that contains `categories/`.

```bash
python -m embodichain run-example benchmarks/grasp_pose_generator/record_dextrove \
  --dextrove-root /path/to/downloaded/DexTrove \
  --grid-pages 1 --output outputs/benchmarks/dextrove-first-page --resume
```

To cover all eligible pairs once, omit `--grid-pages`. The equivalent benchmark
command is

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --dextrove-root /path/to/downloaded/DexTrove \
  --grid 256 --headless --record-grid --resume \
  --output outputs/benchmarks/dextrove-all-pages
```

Each 16 × 16 page shares one PhysX clock. The benchmark captures each station
from its own 64 × 64 RGB camera every fourth 0.01 s physics step and writes the
tiles in row-major order. The resulting `mosaic.mp4` plays at 25 fps and
1024 × 1024. A station with no grasp candidate stays visible during its peers'
trials. Unused cells on the last page are black. Pages play in dataset order.
A page with no physical trials contributes zero frames. If every page has
zero frames, the benchmark writes the recording manifest only.
Large PNG and JPEG material maps use page-local render copies with a maximum
edge of 256 pixels to bound GPU texture memory. Grasp generation and PhysX
use the original object and hand geometry.
The output includes the import eligibility of every downloaded UUID in
`dextrove_inventory.json` and the page and cell outcomes in `recording.json`.
If an object fails to settle or candidate generation raises an error, its cell
records the reason and the other stations continue. `failed_pages` identifies pages to record again with
`--resume`. Each retry records the whole page on a shared simulation clock.
