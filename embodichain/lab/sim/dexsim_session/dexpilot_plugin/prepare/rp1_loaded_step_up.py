import shutil
import sys
from pathlib import Path

import embodichain

output = Path(sys.argv[1])
sys.path.insert(0, str(Path(embodichain.__file__).resolve().parents[1]))
from examples.learning.partymimic import prepare
from examples.learning.partymimic.export_clip import export_step_up_clip

rp1, upstream = output / "rp1", output / "cache/upstream"
rp1.mkdir(parents=True, exist_ok=True)
upstream.parent.mkdir(parents=True, exist_ok=True)
prepare._upstream(upstream)
prepare._robot(upstream)
prepare._download_policy(rp1, upstream)
shutil.copytree(upstream / prepare._ROBOT_DIR, rp1 / "robot", dirs_exist_ok=True)
export_step_up_clip(
    rp1 / "step_up.npz", rp1 / "rp1_sparse5.onnx", rp1 / "robot" / prepare._XML
)
