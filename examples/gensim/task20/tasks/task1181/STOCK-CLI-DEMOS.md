# Task1181 stock CLI 演示复跑

先把纸杯放在自己的垫上，再分别由右手持瓶、持勺，左手接稳后分别放到瓶垫和勺垫。使用原场景和标准 CLI 从初态规划并执行，不使用旧轨迹作为动作输入。

| 构型 | 原速实跑 | 说明 |
| --- | ---: | --- |
| Franka | 74.08 s | 18 段，交接时两手分开夹持；仅用户指定的瓶子终态接触斑严格项豁免 |
| UR10 | 85.52 s | 依次完成杯、瓶交接和勺交接 |
| Tianji | 99.40 s | 19/19 段；两次交接由每指的接触记录确认，三件物体各通过终态 3.0 s 支撑检查 |

Franka 的瓶子在原垫上，终态距落点约 30.8 mm；原严格支撑失败记录保留。所有已有终态、接触或完整任务的证据声明保持实际演示配置的原值，未将视频演示通过等同于严格资格。

Tianji 保留原始场景及抓姿缓存键。将纸杯落点移至原垫内的安全位置、调整原瓶垫上的落瓶姿态以及左手放勺的方位和预放置路点，避免腕部碰动已经摆放的物体和垫子。瓶和勺终态中心分别距原垫中心约 3.3 mm 和 1.1 mm。肩部运动链的四个关节坐标原点按 `stock_cli/tianji/urdf-origins.yaml` 从固定归档重建，物理网格不变；该准备步骤会校验输入和输出 SHA-256。原先超时记录和完整任务的历史严格资格保持不变。

Tianji 的上述通过是 C05 的完整单轮实跑和视频回执，不是重复成功率结论。后来从固定归档重建的精简配置，与 C05 的有效配置、编译合同和物理资产内容相符（仅诊断输出目录不同），但两次额外实跑分别遇到勺子交接滑脱，以及放瓶过程中扰动杯垫、随后搬勺失稳。后续的姿态和物理子步实验尚未产生新的完整通过回执；保留 C05 的实际参数，不把失败变体作为演示入口。

本次独立精简样板中，Franka 与 UR10 从 seed 0 初态分别再现 18/18 和 16/16 段，耗时与原实跑一致，原生支撑和冻结碰撞网格/标签一致。Tianji 的有效配置、语义及资产同样等价；五轮新精简样本未取得整题通过（杯支撑、勺交接或放置失稳）。额外使用未精简的原 C05 YAML 从同一初态复跑也出现勺子搬运失稳。此问题在原版布局同样存在，因此不改变原 C05 视频记录，也不将静态等价当成新的物理通过或稳定性保证。

## 复跑

按[归档清单](../../sources.yaml)和[暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)下载、校验、解包 Task1181 的固定归档。保留原碰撞网格和 USD 依赖，使用兼容的 EmbodiChain 运行时 `32eaf155aa91ce9e87359db6e0f0314d740e688e`、DexSim 0.7.0rc1、seed 0 及 25 Hz，运行时无渲染。

下面的标签清单来自本轮实际物理验证产生的文件。准备同一缓存键的标准标签，再按清单进行原始姿态子集选择和 SHA-256 核对；不可更改姿态值、重命名其他标签键或使用不相符的缓存。如果重生成的采样不相符，需另行验证，不能冒充原演示输入。

```bash
(
  set -eu
  robot=franka  # or ur10 / tianji
  suite="examples/gensim/task20"
  config="$suite/tasks/task1181/task.$robot.stock-cli.yaml"
  root="$(mktemp -d)"
  export EMBODICHAIN_DATA_ROOT="$root/data"
  python "$suite/prepare_stock_cli.py" 1181 --robot "$robot"
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/raw"

  python - "$robot" "$suite/tasks/task1181/stock_cli/label-subsets.yaml" "$root/raw" "$root/labels" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys

import torch
import yaml

robot, recipe, raw, labels = sys.argv[1:]
raw, labels = Path(raw), Path(labels)
labels.mkdir()
for name, entry in yaml.safe_load(Path(recipe).read_bytes())[robot].items():
    path = raw / name
    poses = torch.load(path, map_location="cpu", weights_only=True)["grasp_pose"]
    if len(poses) != entry["source_pose_count"]:
        raise ValueError(f"Unexpected grasp count: {name}")
    selected = poses[entry["indices"]].contiguous() if "indices" in entry else poses
    actual = sha256(selected.contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    if actual != entry["selected_float32_sha256"]:
        raise ValueError(f"Unexpected grasp samples: {name}")
    with (labels / name).open("xb") as out:
        torch.save({"grasp_pose": selected}, out)
PY
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
    --device cpu --headless --renderer no-render --max_episodes 1 \
    --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
)
```

重任务使用独立数据目录和整机 RAM 监控，串行执行。对照原复跑时保留当时核验的碰撞网格缓存。新结果按相同标准单独验收。
