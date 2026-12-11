# Task1181 stock CLI 演示复跑

先把纸杯放在自己的垫上，再分别由右手持瓶、持勺，左手接稳后分别放到瓶垫和勺垫。使用原场景和标准 CLI 从初态规划并执行，不使用旧轨迹作为动作输入。

| 构型 | 原速实跑 | 说明 |
| --- | ---: | --- |
| Franka | 74.08 s | 18 段，交接时两手分开夹持；仅用户指定的瓶子终态接触斑严格项豁免 |
| UR10 | 85.52 s | 依次完成杯、瓶交接和勺交接 |
| Tianji | 104.00 / 104.76 s | D04 同配置从初态双跑，均为 20/20 段，瓶、勺交接和三件物体的终态支撑均通过 |

Franka 的瓶子在原垫上，终态距落点约 30.8 mm；原严格支撑失败记录保留。所有已有终态、接触或完整任务的证据声明保持实际演示配置的原值，未将视频演示通过等同于严格资格。

Tianji 的精简入口只保留 D04。纸杯流程不变；瓶在原垫内外移并抬高释放，给左腕留出避开杯垫的余量；右手在中央递勺，左手先移到接勺位，再在瓶子内侧转勺并从原勺垫上方释放。两次实跑都用逐指接触记录独立确认瓶和勺的交接，杯、瓶、勺各通过连续 3.0 s 原生支撑检查。历史 C05 全程回执以及后续失败记录仍保留，不再供运行入口选择，也不改原完整任务的严格资格。

场景归档、碰撞网格、抓姿标签和验收合同均不变。肩部运动链的四个关节坐标原点仍按 `stock_cli/tianji/urdf-origins.yaml` 从固定归档重建；准备步骤会校验输入和输出 SHA-256。Franka 与 UR10 的精简样板曾从 seed 0 初态分别再现 18/18 和 16/16 段，本次没有修改这两套配置。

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
