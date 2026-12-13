# Task1184 主库演示复跑

本目录新增三个独立的主库演示入口，保留原严格入口和旧归档布局。
三路均从初态先按停止键，再转调速旋钮，随后把蓝瓶和杯子依次直立放入
托盘，通过原生支撑与全占地核验。演示通过不替代原严格整题验收。

| 构型 | 历史原生段数 | 旋钮握持净转 | 停止键峰值与回弹 |
| --- | ---: | ---: | --- |
| Franka | 18/18 | 约 0.678 rad | 2.622 / 2.773 mm，单次按下及回弹 |
| UR10 | 20/20 | 约 0.606 rad | 2.304 / 2.773 mm，单次按下及回弹，未达全行程 |
| Tianji | 19/19 | 约 0.656 rad | 5.394 / 5.394 mm，单次全行程及回弹 |

旧 `simulation.press` 入口按场景刚体解析，不能直接作用于该停止键的
`SceneLinkRef`。这些演示通过 stock 的末端姿态和手指命令真实接触机关。
各自的按钮、调速旋钮及局部抓点未跨构型照抄。Franka 放瓶后先抬手避让，
不把瓶子碰倒；UR10 由右手持瓶和放瓶，左手随后取杯，保留先瓶后杯。
两件物体均完整入盘、保持直立，并各有 3 秒原生支撑。

## 双环境复检

[固定输入复检](../../README.md#paired-reset-checks)中，三个构型分别调整取杯方向和接近距离。
UR10 和 Tianji 还调整了瓶子的盘内目标，Tianji 在取杯前增加避让路点。
两端的仿真时长一致：Franka 65.52 s、UR10 72.92 s、Tianji 73.84 s。
瓶、杯各自连续支撑 3 s，未改动按键和旋钮判据。

## 暂存旧归档

按[归档清单](../../sources.yaml)和[暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)
校验并展开 Task1184 归档，保留其中的碰撞网格和 USD 依赖。实跑使用
DexSim 0.7.0rc1、Newton 1.8.0、默认物理后端和种子 0。

Tianji：在较短的独立工作树（如 `/tmp/t20.XXXXXX/repo`）使用以下步骤。
长绝对路径已实测触发 DexSim 256 字节格式缓冲区断言；这里只从已展开的
旧归档复制完全相同的原字节，保留依赖内部相对路径，不删除或替换旧文件。
Franka 和 UR10 不用此步骤。

```bash
python - \
  "examples/gensim/task20/assets/task1184" \
  "examples/gensim/task20/tasks/task1184/stock_cli/tianji-asset-relocation.yaml" <<'PY'
from hashlib import file_digest
from pathlib import Path
import shutil
import sys

import yaml

asset, recipe = map(Path, sys.argv[1:])

def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()

for item in yaml.safe_load(recipe.read_text())["assets"]:
    source = asset / item["archive_source"]
    target = asset / item["copy"]
    if sha256(source) != item["sha256"]:
        raise ValueError(f"Archive content differs: {source}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    if sha256(target) != item["sha256"]:
        raise ValueError(f"Short-path content differs: {target}")
PY
```

## 从初态运行

在共享机器上，抓姿、仿真和渲染使用同一个重任务准入锁，并由各自守护进程
监控整机 `MemAvailable`；降至 2 GiB 或以下立即停止自己的进程树。
不并跑未验证有余量的重任务。下面从仓库根目录运行，
每个构型使用不同数据根、日志和结果目录。按 Franka、UR10、Tianji 顺序运行。

```bash
(
  set -eu
  robot=franka  # 或 ur10 / tianji
  task_dir="examples/gensim/task20/tasks/task1184"
  config="$task_dir/task.$robot.stock-cli.yaml"
  root="$(mktemp -d /tmp/task1184.XXXXXX)"
  export EMBODICHAIN_DATA_ROOT="$root/data"

  python examples/gensim/task20/prepare_stock_cli.py 1184 --robot "$robot"
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/raw"

  python - "$robot" "$task_dir/stock_cli/label-subsets.yaml" "$root/raw" "$root/labels" <<'PY'
from hashlib import sha256
from pathlib import Path
import shutil
import sys

import torch
import yaml

robot, recipe, raw, labels = sys.argv[1:]
raw, labels = Path(raw), Path(labels)
labels.mkdir()
for name, item in yaml.safe_load(Path(recipe).read_text())[robot].items():
    poses = torch.load(raw / name, map_location="cpu", weights_only=True)["grasp_pose"]
    if len(poses) != item["source_pose_count"]:
        raise ValueError(f"Grasp label count changed for {name}")
    kept = poses[item["indices"]] if "indices" in item else poses
    actual = sha256(kept.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    if actual != item["selected_float32_sha256"]:
        raise ValueError(f"Selected grasp poses changed for {name}")
    with (labels / name).open("xb") as output:
        if "indices" in item:
            torch.save({"grasp_pose": kept.contiguous()}, output)
        else:
            with (raw / name).open("rb") as source:
                shutil.copyfileobj(source, output)
PY

  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
    --device cpu --headless --renderer no-render --disable_sensor \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$root/native" \
    --debug-mode --filter-dataset-saving
)
```

标签配方只选择标准 CLI 本次已经验证的抓姿，不修改原姿态。若抓姿候选
数量或 SHA-256 不符，先核查归档和运行时，不要换行号硬凑。验收请独立
检查完整流程、实际旋钮角度、实际按键行程及支撑观测，而不只是退出码。
视频单独从本次保存的原生状态渲染，不再物理步进或调整播放速度。
