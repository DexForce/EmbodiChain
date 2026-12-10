# Task1183 主库演示复跑

本目录新增三套独立的演示入口。保留原严格验收入口和旧归档布局，
不使用旧脚本、旧轨迹或替代运行时。三路都从初态放好白碗和木勺，
真实转动定时器旋钮、完整按下并松开一次启动键，最后对两件物体
分别收到 3 秒的原生垫面支撑。演示通过并不替代原严格整题验收。

| 构型 | 原生段数 | 旋钮推进 | 启动键 |
| --- | ---: | ---: | --- |
| Franka | 16/16 | 约 0.660 rad | 3.065 mm，全行程一次并回弹 |
| UR10 | 16/16 | 约 0.653 rad | 3.065 mm，全行程一次并回弹 |
| Tianji | 16/16 | 约 0.517 rad | 3.065 mm，全行程一次并回弹 |

各构型的指尖、旋钮和按键路点独立标定。Tianji 的木勺采用从本构型
实测载荷状态得到的物体局部抓点，白碗仍使用该构型新生成的标签。
Tianji 演示松爪时白碗、木勺距落稳高度分别约 13.1 和 13.4 mm；
UR10/Tianji 只在各自的演示入口校准松爪距离代理，不取消连续样本、
手已松开或原生支撑的检查。旋钮在松手后能够自然回稳。

## 暂存旧归档

按[归档清单](../../sources.yaml)和[暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)
校验并展开 Task1183 归档，保留其中的碰撞网格和 USD 依赖。实跑使用
DexSim 0.7.0rc1、Newton 1.8.0、默认物理后端和种子 0。

Tianji：在较短的独立工作树（如 `/tmp/t20.XXXXXX/repo`）使用以下步骤。
长绝对路径已实测触发 DexSim 256 字节格式缓冲区断言；这里只从已展开的
旧归档复制完全相同的原字节，保留依赖内部相对路径，不删除或替换旧文件。
Franka 和 UR10 不用此步骤。

```bash
python - \
  "examples/gensim/task20/assets/task1183" \
  "examples/gensim/task20/tasks/task1183/stock_cli/tianji-asset-relocation.yaml" <<'PY'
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
  task_dir="examples/gensim/task20/tasks/task1183"
  config="$task_dir/task.$robot.stock-cli.yaml"
  root="$(mktemp -d /tmp/task1183.XXXXXX)"
  export EMBODICHAIN_DATA_ROOT="$root/data"

  python examples/gensim/task20/prepare_stock_cli.py 1183 --robot "$robot"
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
