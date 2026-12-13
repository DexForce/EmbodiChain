# Task1182 stock CLI 演示复跑

三个可选配置从旧布局的初态完成同一流程：拿起量杯，对准白碗做倾倒动作，放回量杯；
再把白碗放入托盘，最后重抓量杯并放到灰垫。量杯为空，不宣称液体转移。

| 构型 | 完成分段 | 历史原生执行 | 原速视频 | 主要调参 |
| --- | ---: | ---: | ---: | --- |
| Franka | 12/12 | 64.32 s | 64.36 s | 白碗与量杯抓姿子集；移开闲置左臂的停靠位 |
| UR10 | 9/9 | 55.76 s | 55.80 s | 针对 UR10 标定抓姿方向；使用标准倾倒动作 |
| Tianji | 14/14 | 68.72 s | 68.76 s | 杯沿接触姿态、白碗抓姿子集、贴近托盘和灰垫才松爪 |

上表历史实跑使用的 EmbodiChain 运行时为
`32eaf155aa91ce9e87359db6e0f0314d740e688e`、DexSim `0.7.0rc1`、
`default` 物理后端，种子为 0，控制频率为 25 Hz。回放或渲染不参与原生执行。
最终白碗和量杯在各自目标面分别满足 3 秒原生支撑。三个演示配置只把未实现的
`shared_native_support_window` 和 `original_full_task_native_acceptance`
两个汇总项改为非必选提示；原入口和历史资格不变。

## 双环境复检

[固定输入复检](../../README.md#paired-reset-checks)中，Franka 调整取物接近距离、闭爪时序和对齐方向，
两端均执行 12 段（64.44 s）。Tianji 在杯沿上方增加下降路点，调整接近距离和白碗抓取方向；
两端均执行 14 段，Conda 为 70.68 s，Docker 为 70.80 s。

## 前一轮 Tianji 配置复检

前一轮在量杯回正、返桌前将末端路点的量杯偏航调整 12°，落点和抓姿不变。
本机两次从初态复跑后，断网 Docker 复检完成 14 段（69.16 s），量杯成功重抓。
量杯返桌、落垫及白碗入托盘的支撑检查分别达到 3.0 s。上表视频为调整前的演示。

## 从仓库根目录运行

根据 [归档清单](../../sources.yaml) 和 [暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)，
将已校验的 Task1182 归档展开到 `examples/gensim/task20/assets/task1182`。
保留内部相对路径、碰撞网格和 USD 依赖。Tianji 的挂载 URDF 应在较短的仓库路径下
运行，例如 `/tmp/t20.XXXXXX/repo`；不要重命名或替换其物理模型。

本例生成新的抓姿标签之后才运行仿真。两次重任务应串行运行；在共享机器上，
使用本窗口的资源监控和共用准入锁，不接管其他窗口的作业。标签子集只保留
标准 CLI 已物理验证的原始姿态，不修改姿态矩阵或伪造缓存签名。

```bash
(
  set -eu
  robot=franka  # 或 ur10 / tianji
  task_dir="examples/gensim/task20/tasks/task1182"
  config="$task_dir/task.$robot.stock-cli.yaml"
  root="$(mktemp -d /tmp/task1182.XXXXXX)"
  export EMBODICHAIN_DATA_ROOT="$root/data"

  python examples/gensim/task20/prepare_stock_cli.py 1182 --robot "$robot"
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/raw"

  labels="$root/raw"
  if [ "$robot" != ur10 ]; then
    labels="$root/labels"
    python - "$robot" "$task_dir/stock_cli/label-subsets.yaml" "$root/raw" "$labels" <<'PY'
import hashlib
from pathlib import Path
import sys

import torch
import yaml

robot, recipe_path, raw_dir, labels_dir = sys.argv[1:]
recipe = yaml.safe_load(Path(recipe_path).read_text())[robot]
raw, labels = Path(raw_dir), Path(labels_dir)
labels.mkdir()
for name, item in recipe.items():
    poses = torch.load(raw / name, map_location="cpu", weights_only=True)["grasp_pose"]
    if len(poses) != item["source_pose_count"]:
        raise ValueError(f"Grasp label count changed for {name}")
    selected = poses[item["indices"]].contiguous()
    digest = hashlib.sha256(selected.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    if digest != item["selected_float32_sha256"]:
        raise ValueError(f"Selected grasp poses changed for {name}")
    with (labels / name).open("xb") as output:
        torch.save({"grasp_pose": selected}, output)
PY
  fi

  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$labels" --seed 0 \
    --device cpu --headless --renderer no-render --disable_sensor \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$root/native" \
    --debug-mode --filter-dataset-saving
)
```

应核对记录中的分段结算和三个支撑阶段，不仅看进程退出码。
Tianji 的原生运行使用 `no-render`；已观察到 FastRT 从复位执行时部分物体未在
桌面站稳。单独从本次保存的状态渲染录像，不再进行物理步进。
