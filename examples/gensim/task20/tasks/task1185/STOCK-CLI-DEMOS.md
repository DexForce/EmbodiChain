# Task1185 主库演示复跑

新增三套 opt-in 演示 YAML，不替换原严格入口。三套从旧布局初态
真实拉出烤盘、取碗入托盘、把纸杯放在碗旁，再将空烤盘推回。
Franka 和 UR10 的杯底在桌面，Tianji 的杯底在原托盘中；各自保留
原来的物体、落点参考和支撑监控。Tianji 只启用原生把手与指垫
接触采样，不启用相机或失败录制；执行时不要使用 --disable_sensor。
最终两件分别获得独立 3 秒
原生支撑，演示通过不声明满足原同时支撑的严格窗口。

核验使用当轮原速完整录像、真实架体关节、碗杯区域和原生支撑；
不会仅凭一个 CLI 退出码判断通过。抓姿配方只筛选当轮标准 CLI
物理验证过的原矩阵，不修改姿态。现有资产、运行时、严格结果均未修改。

| 构型 | 历史原速演示时长 | 旧包参考 |
| --- | ---: | ---: |
| franka | 82.60 秒 | 62.28 秒 |
| ur10 | 68.76 秒 | 52.68 秒 |
| tianji | 74.80 秒 | 60.40 秒 |

## Franka 双环境复检

Franka 调整了取杯方向、杯子经过桌面上方时的朝向和放杯后的回撤高度，避免归位时撞动碗。
[两端](../../README.md#paired-reset-checks)均执行 22 段（81.08 s），碗、杯分别通过 3 s 支撑检查。

## 前一轮 Tianji 配置复检

该轮调整右手接近把手的角度和直拉路点，夹持量不变。本机两次从初态复跑后，
断网 Docker 复检完成 23 段（74.72 s）。滑轨打开至 -0.21335 m，归位至 -0.00613 m，
均在原区间内并通过 0.5 s 稳定检查。碗、杯终态分别稳定支撑 3.0 s。上表为调整前的录像数据。

## 暂存旧归档

按[归档清单](../../sources.yaml)和[暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)
校验并展开 Task1185 归档，保留其中的碰撞网格和 USD 依赖。实跑使用
DexSim 0.7.0rc1、Newton 1.8.0、默认物理后端和种子 0。

Tianji：在较短的独立工作树（如 `/tmp/t20.XXXXXX/repo`）使用以下步骤。
长绝对路径已实测触发 DexSim 256 字节格式缓冲区断言；这里只从已展开的
旧归档复制完全相同的原字节，保留依赖内部相对路径，不删除或替换旧文件。
Franka 和 UR10 不用此步骤。

```bash
python - \
  "examples/gensim/task20/assets/task1185" \
  "examples/gensim/task20/tasks/task1185/stock_cli/tianji-asset-relocation.yaml" <<'PY'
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
  task_dir="examples/gensim/task20/tasks/task1185"
  config="$task_dir/task.$robot.stock-cli.yaml"
  root="$(mktemp -d /tmp/task1185.XXXXXX)"
  export EMBODICHAIN_DATA_ROOT="$root/data"
  sensor_flags=(--disable_sensor)
  if [ "$robot" = tianji ]; then sensor_flags=(); fi

  python examples/gensim/task20/prepare_stock_cli.py 1185 --robot "$robot"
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
    --device cpu --headless --renderer no-render "${sensor_flags[@]}" \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$root/native" \
    --debug-mode --filter-dataset-saving
)
```

若重新生成标签后数量或选中矩阵的 SHA-256 不匹配，先核查
归档和运行时。视频单独渲染本次保存的原生状态，不另做物理步进
或调整播放速度。视频、轨迹、二进制资产和抓姿缓存不在本补丁内。
