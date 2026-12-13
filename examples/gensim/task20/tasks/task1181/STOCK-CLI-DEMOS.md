# Task1181 stock CLI 演示复跑

先把纸杯放在自己的垫上，再分别由右手持瓶、持勺，左手接稳后分别放到瓶垫和勺垫。使用原场景和标准 CLI 从初态规划并执行，不使用旧轨迹作为动作输入。

| 构型 | 历史演示实跑 | 说明 |
| --- | ---: | --- |
| Franka | 74.08 s | 18 段，交接时两手分开夹持；仅用户指定的瓶子终态接触斑严格项豁免 |
| UR10 | 85.52 s | 依次完成杯、瓶交接和勺交接 |
| Tianji | 104.00 / 104.76 s | D04 同配置从初态双跑，均为 20/20 段，瓶、勺交接和三件物体的终态支撑均通过 |

Franka 的瓶子在原垫上，终态距落点约 30.8 mm；原严格支撑失败记录保留。所有已有终态、接触或完整任务的证据声明保持实际演示配置的原值，未将视频演示通过等同于严格资格。

## 双环境复检

[固定输入复检](../../README.md#paired-reset-checks)保留杯、瓶、勺的动作顺序和原验收条件。

| 构型 | 执行段数 | Conda | Docker | 本轮调整 |
| --- | ---: | ---: | ---: | --- |
| Franka | 18 | 73.64 s | 73.64 s | 调整抓取方向和接近距离，抬高勺子到达勺垫前的对准点 |
| UR10 | 16 | 86.60 s | 86.60 s | 调整瓶、勺共用的抓取接近方向和候选筛选角度 |
| Tianji | 20 | 104.92 s | 104.12 s | 调整抓取偏移、接收方向筛选和瓶子释放位姿 |

Tianji 两端均完成杯、瓶、勺各自连续 3 s 的支撑检查。逐指接触记录显示，
交出方开始松手后，接收方双指对瓶、勺分别持续接触 2.36 s 和 2.64 s；
两次交接均未测到双方同时失去接触的采样帧。

## 前一轮 Tianji 配置复检

首表中的 D04 是历史演示，不是当前配置。当时的版本保留瓶子原落点，释放时偏航由 -170° 调到 -160°，
瓶垫保持物理唤醒。右手经高位路点转腕后在 (0.40, 0, 1.04) m 处递勺，左手接勺后分段转腕，
从原勺垫上方释放。选择器保留原有 Gym ID，不能依据 ID 后缀识别配置版本。

同配置本机两次实跑均为 103.08 s，断网 Docker 复检为 103.16 s，三次都完成 20 段。
杯、瓶、勺分别通过连续 3.0 s 支撑检查。逐指接触记录独立确认了两次交接：
Docker 中接收方双指接触且交出方仍有接触的时间，瓶为 0.92 s、勺为 0.52 s；
交出方开始松手后，接收方双指分别持续接触 2.40 s 和 2.64 s。

场景归档、碰撞网格、抓姿标签和验收合同均不变。肩部运动链的四个关节坐标原点仍按 `stock_cli/tianji/urdf-origins.yaml` 从固定归档重建；准备步骤会校验输入和输出 SHA-256。前一轮未修改 Franka 与 UR10。

## 复跑

按[归档清单](../../sources.yaml)和[暂存说明](../../README.md#stage-assets-and-inspect-a-deployment)下载、校验、解包 Task1181 的固定归档。保留原碰撞网格和 USD 依赖，使用兼容的 EmbodiChain 运行时 `c7a128a92ae537359501c94ae0d6e873864b0ac0`、DexSim 0.7.0rc1、seed 0 及 25 Hz，运行时无渲染。

下面的标签清单来自历史实跑，本轮复检沿用了相同的冻结标签。准备同一缓存键的标准标签，再按清单进行原始姿态子集选择和 SHA-256 核对；不可更改姿态值、重命名其他标签键或使用不相符的缓存。如果重生成的采样不相符，需另行验证，不能冒充原演示输入。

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
  diagnostics=()
  if [ "$robot" = tianji ]; then diagnostics=(--dataset-dir "$root/diagnostics"); fi
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
    --device cpu --headless --renderer no-render --max_episodes 1 \
    --record_trajectory --trajectory_save_dir "$root/native" --debug-mode "${diagnostics[@]}"
)
```

Tianji 保留传感器和数据集记录，用本次 `diagnostics` 下的逐指接触数据核对交接，不以夹爪指令替代接触。
重任务使用独立数据目录和整机 RAM 监控，串行执行。对照原复跑时保留当时核验的碰撞网格缓存。新结果按相同标准单独验收。
