# Task1174 主库演示复跑

历史录像的基线为 PR #1354 的 `8609643263b13640b8f44fc0c92c60bbe15127fb`，运行时代码树与主库 `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致。使用 EmbodiChain 0.3.3、DexSim 0.7.0rc1、Python 3.12、default 物理后端、seed 0 和 25 Hz。所有动作均从初态重新规划并实际执行，不读取旧轨迹做输入。

| 构型 | 历史录像对应的实跑 | 蓝键峰值 / 回弹 | 终态杯倾角 | 机器托垫最大横移 |
|---|---:|---:|---:|---:|
| Franka | 47.60 s | 3.50 / 0.00 mm | 1.65° | 52.43 mm |
| UR10 | 52.12 s | 3.50 / 0.00 mm | 0.95° | 1.62 mm |
| Tianji | 57.04 s | 3.50 / 0.00 mm | 0.58° | 0.55 mm |

左手把蓝杯放到机器垫，右手按蓝键并撤离，再取同一个杯子放进服务托盘并归位。Franka 第二次取杯后托垫侧移，但仍留在机器前方，杯未翻倒。演示不声称有实际液体流动；原整题严格条件仍不可用，不改判原验收条件和历史结果。

## 双环境复检

[固定输入复检](../../README.md#paired-reset-checks)中，Franka 将取杯闭爪插值改为 32 步，两端均为 48.16 s。
UR10 调整取杯接近距离、闭爪时序和托盘释放高度，两端均为 54.24 s。两种构型各执行 14 段。

## 前一轮 Tianji 配置复检

该轮将首次放杯的释放点沿世界 X 轴负向平移 15 mm，仍落在同一机器垫上。
本机两次从初态复跑后，断网 Docker 复检执行 15 段（57.64 s），机器垫和服务托盘上的
支撑检查分别达到 3.0 s。原整题严格判据不可用，不能把演示复现记为整题成功。

## 配置要点

- Franka：分开右腕在远处张爪及高位对准，再下探取杯。
- UR10：用自己的标准验证抓姿从机器前斜向侧抓。为保持杯体直立和正确托盘中心，保留入盘目标在托盘局部坐标系中的 -70° 偏航。按键仍走原右腕坐标系。验证点按键位移读数为 3.18 mm，逐帧关节峰值为 3.50 mm。
- Tianji：首次放杯用机器垫的竖直坐标系；保留本构型原来经托盘上空的路线。左手用原实抓选中的标签，右手用该构型自己的独立侧抓标签。
- UR10 和 Tianji 的取杯及持杯使用各自校准的右腕杯具坐标系；物理关节、夹爪几何和按键轨迹未使用另一构型的参数。

## 资产与命令

按 [来源清单](../../sources.yaml) 中 Task1174 的归档和 SHA-256 原布局解包到 `examples/gensim/task20/assets/task1174`。保留碰撞网格和 USD 相对依赖。Tianji 为规避 DexSim 的长路径断言，按[短路径准备步骤](../../README.md#stage-short-tianji-paths)设置 `TASK20_TASK=1174`。该步骤读取本题的 `stock_cli/tianji/short-assets.yaml` 和归档校验清单，只复制同字节资源，并把短路径目录链接到 `examples/gensim/task20/assets/stock_cli_inputs/task1174-tianji`。资产、标签、轨迹或视频均不包含在源码补丁中。

使用同一环境和独立数据根。抓姿生成、仿真和渲染通过两窗口共用的准入锁串行调度；整机 `MemAvailable` 不大于 2 GiB 时只停止本次进程树。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1174/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1174
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```

本补丁中的抓姿由本次验证几何固化在 YAML 中并附有本地来源回执，执行不会读取旧轨迹或依赖重命名后的标签缓存。各构型的入盘、归位及按钮回弹须从新实跑回执和对应完整录像单独复核。
