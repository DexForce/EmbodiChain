# Task1179 主库演示复跑

用主库标准 CLI 从初态实际执行：碗和杯依次入同一餐盘，再将壶移至碗上方、倾斜、复正并归还原位。下表历史实跑固定 PR 工作树 `8609643263b13640b8f44fc0c92c60bbe15127fb`，运行时与 EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致；Python 3.12、DexSim `0.7.0rc1`、default 后端、seed 0、25 Hz。不执行旧脚本，不把旧轨迹作为控制输入。

| 构型 | 历史原速实跑 | 最大倾角 | 实际夹持 / 倾斜帧 | 壶归位水平偏差 |
|---|---:|---:|---:|---:|
| Franka | 63.28 s | 61.21° | 55 / 55 | 15.86 mm |
| UR10 | 57.44 s | 61.63° | 73 / 73 | 19.59 mm |
| Tianji | 63.96 s | 60.33° | 52 / 52 | 1.15 mm |

倾斜帧指壶轴倾角大于 30 度。按各自同源壶嘴和碗口几何，前两种构型在最大倾角时已对准碗口；Tianji 有 20 帧在至少 45 度倾斜时位于碗口上方，峰值投影比碗口边界多约 2.07 mm。不声称液体转移。保留原整题严格验收及结果，不把不可用的原共用支撑窗标成通过。

[双环境复检](../../README.md#paired-reset-checks)中，Tianji 将碗的目标沿托盘局部 X 轴向中心移动约 12 mm。
两端均执行 15 段，Conda 为 64.60 s，Docker 为 64.56 s。

## 配置要点

- 每个构型匹配自己的场景网格哈希和腕部局部抓姿；空手预备姿态与实际夹持分开，杯、碗用虚拟 TCP 表达各自的夹持轴，不影响实体指爪。
- Tianji 把原碗抓姿向水平闭合、碗心对齐插值 55%，抓姿抬高 6 mm；落盘用碗自己的竖轴偏航 +30 度，保持碗的竖直方向。杯的空手准备增加一个面向原抓姿的高路点（X +70 mm、Z +180 mm），避免横扫杯身。倾壶保留原生 `simulation.pour` 和原来的本构型进退路线。

## 复跑

从[来源清单](../../sources.yaml)取得 Task1179 归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256，在 `examples/gensim/task20/assets/task1179` 保留旧归档布局。Tianji 依[短路径准备步骤](../../README.md#stage-short-tianji-paths)使用 `TASK20_TASK=1179` 和 `stock_cli/tianji/short-assets.yaml`；碰撞网格和 USD 依赖不替换。

设置独立数据、日志和标签目录。仿真和渲染使用共享串行资源准入及进程树监控；整机 `MemAvailable <= 2 GiB` 时仅停止本次进程树。三构型使用已配置的固定抓姿，不运行标签生成。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1179/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1179
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
