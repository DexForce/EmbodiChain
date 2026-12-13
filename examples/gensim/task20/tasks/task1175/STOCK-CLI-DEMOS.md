# Task1175 主库演示复跑

三份演示配置均从初态用主库标准 CLI 重新规划和执行：开上屉，依次放入罐和直立瓶，关同一上屉并归位。下屉不动，罐按任务要求长轴竖直、允许任一端朝上。下表历史实跑的运行时代码与 EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致；Python 3.12、DexSim `0.7.0rc1`、default 物理后端、seed 0、25 Hz。没有把旧轨迹作为动作输入。

| 构型 | 历史实跑 | 上屉开度（开屉后验证） | 最后距闭合零点 |
|---|---:|---:|---:|
| Franka | 80.24 s | 154.08 mm | < 0.01 mm |
| UR10 | 75.76 s | 166.65 mm | 3.24 mm |
| Tianji | 85.52 s | 162.38 mm | 1.70 mm |

历史录像对应上表，原整题严格条件仍不可用。

[双环境复检](../../README.md#paired-reset-checks)将 Franka、UR10、Tianji 的取物接近距离分别调整为 25、102、2 mm，
Tianji 闭爪插值改为 18 步。Franka 两端均为 80.04 s，UR10 两端均为 75.64 s，
Tianji 在 Conda 和 Docker 中分别为 84.12 s、84.28 s。开关屉和物体释放判据不变。

## 配置要点

- Franka：按该构型把手标定开关。关上后先向外卸力，再张开夹爪、撤手归位。
- UR10：保留原罐槽位横向定位与朝向，放手高度增加 30 mm，给夹爪留下张开空间；不改变瓶的落位或抽屉判据。
- Tianji：保持本构型右手开关上屉及原物品槽位。瓶具只在自己的取、运、放动作中使用 512 个均匀 IK 样本。两次摆放继续用 stock Place 验证实际释放；先短距离上升，再用空手移出上屉，其中罐保留原总上升路径。
- 三种构型的把手和物体局部抓姿均来自各自记录，逐一对照实际网格和比例。执行使用 YAML 中的局部几何，不需要旧抓姿缓存或旧轨迹。

## 复跑

从 [来源清单](../../sources.yaml) 取得 Task1175 的归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256 并原布局解包到 `examples/gensim/task20/assets/task1175`。Tianji 另按[短路径准备步骤](../../README.md#stage-short-tianji-paths)设置 `TASK20_TASK=1175`，利用本题的 `stock_cli/tianji/short-assets.yaml` 按归档完整性清单复制同字节资产。保留碰撞几何及 USD 相对依赖，不向 Git 写入资产、标签、轨迹或视频。

每个构型设置独立的可写数据根，同机资源准入及进程树监控仍应开启；整机 `MemAvailable` 不大于 2 GiB 时只停止本次执行的进程树。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1175/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1175
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
