# Task1176 主库演示复跑

三份配置均从初态用主库标准 CLI 重新规划并执行：开储物屉，依次放入木块和魔方，关屉，按一次确认键并归位。下表历史实跑的运行时代码与 EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致，Python 3.12、DexSim `0.7.0rc1`、default 物理后端、seed 0、25 Hz。没有用旧脚本运行或用旧轨迹当动作输入。

| 构型 | 历史实跑 | 开屉后开度 | 终态距闭合零点 | 按钮下压极值 |
|---|---:|---:|---:|---:|
| Franka | 113.68 s | 188.42 mm | < 0.01 mm | 8.00 mm |
| UR10 | 110.12 s | 196.00 mm | 0.16 mm | 8.00 mm |
| Tianji | 107.00 s | 131.61 mm | 5.17 mm | 8.00 mm |

三种构型的原速完整录像均可见两件物品依次入屉、完成关屉、确认键单次接触和回弹；位置由对应的历史轨迹核对。演示不改变原严格验收判据或历史结果，不宣称通过仍不可用的原整题严格验收。

[双环境复检](../../README.md#paired-reset-checks)中，Franka 调整取物接近距离、闭爪时序和释放后的等待步数。
两端均执行 34 段，仿真时长均为 114.68 s，未修改开关屉及按键判据。

## 配置要点

- Franka：用本构型自己的把手和物体抓姿，受载开屉分段，左臂先明确退到柜外再空手归位。保持原闭合和确认键检查；只放宽演示配置的记录步数上限以留出完整动作时间。
- UR10：用本构型自己的把手、夹爪和开关姿态。魔方放手位在同一屉内升高 24 mm、向屉口移 20 mm，避免指节开爪时刮后壁。
- Tianji：保持左手开屉、右手关屉、右手按独立桌面按钮。仅给左手开屉加一个按原滑轨几何新解的预抓臂姿，启用专用的连续种子采样限制；开屉及关屉各四段，目标和验收区间保持不变。

## 复跑

从 [来源清单](../../sources.yaml) 取得 Task1176 的归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256 并保留旧路径到 `examples/gensim/task20/assets/task1176`。Tianji 另按[短路径准备步骤](../../README.md#stage-short-tianji-paths)设置 `TASK20_TASK=1176`，利用 `stock_cli/tianji/short-assets.yaml` 将确切资产按归档完整性清单复制至短路径。保持 USD 相对依赖和碰撞几何，不向 Git 写入资产、标签、轨迹或视频。

使用独立的可写数据根、日志、标签与记录路径。运行前检查整机内存、GPU 和共同准入锁；运行时整机 `MemAvailable` 不大于 2 GiB 时只停止本次执行的进程树。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1176/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1176
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
