# Task1177 主库演示复跑

三份配置均从初态用主库标准 CLI 重新规划和执行：转烤箱旋钮、拉出托架，把碗放到隔热垫，再推回托架并归位。运行时代码与 EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致；Python 3.12、DexSim `0.7.0rc1`、default 物理后端、seed 0、25 Hz。没有使用旧脚本执行或将旧轨迹作为动作输入。

| 构型 | 实跑 | 松手后旋钮稳定角度 | 托架开度 | 末态距闭合零点 |
|---|---:|---:|---:|---:|
| Franka | 83.28 s | 0.657 rad | 160.66 mm | < 0.01 mm |
| UR10 | 71.32 s | 0.652 rad | 162.96 mm | 10.05 mm |
| Tianji | 105.68 s | 0.558 rad | 219.50 mm | 7.73 mm |

原速完整录像可见旋钮转动、拉托架、取碗到隔热垫、推回托架及合理终态。三种构型的托架都在原闭合容差内，碗底完整在垫内，并由本轮轨迹核对。原严格验收判据及历史结果不变，原整题严格条件仍不可用。

## 配置要点

- 旋钮使用各构型自己的 TCP 和原转角。三次各自观察到松手后自由空转，故只给旋钮轴加被动摩擦，不加马达或位置目标；各自的烤箱及碰撞网格保持原样。
- Franka：保留正常托架推回动作，末端先水平卸力 40 mm，再张手并撤离，避免挂在已闭合的托架前缘。
- UR10：保留原预抓间隙和闭合检查；在接近已推进一部分后，用带接触证据的手形完成三段直推，关闭后先张手，再沿原水平离场。
- Tianji：保留独立托架轴、开关速度和接触目标。碗保持物理唤醒，使支撑检测取得当前接触；只把放碗的进场高度抬至 100 mm。原落位、支撑阈值和持续时间不变。

## 复跑

从 [来源清单](../../sources.yaml) 取得 Task1177 归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256，并在 `examples/gensim/task20/assets/task1177` 保留原路径。Tianji 按[短路径准备步骤](../../README.md#stage-short-tianji-paths)设置 `TASK20_TASK=1177`，用 `stock_cli/tianji/short-assets.yaml` 按原哈希准备资产和机器人。保留碰撞及 USD 依赖，不向 Git 上传资产、轨迹、标签或视频。

运行前设置独立数据、标签、日志和轨迹路径，检查 RAM、GPU 和共同准入锁；运行时整机 `MemAvailable` 不大于 2 GiB，只停止本次执行的进程树。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1177/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1177
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
