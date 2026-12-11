# Task1178 主库演示复跑

三份配置均从初态用主库标准 CLI 重新规划和执行：把蓝杯和水瓶分别移到各自垫上，再由两只手一起抬运空托盘至收纳垫。运行时代码与 EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致；Python 3.12、DexSim `0.7.0rc1`、default 物理后端、seed 0、25 Hz。不执行旧脚本，旧轨迹不作为动作输入。

| 构型 | 历史录像对应的实跑 | 托盘最大抬升 | 水平位移 | 双手同时接触 / 离台帧 |
|---|---:|---:|---:|---:|
| Franka | 114.80 s | 63.22 mm | 360.82 mm | 141 / 143 |
| UR10 | 125.44 s | 58.47 mm | 365.95 mm | 137 / 138 |
| Tianji | 176.24 s | 62.45 mm | 355.24 mm | 125 / 125 |

离台帧指托盘比起始至少高 20 mm 的帧。完整原速录像看得到两个取放和真实双臂搬运，且三件物品的原单件支持检查在归位后通过。原共用严格支撑窗和原整题严格条件仍不可用；原严格验收判据与历史结果不改。没有把视频变速来匹配旧演示。

## Tianji 配置复检

当前配置本机两次实跑为 175.24 s、175.72 s，断网 Docker 复检执行 12 段（175.28 s）。
杯、瓶、托盘分别通过 3.0 s 支撑检查。托盘终态使用当步采集的接触，质心投影在接触斑内。
原始 episode 的 `success=false`：末段的共享支撑窗和整题严格判据仍不可用。
上表的双手接触帧数来自历史录像对应的轨迹，不是新配置的测量值。

## 配置要点

- Franka：按本构型两套局部抓姿取杯和瓶；70 mm 抬升越过托盘边缘，瓶就位后以 24 mm 的参考高度释放，避免过高放手造成倾倒。
- UR10：先走本构型杯上方的 260 mm 准备位，保持自己的瓶盖抓姿及抬升；仅让收纳垫保持物理唤醒，终态使用新样本判断实际托盘支撑。
- Tianji：保留杯顶抓、瓶侧抓、托盘局部双手配对、杯初始高度补偿 22 mm 和水瓶落垫偏航 25°。杯子落点不变，绕杯垫法向旋转 66°。托盘保持物理唤醒，收纳垫局部目标为 (4, 8, 16) mm，偏航 -3°、俯仰 -4°，补偿搬运时的倾角。
- 各构型用旧包在本构型验证用过的 324 采样量满足 stock 双臂各动作的预算；原速度与验收不放宽。

## 复跑

从 [来源清单](../../sources.yaml) 取得 Task1178 归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256，并在 `examples/gensim/task20/assets/task1178` 保留旧目录。Tianji 按[短路径准备步骤](../../README.md#stage-short-tianji-paths)使用 `TASK20_TASK=1178` 与 `stock_cli/tianji/short-assets.yaml`。所需 USD 依赖和碰撞网格同源保留，不向 Git 写入资产、标签、轨迹或录像。

设置独立数据、日志和标签目录。标签生成、仿真和渲染都需共享资源准入及进程树监控，整机 `MemAvailable` 不大于 2 GiB 时只停止自己的进程树。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1178/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1178
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
# Franka / UR10 为相同的盘体与夹爪接口准备标准标签；Tianji 的配置已含定标配对。
if [ "$robot" != tianji ]; then
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/labels"
fi
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
