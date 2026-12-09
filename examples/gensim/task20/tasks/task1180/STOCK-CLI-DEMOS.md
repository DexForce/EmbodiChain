# Task1180 主库演示复跑

从初态用主库标准 CLI 实际执行杯落垫、开餐具抽屉、木勺入屉、关屉和归位。固定工作树 `8609643263b13640b8f44fc0c92c60bbe15127fb`，运行时与 main `32eaf155aa91ce9e87359db6e0f0314d740e688e` 一致；Python 3.12、DexSim `0.7.0rc1`、default 后端、seed 0、25 Hz。不执行旧脚本，不把旧轨迹作为控制输入。

| 构型 | 原速实跑 | 峰值开度 | 归位后开度 | 勺距屉内最近边 |
|---|---:|---:|---:|---:|
| Franka | 83.96 s | 143.63 mm | 约 0 mm | 6.97 mm |
| UR10 | 94.24 s | 145.98 mm | 1.94 mm | 2.71 mm |
| Tianji | 86.12 s | 141.80 mm | 0.23 mm | 2.29 mm |

保留原杯垫支撑和逐段抽屉位置、勺在屉内及终态检查。以完整实跑对应的原速录像标为视频演示通过；不可用的原整题严格判据及历史结果不改。

## 配置要点

- 三个构型使用各自归档的同源杯、勺和滑轨，抽屉按原生滑动方向分段操作，柜体和把手使用保留原几何的碰撞 USD。所有空手绕行均是原生 Task Program 的配置路点。
- Franka：杯落点补偿实测平面偏差；开屉末段沿原轨多走 7 mm；开屉后空手上抬再进场。按 reset 后实测勺姿，勺抓姿加深 8 mm；关屉时先带紧凑手形向外退 40 mm，再张开手指。
- UR10：抓姿来自本构型 reset 后的勺柄截面，空手先走 140/70 mm 的对正路点。持勺横运抬高 75 mm 并保持已有夹持姿态，保留原放勺转姿。关屉后经过已校验的高位再归位。
- Tianji：按本构型 reset 观测，沿勺柄顶部以 8 度内倾夹取，保留原杯和开关滑轨参数；沿抓姿轴先到 120/38 mm 的准备点，然后使用 stock Pick 和原放勺动作。

## 复跑

从[来源清单](../../sources.yaml)取得 Task1180 归档，按[示例说明](../../README.md#stage-assets-and-inspect-a-deployment)核对 SHA-256，并在 `examples/gensim/task20/assets/task1180` 保留旧布局。Tianji 按[短路径准备步骤](../../README.md#stage-short-tianji-paths)使用 `TASK20_TASK=1180` 与 `stock_cli/tianji/short-assets.yaml`。所需 USD 依赖及碰撞网格同源保留；仓库补丁不含资产、标签、轨迹或录像。

保留下载的 `input.tar.zst` 并完成 Tianji 短路径准备。下方准备命令校验归档，将归档中的场景与机器人底稿加上 `inputs.yaml` 的本题差异，写入被 Git 忽略的输入目录。三份入口仍由标准 CLI 直接加载。

对照之前的实跑时，同时保留当时核对过的碰撞网格缓存。Franka 在空缓存重建后曾停在杯垫接触支撑检查；使用原通过回执中校验过的碰撞输入后，从初态复跑完整 31 段。不放宽原支撑或终态门槛。

为每个构型设置独立数据、日志和标签目录；仿真和录像使用两个窗口的共享资源准入锁和进程树监控。整机 `MemAvailable <= 2 GiB` 时仅停止本次进程树。三构型已配置固定抓姿，不需生成新标签。

```bash
robot=franka  # 或 ur10 / tianji
config="examples/gensim/task20/tasks/task1180/task.${robot}.stock-cli.yaml"
root="$(mktemp -d)"
export EMBODICHAIN_DATA_ROOT="$root/data"
mkdir -p "$root/labels"
python examples/gensim/task20/prepare_stock_cli.py 1180
python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$config" --strict-contracts
python -m embodichain.lab.scripts.run_task \
  --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
  --device cpu --headless --renderer no-render --max_episodes 1 \
  --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
```
