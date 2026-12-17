# DexTrove 桌面可抓取候选集

[固定目录配置](configs/dextrove/catalog.json)保存了采集时的完整标签字典、所有可见物体的 UUID、名称和原始标签关联。选入抓取候选集的物体还带有唯一的 `category`、包围盒尺寸和筛选依据。分析类别最多 50 个，按物体整体的用途和形态命名。每个类别的含义可在配置的 `categories` 字段查询。

当前快照保留 4,358 条原始记录，沿用原来的类别标注。从 1,115 个候选中去掉初始 Z 向尺寸不超过 6 cm 的 492 件物体和 5 件薄柄勺具，保留 40 类、618 件候选。下载清单不以 USD 物理变体、原生碰撞体数量或近似静置仿真结果作为淘汰条件。实际评测按求解器测得的静置姿态复核表面最高点，只有高于桌面 6 cm 的组合才计分。

### 下载固定版本

在可访问 DexTrove API 的 Linux 机器上，从仓库根目录运行。下载依赖 `requests`、`urllib3` 和 OpenUSD 的 `pxr`。普通下载直接读取仓库配置，云端和本地用户均可在没有 Codex CLI 的环境运行。

```bash
conda activate py312
export DEXTROVE_API_ROOT='https://your-dextrove-host/v1'
python scripts/tools/prepare_dextrove_subset.py --output-dir outputs/dextrove_subset
```

用 `--download-limit 1` 可先下载一件；在同一目录去掉数量限制继续运行即可。新下载的源包保存在 `objects/<UUID>/`，会校验服务端给出的大小和 SHA-256。每个候选在 `categories/<category>/<UUID>/<UUID>.usda` 有且仅有一个分类入口。用旧版输出目录运行时会复用 `assets/<原标签>/<UUID>/` 中已有的源包，原先引用这些路径的配置仍可使用。

已有旧版数据时，请先完整执行一次上述准备命令。成功后工具会移除已淘汰候选的分类软链接，保留下载的源文件。直接运行 benchmark 会读取磁盘上的旧分类入口。

分析类别分布只需读取 JSON。以下命令可以在离线机器上运行：

```bash
jq -r '.assets[] | select(has("category")) | .category' \
  scripts/tools/configs/dextrove/catalog.json | sort | uniq -c | sort -nr
```

使用七款夹具评测已下载的全部候选物体时，把下载命令的 `--output-dir` 传给 `--dextrove-root`：

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --dextrove-root outputs/dextrove_subset --headless --resume \
  --workers 4 --num-envs 256 --candidate-limit 256 \
  --output outputs/benchmarks/grasp-dextrove-dexuni-256
```

命令逐个检查 `categories/` 中的 UUID，默认使用 Newton 的 DexUni 求解器。预检在输出目录的 `dextrove_visual/` 下生成引用原始 USD 的覆盖层，将相连部件固定在资产初始姿态，按一个动态刚体导入。缺少 Newton 变体也可参与。互不相连的多刚体和无法读取视觉网格的物体会记录排除原因。

worker 使用整个物体的可见网格做 VisACD 分解。若返回超过 16 个分块，会按空间邻近关系分组并重建凸包，最终每件物体最多使用 16 个碰撞凸包。示例使用 4 个 worker，每个物体与夹具配对最多验证 256 个候选姿态，候选不足时按实际数量验证。每个 arena 验证一个姿态。

续跑之前的 PhysX 结果时，指定 `--physics default`，沿用原输出目录和缓冲配置，例如 `--physx-found-lost-pairs-capacity 262144`。更多并行参数与续跑规则见 [grasp benchmark 说明](../../extensions/src/embodichain/extensions/benchmarks/grasp_pose_generator/README.md)。

结果目录中的 `dextrove_inventory.json` 列出每个物体的类别、是否纳入评测以及排除原因。追加 `--preflight-only` 可以只生成清单并查看预计的组合数。更新数据集后可用新的结果目录保留两次报告。

已有 JSONL 清单可通过 `--shortlist 文件` 重放。每行指定 `asset_id`，工具可从固定配置查出已有 UUID 的类别。自定义行也可以直接给出 `category`。使用另一份已生成的目录配置时，加上 `--catalog 路径`。

### 数据更新时重新分类

实时刷新会先剔除缺少高度或初始 Z 向尺寸不超过 6 cm 的物体，再由 Codex 判断桌面用途与夹指可接近性。仅因无法确认是否倾倒而存疑的候选留到正式仿真判断。复用旧快照时也会检查候选清单的初始高度。刷新过程不执行动力学仿真。

维护者使用已登录的 Codex CLI 运行 `--refresh`。默认模型为 `gpt-6.2-astra`。此命令获取最新可见资产、标签和尺寸，从有标签物体中筛选普通桌面上可能被平行夹爪搬取的对象，然后为每个入选 UUID 指定一个分析类别。分类时会读取已有模型的 USD 元数据，将源名称和源类别分别保存为 `usd_name`、`usd_category`。这能帮助识别目录中只有编号的物体。没有本地模型时，分类使用原始名称、标签和尺寸。普通下载用户可直接复用生成的配置。

```bash
python scripts/tools/prepare_dextrove_subset.py --refresh \
  --output-dir outputs/dextrove_refresh

python scripts/tools/prepare_dextrove_subset.py \
  --catalog outputs/dextrove_refresh/catalog.json --output-dir outputs/dextrove_subset
```

刷新默认把新配置写到 `<output-dir>/catalog.json`，并在该目录保存原始采集结果。确认分类后，可将该 JSON 更新到 `scripts/tools/configs/dextrove/catalog.json` 随代码发布。如果已有一轮完整采集，只想重新划分类别，可用下列命令直接复用其标签关联与候选清单：

```bash
python scripts/tools/prepare_dextrove_subset.py --refresh \
  --snapshot-dir outputs/previous_dextrove_snapshot \
  --output-dir outputs/dextrove_reclassified
```
