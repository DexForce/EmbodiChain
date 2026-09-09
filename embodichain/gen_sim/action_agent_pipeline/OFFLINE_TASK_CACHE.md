# 历史任务解析缓存

固定 Interact 任务先读取任务路由和语义解析缓存，然后用当前场景几何和所选机器人生成配置及动作图。缓存命中可省去这两个阶段的 LLM API 调用；网格处理、动作图构建和仿真仍在本地执行。

## 从历史任务库导入

在 EmbodiChain 仓库根目录运行：

```bash
python -m embodichain.gen_sim.action_agent_pipeline.cli.migrate_offline_task_cache \
  --library gym_project/action_agent_pipeline/offline_task_library \
  --output-dir gym_project/action_agent_pipeline/offline_task_cache_migration
```

`--output-dir` 必须是新目录或空目录。默认正式缓存目录是 `~/.cache/embodichain/task_specs`，可通过 `--cache-dir` 指定。迁移过程不调用 LLM API。

迁移检查历史日志、动作图和当前场景的摘要，从生成摘要恢复任务意图，并把历史运行对象名称转换成当前源场景的对象名称。历史坐标、抓取偏移和机器人配置不导入。随后按 Gradio CLI 相同的场景对齐规则，为 UR5、UR10、Franka 分别生成中英文任务配置，验证机器人控制部件、逻辑臂映射和动作图编译。

一个任务的所有组合通过后才发布缓存。替换前的条目保存在输出目录的 `cache_backup/`。发布后再用正式缓存生成一遍，禁止 API 回退；此轮失败会回滚该任务的条目。`REPORT.md` 和 `report.json` 保存逐任务、机器人和语言的验证结果，后者包含恢复的语义、历史来源、缓存键及生成文件路径。该验证不运行仿真，不证明抓取或任务执行一定成功。

## 使用范围

- `EMBODICHAIN_TASK_SPEC_CACHE=on`：默认读写缓存；`off` 禁用；`refresh` 重新请求并更新。
- `EMBODICHAIN_TASK_SPEC_CACHE_DIR`：运行时缓存目录；应与导入目录一致。
- 缓存键包含任务描述、源场景配置及网格内容、解析器版本、有效模型和 API 地址。修改这些内容需要重新导入或生成。中英文分别建缓存，任意改写的描述不保证命中。
- 在源场景不变时，切换机器人不改变解析缓存键。三种机器人共用语义响应，各自生成适用的配置与动作图。
- 当前 20 个预置任务、中英双语、每项两个解析阶段需要 80 个缓存条目，可用于 20 × 3 × 2 个任务／机器人／语言组合。

Python 调用 `generate_action_agent_config_from_project` 时，`task_spec_responses` 可提供按阶段索引的离线响应，仍经过现有解析与配置校验。传入空字典可检查仅靠缓存是否能生成：缺少条目立即报错。`task_spec_provenance` 用于记录新缓存的来源，不影响缓存键。
