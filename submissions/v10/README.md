# 智训引擎 v10 最终候选 · 供 Muse 复审

本包执行了 v9 改动清单。原 v9 未被覆盖。**因三项 P0 候选未通过全部门槛，最终保留 v9 全部训练逻辑，仅新增规划失败明细与材料。** 训练配方、排名、模型选取底线、预测入口、官方父检查点契约、默认 Dockerfile 均保持原样。镜像仅 contest_submission.py 的日志字段变化，28 个应用文件已与导出镜像核对。

## 交付

- app/、Dockerfile、sdk/：最终候选源文件及 SDK。默认 Dockerfile 沿用已验证的 v5 依赖层，不切换独立构建路径。
- evidence/replay-A、B、C.json：最终镜像三任务真实 CLI 离线回放（模拟模型回复），每项十轮。
- evidence/stress-1/2-*.json：两套公开数据变化场景，每个任务两种策略的逐轮指标；v9 名称表示训练策略不变的 v10。
- evidence/new-old-summary.json：30 轮固定回放及两组 stress 的新旧验证一致性。
- evidence/calibration/、calibration-summary.json：A 三种强制首轮、A 增强限额、C 0.02/0.05/0.10 完整回放与对照。
- evidence/B-round-comparison.csv：10 轮配方、父/候选/选中 RMSE、是否采用、规划失败次数。
- evidence/image-source-manifest.json：镜像 SHA-256 和应用文件摘要。
- tests/：实际 CLI 回放脚本，新增不同 finish_reason 的注入验证；FORCE_A_FIRST 仅在测试宿主中使用。
- calibration-variants/：仅用于实验，未进入最终镜像。
- export_swanlab.py、swanlog-complete/：五个离线实验的导出记录（SwanLab 0.10.5）。五组已成功同步到 https://swanlab.cn/@jingshui-ycq/zhixun-engine ，逐条回执链接见 evidence/swanlab-sync-status.json。
- 技术报告 8 页、77 秒字幕演示（1080p 放大版，无配音）。

## 验收结果

A 的三个救援首轮乙醛 F1 都为 0，最终保留原排名。限额后固定 F1 0.730057，但场景 2 平均相对提升下降 14.53%→8.27%，最差 1.75%→0.85%，回退。C 门槛 0.05/0.10 的 RMSE 均为 51.322661，仍弱于 v8 的 51.277082，log_tail 比 v9 11.882874 恶化至 11.904163，最差组也退步；保留 0.02。最终三任务固定指标和两组变化场景的逐轮主指标与 v9 完全一致；B 7 次采用，最终 RMSE 638.201645 分钟。
真实云端模型规划和资源效率尚须由平台正式报告确认；本地对照不等于官方分数。

## 本地复现

在存在已有 zhixun-harness:v5 依赖层和 Python 3.12 基础镜像的 Docker 环境用默认 Dockerfile 构建：

    docker build --platform linux/amd64 -t zhixun-harness:v10-final .
    docker run --rm --network none zhixun-harness:v10-final describe

将官方开发包合法放置在 BASELINE_ROOT 下，保留三个原始目录及 checkpoint.npz、public/train.jsonl、public/validation.jsonl。断网执行：

    docker run --rm --network none --tmpfs /previous:rw,mode=1777 -e PYTHONPATH=/app -v "<审查包>/tests:/tests:ro" -v "<BASELINE_ROOT>:/packs:ro" --entrypoint python3 zhixun-harness:v10-final /tests/replay.py A /app /packs

分别换 B、C。可设置 REPLAY_RESULTS=/results 并挂载可写结果目录输出证据。A 首轮强制实验可在测试命令追加 -e FORCE_A_FIRST=a_balanced/a_focus/a_head（一次填写一个）；回放尾部或增强限额只在独立测试容器只读挂载 calibration-variants 下对应 optimization.py，千万不要组装入最终镜像。
运行变化场景时设置 BASELINE_ROOT 和 RESULT_DIR，再用 NumPy、SciPy 环境运行 python experiments/stress.py 1 或 2；VARIANT_DIR 可指向隔离实验目录，STRESS_TASK 可限制指定任务。

正式提交不消耗试运行。Muse 复审后，由队长选择对应镜像和材料并启动最后一次正式评测。源码已归档 https://github.com/ljr20261016/zhixun-engine/tree/main/submissions/v10 ，仓库权限仍不改变。未经正式评测结果，不估算具体分数。
