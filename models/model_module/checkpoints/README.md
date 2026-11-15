# 检查点复现

从赛事「训练起点」下载 README 列出的三份 ZIP。每包根目录的 `checkpoint.npz` 是该包发布的 V1 起点。逐数组检查显示，重训与发布检查点的元数据相同，数组元素最大绝对差分别为 A `1.39e-16`、B `1.42e-15`、C `5.68e-15`。公开验证指标在 `1e-10` 容差内一致，重训文件的 SHA-256 不同。此次续训以发布检查点的原始文件为起点。

运行主 README 中的验收命令，生成以下文件。

| 路径相对于本地输出目录 | 内容 |
| --- | --- |
| `packages/{A,B,C}/checkpoint.npz` | ZIP 解包后提供的 V1 |
| `reproduced/{A,B,C}/checkpoint.npz` | 原包代码重训的 V1 |
| `attempts/<task>/attempt-XX/checkpoint.npz` | 每轮续训候选 |

验证父子关系时，比较候选 `result.json` 中的 `base_checkpoint_sha256` 与父文件的实际摘要，同时检查 `final_steps > initial_steps`。续训候选采用原生 NPZ，可以继续用原包或本模块加载。
