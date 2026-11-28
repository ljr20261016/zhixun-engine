# 企业赛正式客观 26.167 / 35

本目录归档共同电子对提交的「AC候选4·跨漂移」。平台运行编号为 `c5856e88befb4b79a3966fc91c278569`，模型为 `Qwen/Qwen3.8-27B`，Harness SDK 为 1.0.2。正式客观成绩取自提交人提供的平台报告。

| 评分项 | 分数 |
| --- | ---: |
| 漂移流综合性能 | 11.268 / 15 |
| 最差阶段表现 | 0.932 / 5 |
| 恢复速度 | 3.968 / 5 |
| 稳定性与抗遗忘 | 5.000 / 5 |
| 资源效率 | 5.000 / 5 |
| 客观总分 | 26.167 / 35 |

隐藏集结果为 A Macro F1 **0.889088**、B RMSE **243.839073 分钟**、C RMSE **53.290268 循环**。三项均完成 10 轮，合计使用 137,566 Token。C 的正式最差阶段指标为 −0.047794。第 9、10 轮记录显示当轮训练的两个候选都由于公开 RMSE 略升而未提交，具体正式最差阶段对应轮次待核对。

- [正式成绩原始报告](evidence/official-evaluation.txt)
- [C 第 9、10 轮实验记录](evidence/official-C-rounds-9-10.txt)
- [跨漂移方法、测试和逐项对照](validation.md)
- [镜像与来源校验清单](image/manifest.json)
- [相对 AC候选3 的源码改动](from-AC3.patch)
- [团队实验记录项目](https://swanlab.cn/@jingshui-ycq/zhixun-engine)

## 恢复正式镜像

仓库内包含完整应用源码、镜像内 Harness Python SDK 源码、镜像的全部追加层和最终元数据。基础层来自队伍已留存的 `共同电子对-Harness-v10最终候选-linux-amd64.tar`。用 Python 3.11 或更新版本执行以下命令。脚本先检查基础 TAR 和增量文件的摘要，再以原始顺序重建镜像并检查最终 SHA-256。

```powershell
python image/restore.py "<校赛冻结 v10 镜像 TAR>" "AC候选4-跨漂移-linux-amd64.tar"
docker load -i "AC候选4-跨漂移-linux-amd64.tar"
docker run --rm --network none --platform linux/amd64 zhixun-harness:enterprise-drift-4 describe
```

恢复后 TAR 的大小为 112,619,520 字节，SHA-256 为 `90c18e2be32a81b88c96f4b57cbf58c387bfbb445a2310f139e39eb9e88ec67d`。本地已从校赛 v10 逐字节重建并核对。归档中的 `app/` 和 `sdk/` 用于阅读、审查和本地复核。

## 复验材料

`evidence/A-archive.json`、`B-archive.json`、`C-archive.json` 是最终镜像实际解包后的 SDK 本地回放。对应测试脚本位于 `tests/`。比赛官方开发包由平台或队伍已有副本取得，SDK 宿主调用由本地实验替身模拟。

轴承可用镜像和平台的公开开发包单独重放：

```powershell
python tests/bearing_harness_replay.py "AC候选4-跨漂移-linux-amd64.tar" "<cpu-b-rul-20261110-v1.zip>" bearing-local.json --strict-sdk
```

A、C 的离线脚本沿用开发目录布局。从最终镜像提取的 `app` 与 `sdk` 作为脚本的 `lab` 参数。在工作目录的 `experiments/.bearing-lab/a` 和 `experiments/.bearing-lab/c` 分别放置平台公开包的 `checkpoint.npz`、`public/train.jsonl`、`public/validation.jsonl`。用户 Downloads 下的 UCI 气体和 C-MAPSS ZIP 用于离线外部对照。模型运行时预测只读取平台提供的样本特征和当轮允许的数据。

```powershell
python tests/ac_replay.py "<解包目录>" A gas-local.json --progressive --alternate --budget 256 --seed 318
python tests/ac_replay.py "<解包目录>" C engine-local.json --alternate --engine-shifts reverse
```
