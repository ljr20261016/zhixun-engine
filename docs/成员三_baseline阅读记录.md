# 成员三：baseline 阅读与实测记录

阅读日期：2026-11-11。本记录是对本地三个下载包的分析，不是新的官方规则。

## 1. 已检查的内容与结果

三个 ZIP 已分别解压到 `baseline/` 下的同名目录，原压缩包保留。
已阅读 START、TASK、TRAINING_GUIDE、配置、数据读取、模型、训练报告与预测入口。
项目独立环境已安装包内锁定的 NumPy 1.26.4；依赖检查通过。

实测只加载现有模型、读取公开数据并评估，未执行续训，也未改动官方源码和检查点。
检查点、公开训练与验证文件、四个核心源码文件的 SHA-256 与原训练报告一致。
三个模型的验证指标复算均与随包报告一致（浮点容差 1e-10）。

| 任务 | 包 | 特征数 | 训练/验证行数 | 主指标 | 检查点复算值 |
| --- | --- | ---: | ---: | --- | ---: |
| 六类气体识别 | cpu-a-guide-20261110-v1 | 128 | 445 / 1244 | Macro-F1，越高越好 | 0.7140297221 |
| 轴承剩余寿命 | cpu-b-rul-20261110-v1 | 34 | 7032 / 1679 | RMSE，越低越好，分钟 | 681.1598326043 |
| 发动机剩余寿命 | cpu-c-guide-20261110-v1 | 24 | 113089 / 23049 | RMSE，越低越好，循环 | 52.8685725661 |

辅助实测：A Accuracy=0.8786173633；B MAE=563.1058414515 分钟；C MAE=38.8998298267 循环。
以上仅是公开验证结果，不是隐藏评测或正式比赛成绩。

## 2. 需要更新的理解

- 最新 B 包是轴承 RUL 回归，不是正常/退化/严重故障三分类。标签为 `(总快照数 - 当前快照编号) × 1 分钟`，平台已写在 `answer` 中，不能把计算标签需要的完整寿命信息加入预测输入。
- A、C 包内部仍包含旧版 `baselines/configs/B.json` 三分类配置；不能用它替代单独 B-RUL 包中的新配置。
- 这里的任务配置 A/B/C 与宣讲中“公开 A 包/隐藏 B 包”的叫法不是同一概念。任务 B 不代表隐藏测试包。
- 三包均提供已训练的 checkpoint.npz、优化器与标准化状态；文档要求第一轮从随包检查点续训，后续从实际采纳的模型继续。要更换模型架构，需要显式迁移而非声称自动兼容。
- 三份 training.json 都标记 `purpose=development_reference`、`official_scoring_ready=false`。B 的 label_status=approved，A/C 为 draft；不能据此声称已经拿到最终评分规则。

## 3. 数据与字段边界

每行公开 JSONL 包含 `id`、`inputs`、`answer` 和追溯用 `meta`。

- A：`inputs.features` 为 128 维；公开训练来自 batch1，公开验证来自 batch2。
- B：`inputs.features.horizontal`、`vertical` 合计 34 个统计/频域特征；本包不需要先对 9,216 个原始振动 CSV 重做提取。训练为 9 根轴承、验证为 3 根，实测分组无重叠。
- C：`inputs.sensors` 的 21 项与 `inputs.settings` 的 3 项，共 24 维；训练为 496 台发动机、验证为 106 台，按子集和机号组成的分组无重叠。

适配时复用包内 `baselines.data.flatten(inputs)`。它递归按对象键排序，特征顺序由 checkpoint 的 paths 确定，不能自行猜测。例如 C 展开时 sensors 在 settings 之前，B 的首个字段为 horizontal.band1_energy_0_2k。

漂移检测输入应来自模型特征，不得混入 answer、id 或目标衍生字段。meta 可以辅助审计、分组和解释，但不能作为模型输入。B/C 不能把一台设备的不同时间片随意拆入训练和验证两侧。

参考标准化参数只由初始训练集拟合，续训沿用；验证数据不得参与重新拟合。比较模型时必须使用相同且与本轮训练隔离的验证数据。

## 4. 实际调用位置

- 读取：`baselines.data.read_dataset(path, task, classes, expected_paths)`，返回 ids、x、y、paths、sha256。
- 加载：`baselines.model.Model.load(checkpoint)`。
- 评估：`baselines.train.metrics(model, data)`，A 返回 accuracy/macro_f1，B/C 返回 mae/rmse。
- 单样本预测：`baselines.predict.predict(model, inputs)`。
- 续训：`baselines.train.train_run(...)`，或 CLI 的 `--from-baseline` / `--resume`；每轮使用新的输出目录。
- 每轮原生日志：training.json、history.jsonl，以及新 checkpoint.npz。

三个包都用 baselines 作为 Python 包名，但版本并不完全相同。初期宜在各自目录/独立进程中运行，避免同一 Python 进程导入缓存导致错用代码或配置。

## 5. 成员三应实现的适配

1. 将公开 inputs 按检查点 schema 转成统一特征矩阵，同时保留可解释的字段路径。
2. 在参考窗口与当前窗口之间计算分布变化，报告变化字段和程度；B/C 要考虑设备与工况差异、正常退化，不把一切变化都解释成有害漂移。
3. 用成员二的实际评价结果补充诊断，物理原因只作为假设，不宣称仅凭统计检验证明传感器老化。
4. 更新建议由性能证据、漂移证据与可用资源共同形成；与组长约定规则和调用方式。
5. 上线门控不能沿用团队演示的统一 accuracy 比较，应区分 Macro-F1 上升和 RMSE 下降，并保留未改善时继续使用旧模型的路径。
6. SwanLab 可映射现有逐 epoch history、每轮 training 报告、checkpoint 摘要、漂移报告及决策理由；记录未采纳候选，不把环境自检计作训练迭代。

当前团队骨架仍需共同修正：Agent 在同批数据训练并评估候选；gate_decision 仅支持 accuracy；这些不能原样当作三个官方任务的正确接入。

## 6. 这些包尚未说明的内容

所读包中未提供完整的隐藏数据流交互客户端、每批释放/反馈顺序、最终综合评分权重、资源预算，以及完整 SwanLab 赛题记录规范。
训练的 epoch、优化器 mini-batch 和参赛系统接收的数据批次不是同一概念。
不能把当前的 train/validation 文件擅自解释成最终隐藏流的完整阶段协议。
C 的 TASK.md 提到 NASA 非对称分数，但随包 metrics 只计算 MAE/RMSE；综合评测还需要平台规范。

## 7. 可复现的阅读验证结果

本次验证脚本和完整 JSON 报告在 `data/local_records/baseline_review/`，受现有 data 忽略规则保护：

- verify_package.py：单包只读加载与复算。
- A.json、B.json、C.json：特征路径、公开数据分组、摘要校验及验证指标。

下一步最小开发目标：先把 A 包 JSONL 的 128 维输入接入漂移检测，输出带特征路径的可解释报告；再以相同接口覆盖 B/C。不是继续从原始下载数据猜测标签和评测方向。
