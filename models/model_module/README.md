# 智训引擎 · 成员 2 工业模型模块

模块接入三个 2026-11-10 开发基线包。训练、预测和评估围绕原生 NumPy MLP 与 `checkpoint.npz`，续训保留权重、Adam 一阶与二阶矩、随机种子、累计步数、训练集标准化和回归目标缩放。本次验收使用 CPU 单线程。

| 任务 ID | 包内任务 | 模型 | 主指标 |
| --- | --- | --- | --- |
| `gas` | A · 六类气体识别 | 128 → 32 tanh → 6 softmax，4,326 参数 | Macro-F1，Accuracy 为辅助 |
| `bearing` | B · 轴承 RUL | 34 → 24 tanh → 1 线性输出，865 参数 | RMSE、MAE，分钟 |
| `cmapss` | C · 发动机 RUL | 24 → 32 tanh → 1 线性输出，833 参数 | RMSE、MAE，cycles |

## 安装与数据

以 Python 3.10 在仓库根目录运行。

```sh
python -m pip install -r models/model_module/requirements.txt
```

环境使用 NumPy 1.26.4。三个训练包自带的 CPU 实现和本模块直接使用 NumPy。团队 Harness 环境如需 PyTorch，通过平台提供的环境或以下命令安装 2.4.1 CPU 版。

```sh
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

从赛事「训练起点」取得这次发给成员 2 的三个 ZIP，保留原文件名并放到同一目录。例如 `models/model_module/data/`。文件内已有 `public/train.jsonl`、`public/validation.jsonl`、`baselines/` 和 `checkpoint.npz`。

- `cpu-a-guide-20261110-v1.zip`
- `cpu-b-rul-20261110-v1.zip`
- `cpu-c-guide-20261110-v1.zip`

另取 UCI 原始 ZIP 用于气体历史回放。 [UCI Gas Sensor Array Drift](https://archive.ics.uci.edu/dataset/224/gas)

## 一条命令验收

```sh
python -m models.model_module.reproduce --package-dir models/model_module/data --uci-zip models/model_module/data/gas+sensor+array+drift+dataset.zip --output models/model_module/runs/verify-01
```

输出使用新目录。程序校验三个 ZIP 的 SHA-256，分别调用对应包的原始训练程序重训，再用统一接口计算原始检查点和重训检查点的公开验证指标。续训从包内原始检查点起步，便于核对父检查点摘要。所有候选梯度更新都只用对应包的 `public/train.jsonl`。A 用公开验证 Batch 2 的 Macro-F1 比较四组学习率，Batch 3–10 仅作 UCI 离线历史回放。

| 输出 | 内容 |
| --- | --- |
| `results.csv` | 包内参考、检查点评估、基线重训、每轮续训和逐批回放 |
| `summary.json` | 运行环境、两套 V1 检查点摘要、划分审计、训练前后指标、历次记录和预测示例 |
| `reproduced/{A,B,C}/` | 官方脚本产出的检查点、训练报告和 epoch 历史 |
| `attempts/<task>/attempt-XX/` | 原生候选检查点、结构化训练记录、每个 epoch 的损失 |
| `gas_replay.png` | 气体静态 V1 与续训候选的逐批比较图 |

仓库中附有本次 [实验记录](results.csv)、[复现摘要](baseline_summary.json)、[数据分析](DATASETS.md) 和 [校赛 PPT 素材](PPT_MATERIALS.md)。结果表内的检查点路径相对于本次运行的输出根目录，可按上面的命令生成。

## Harness 调用

以下例子以验收命令生成的气体包为输入。从候选检查点开启新进程时，先用 `configure_baseline` 注册任一解包后的根目录，也可用环境变量 `ZHIXUN_BASELINE_ROOT` 指定。三个包的 `model.py` 和 `data.py` 相同，调用时按检查点中的任务、profile 和特征路径验证输入。

```python
import json
from pathlib import Path

from models.model_module import evaluate_model, load_model, predict_model, save_model, train_model
from models.model_module.model_utils import configure_baseline

pack = Path("models/model_module/runs/verify-01/packages/A")
validation = pack / "public/validation.jsonl"
configure_baseline(pack)

result = train_model(
    "gas",
    pack / "public/train.jsonl",
    {
        "eval_data": validation,
        "run_dir": "models/model_module/runs/harness-local",
        "batch": 1,
        "split": "Package public: Batch 1 train / Batch 2 validation",
        "learning_rate": 0.003,
        "epochs": 3,
        "batch_size": 128,
        "round_limit": 10,
    },
    pack / "checkpoint.npz",
)
if result["status"] == "success":
    model = load_model(result["checkpoint"])
    metrics = evaluate_model(model, validation)
    with validation.open(encoding="utf-8") as stream:
        inputs = json.loads(next(stream))["inputs"]
    predictions = predict_model(model, inputs)
    print(json.dumps({"metrics": metrics, "predictions": predictions}, ensure_ascii=False))
    # 可用 save_model(model, new_path) 另存一个新版本。
else:
    print(result["failure_reason"])
```

- `train_model(task, train_data, config, checkpoint)` 中的训练和验证是明确提供的带标签 JSONL 路径。数据授权、批次选择与上线决策由调用方负责。模块校验取值、输入结构和样本 ID 交叉；本地验收另外校验按时间、轴承或发动机分组的隔离。训练文件由可信 Harness 决定，决策模块传入数值参数即可。非法配置、数据或耗尽预算会抛出异常。已分配序号后训练失败会写出 `status=failed` 和 `failure_reason`。
- `predict_model(model, data)` 接受单条 `inputs`、`inputs` 列表或与检查点列顺序一致的二维特征矩阵，统一返回结果列表。分类返回标签和分数，回归返回 `outputs.value`。
- `evaluate_model(model, eval_data)` 接受带标签 JSONL 路径，或 `{"x": ..., "y": ...}` 字典。气体数组标签按检查点类别顺序从 0 编号，Macro-F1 对真实或预测中出现的类别求平均，和包内实现一致。回归使用原始任务单位。
- `save_model(model, path)` 与 `load_model(path)` 使用原生 NPZ。保存采用新路径并拒绝覆盖。
- 训练参数范围为学习率 `[1e-6, 0.05]`、epoch `[1, 100]`、batch size `[1, 4096]`。同一 `run_dir` 每任务最多预留 10 次本地候选，失败尝试也保留序号。一次训练调用记为一次本地尝试，`epochs` 单独记录。正式轮次计量由平台 SDK 确定。

## 口径与联调

本次基线复现、续训对照和 PPT 汇报统一采用各包 `training.json` 的公开验证口径，使用同一验证划分和评价方法。气体以 Macro-F1 71.40% 为主指标，Accuracy 87.86% 为辅助指标。轴承基线 RMSE 681.16 分钟，发动机基线 RMSE 52.87 cycles。

三个包的训练报告均标记 `official_scoring_ready: false`。正式平台成绩、SDK 轮次计量和成员三的门控与 SwanLab 联调待团队验证。

五个导出函数沿用任务单中的签名。任务 ID、`config` 中的字段以及结构化返回值取这里的约定，组长发来接口规范后还需对齐。代码不包含大型数据和权重，按 [检查点说明](checkpoints/README.md) 从原包校验和生成。

