# 成员三接入说明

更新：2026-11-15。供组长及其 AI 审阅、整合。本次仅补交两个核心模块并更新本文；README、Agent 主流程、模型实现及测试目录均不修改。

## 本次新增

| 文件 | 用途 |
| --- | --- |
| `drift/member2_bridge.py` | 适配成员二预测格式，调用真实检查点续训，比较新旧候选并记录训练、评估异常 |
| `records/durable_selection.py` | 将获准采用的检查点复制到按摘要命名的本地缓存，持久记录授权，原子替换所选版本指针，并在重启时恢复 |

这两个模块需要组长显式调用，尚未自动接入正式 Harness。`agent/run_cycle.py` 原有内存保护与这次的文件持久化属于不同层次；不要重复训练或把两个流程各自的决定混作一次提交。

依赖成员二 `member-2-model-module` 分支的 `models/model_module/`（本次联调版本 `6f06cac`），以及本分支已有的 `drift/policies.py`、`records/experiment_recorder.py`、`records/log_experiment.py`。若只合并这三个文件到主分支，仍需先补齐这些依赖。本次没有替组长合并成员二分支。

## 一次真实续训的调用示例

下面是官方公开固定训练/验证集的一次接口联调，会使用一个本地尝试名额；不是官方私有 B 包接收程序，也不是新数据适应效果实验。在仓库根目录执行，先自行下载并解压三个官方包到 `baseline/`。轴承必须使用 RUL 分钟版本 `cpu-b-rul-20261110-v1`。

```python
from models import model_module as model_api
from models.model_module.model_utils import configure_baseline
from drift.baseline_adapter import BaselineBundle
from drift.member2_bridge import Member2Bridge
from records.durable_selection import DurableSelection
from records.experiment_recorder import ExperimentRecorder

bundle = BaselineBundle("B")
configure_baseline(bundle.path)
bridge = Member2Bridge(model_api)
manager = DurableSelection(
    "data/local_records/team_B/selection", bundle.initial_checkpoint, profile="B"
)
parent = manager.recover()
config = {
    "eval_data": bundle.path / "public/validation.jsonl",
    "run_dir": "data/local_records/team_B/attempts",
    "learning_rate": 0.0003,
    "epochs": 1,
    "batch_size": 128,
    "round_limit": 10,
    "split": "official public device-disjoint fixed split",
}
with ExperimentRecorder(
    "data/local_records/team_B/events.jsonl",
    mode="offline", project="zhixun-engine"
):
    trial = bridge.run_trial(
        "bearing", bundle.path / "public/train.jsonl", config,
        parent["checkpoint"],
        train_ids=bundle.train["ids"],
        validation_ids=bundle.validation["ids"],
        train_groups=sorted(bundle.train_groups),
        validation_groups=sorted(bundle.validation_groups),
    )
    retained = manager.apply_trial(trial)
model = model_api.load_model(retained["checkpoint"])
```

A/B/C 是三个任务的代号，分别对应 `gas`、`bearing`、`cmapss`，与“公开 A 包、私有 B 包”的包名不同。A 主指标 Macro-F1 越高越好；B/C 主指标 RMSE 越低越好。`predict_values(model, data)` 返回一维类别编号或回归预测，分类类别顺序和非有限分数会检查。

`run_trial` 返回 `training`、`gate`、`selected_checkpoint`，正常决策另含 `record_id`。失败结果或异常不代表采用模型。`gate.decision="rollback"` 在这里表示拒绝候选、保留旧版，不代表已运行的推理服务完成回滚。

验证 ID、训练/验证样本 ID 及设备分组是调用者提供的证据，不能伪造。候选须在同一验证集合比较，且不使用验证行更新梯度；B/C 另须整台设备隔离。桥接层会检查声明的证据，不能代替对真实数据来源的审查。`historical_data` 可提供独立的历史验证文件，默认拒绝历史主指标相对退化超过 5% 的候选；不提供时，不宣称做了遗忘保护。

## 接入正式主流程时的约定

1. 按官方真实协议先固定当前模型的预测，再在标签允许使用后决定是否训练。上述示例为固定公开数据联调，不能直接冒充流式评测入口。
2. 将漂移证据、当前性能、历史实验和预算交给 Agent；候选参数由主流程提供。这次代码没有实现 Qwen 自动选参。已有 `assess_update` 可能仅凭漂移建议尝试，公开辅助回放中发现这会过早耗尽预算，不能将其描述为已经验证的最优策略。
3. 使用 `manager.recover()` 返回的检查点作为下一次续训父版本。比较并完成决定记录后，调用 `apply_trial`，从其返回的检查点加载模型。
4. 三个任务分别使用固定状态目录；`run_dir` 尝试账本也须持续保留。不要通过每轮或重启换新目录来重置预算。成员二账本会保留已经进入训练但中断的尝试，平台总预算仍须由组长统一控制。
5. 状态目录置于已忽略的本地运行目录，如 `data/local_records/`。不要把检查点、状态账本、全量日志、数据或 API Key 提交 GitHub。云端记录需要单独同步并核验成功。

`DurableSelection` 只保存所选检查点，不保存整个 Agent 对象。重启时还须由 Harness 重建回调、漂移参考窗口、性能锚点、批次/标签状态及其他预算；本次未实现通用 Agent 状态恢复。

## 中断恢复的准确语义

- 授权记录完整落盘之前中断：不切换旧指针，缓存中可能留下尚未采用的候选。
- 授权已落盘、指针尚未替换时中断：重启核验记录链与模型摘要后，补做已获准的版本选择，不重复训练。
- 指针已替换后中断：重启保留获准版本。
- 日志损坏、摘要不一致或记录链冲突：停止恢复，不擅自修复或继续训练，保留当时的指针文件供检查。

这是协作进程遵守同一文件锁时的本地文件选择机制，不是生产推理服务的热发布，也不提供对恶意改写文件的安全保证。当前只验证 Windows 进程终止场景，断电、网络文件系统、Linux 镜像及正式平台重启协议仍待验收。

## 已验证的事实与限制

本机 Windows、Python 3.10.11 下，53 项原有核心测试及 21 项新增故障检查通过；后者含 5 个直接结束子进程的场景。故障注入使用既有真实气体实验作为夹具，不能当成新增模型性能实验。相关本地脚本、预测与检查点不随这次提交上传，需要时成员三可提供证据。

轴承、发动机各按预先固定的三个学习率（0.0003、0.003、0.03），每次 3 epochs 续训，从当时保留的模型继续。6 个候选的参数、Adam 状态与独立重算完全一致，同一验证集的门控结果一致；另起进程恢复后的检查点及指标一致，第四次尝试被本地三次实验预算拒绝。

| 任务 | 基线 RMSE | 本轮保留 RMSE | 本轮决定 |
| --- | ---: | ---: | --- |
| B 轴承，分钟 | 681.1598 | 664.9511 | 采纳、拒绝、拒绝 |
| C 发动机，循环 | 52.8686 | 51.7508 | 采纳、采纳、拒绝 |

此前轴承 1 epoch 验收达到 651.6267，比本轮多轮方案更好。本轮没有证明最优参数，也没有独立历史保护集。以上全部是反复使用固定公开验证集的开发结果，存在选择偏差，不代表私有 B 包的流式适应能力或正式成绩。

4 个逻辑 CPU 亲和性、单 BLAS 线程下，任务初始化至本地结束记录前：轴承约 7.41 秒、观察到进程峰值约 132.91 MiB；发动机约 51.33 秒、约 365.58 MiB。不含安装、独立复算、云端同步、Qwen 调用或任务并发；未强制 8GB 上限，不能外推为正式资源保证。

SwanLab 个人账号 `jingshui-ycq` 的 `zhixun-engine` 项目已核验公开。以下两条均为 FINISHED，云端所选 RMSE 与本地记录一致：

- [轴承三次续训](https://swanlab.cn/@jingshui-ycq/zhixun-engine/runs/rulb1115)
- [发动机三次续训](https://swanlab.cn/@jingshui-ycq/zhixun-engine/runs/rulc1115)

## 依赖与验收

仓库现有 `records/requirements-member3.txt` 固定了 SciPy 1.17.1，要求 Python 3.11 及以上。队友可使用 Python 3.12 按该文件安装，并从项目根目录运行现有核心测试：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r records/requirements-member3.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

成员三的 Python 3.10 实测环境使用 NumPy 1.26.4、SciPy 1.15.3、SwanLab 0.10.5；不能直接按现有固定依赖在 Python 3.10 安装。若平台目标是 3.10，组长需确认后调整主依赖并完成 Linux 安装验收。本次不额外上传候选依赖文件，不改 README。

剩余的正式工作是：按官方 SDK/镜像运行契约接入批次和标签、接入允许的 Qwen 服务、恢复 Agent 其余状态、验证真实服务发布/回滚，并在 Linux/amd64、4核8GB环境完成平台联调。当前本地演示和这些开发结果不能替代正式端到端验收。
