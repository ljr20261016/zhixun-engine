# 智训引擎成员三交接说明

更新日期为 2026-11-11。本文供组长阅读，也可直接交给组长使用的 AI。请结合分支中的实际源码、测试与官方最新接口材料进行整合。

## 交接背景与范围

成员三负责漂移检测、证据诊断、是否值得尝试训练的建议、候选模型比较和实验记录。当前提交包含这些模块、公开数据联调与辅助模拟程序，并包含对团队主流程 agent/run_cycle.py、演示 main.py 的修复建议。

原框架用当前批次训练候选后，再在相同数据上评价候选，并且将 accuracy 写死。当前实现增加独立候选验证、按任务选择指标、保护原模型状态和明确的工业模型续训回调。解决评估混用和指标方向是必要工作，回调的具体形式以及改动哪份文件属于本次实现选择。组长可以依据总体架构采纳或调整。

模型训练实现仍由成员二负责。models/modeling.py 是团队原始的最近质心分类演示代码。本次没有改动 models/。正式训练需连接真实工业模型及官方检查点。

## 实际实现

| 文件或目录 | 实现与调用用途 |
| --- | --- |
| drift/drift_tools.py | 逐特征 KS 检验、Holm 校正、最小效应量、PSI 辅助证据、数据质量统计，以及描述性诊断 |
| drift/joint_detection.py | 可选的相关关系变化筛查，使用有限特征子集和块置换近似检验 |
| drift/policies.py | assess_update 给出训练尝试建议，assess_candidate 比较候选与当前模型 |
| drift/evaluation.py | 预测形状与数值检查、主指标计算、样本和设备分组隔离检查 |
| records/experiment_recorder.py | 本地 JSONL 持久记录、时间与版本字段、写入锁，以及可选 SwanLab 后端 |
| records/log_experiment.py | 保留 log_experiment(info) 入口，会话内路由到对应记录器 |
| drift/baseline_adapter.py | 读取三个官方包、核对包内数据与检查点哈希、隔离同名模型模块 |
| drift/run_baseline_demo.py | 固定公开训练/验证集上的官方检查点续训联调 |
| drift/run_cycle_bridge.py | 将官方模型接入当前 agent 主流程，受控地检查一轮真实续训与候选比较 |
| drift/simulate_stream.py | 早期气体辅助模拟入口，保留历史复现 |
| drift/simulate_profiles.py | 扩展 A/B/C 辅助模拟，寿命任务按整台设备分组 |
| drift/compare_detectors.py | 合成样本上的 KS、PSI 和增强方法校准与检查 |
| records/audit_profiles.py | 复算保存的模拟预测、指标、门控与检查点链，并检查日志全局批次顺序 |
| tests/ | 两个核心测试文件，共 53 项检查，涵盖默认检测、决策、记录和主流程保护 |

诊断可指出哪些特征变化、均值方向、波动和相关关系变化。工况变化、设备磨损等物理解释仍需要额外领域证据。默认 KS 参数是开发初始值，增强方法为可选方案，当前实验没有得到所有任务统一最优的方法。

## 主流程与接口变化

make_initial_state 保留原三个位置参数，增加以下关键词参数。

- profile 为 A、B 或 C，分别代表气体分类、轴承寿命、发动机寿命。这三个任务代号与公开 A 包、私有 B 包的包名含义不同。
- initial_model、predict_fn、fit_candidate_fn 必须同时提供，才能使用自定义或官方模型后端。省略全部三项时，默认分类器用于本地气体分类演示。
- train_ids、train_groups 声明原模型已用训练样本及每行设备分组。预训练来源需由调用者如实提供。
- validation_data、validation_labels、validation_ids、validation_groups 提供独立候选验证集合。
- detector 可传检测函数，默认 analyze_drift，可按实验需要改为 analyze_enhanced_drift。

run_cycle(state, new_data, new_labels=None, ...) 增加 sample_ids、group_ids、budget 和 params 关键词参数。

predict_fn(model, x) 返回一维类别编号或寿命预测。官方分类模型输出概率矩阵时，包装函数需执行 argmax(axis=1)。fit_candidate_fn(model_copy, x, y, params) 接收当前模型深拷贝，应在该模型上续训并返回候选，保留优化器与归一化状态。完整可运行示例在 drift/run_cycle_bridge.py。

候选验证集合须与全部声明的训练来源隔离。当前 B/C 路径采取整台设备隔离，特征行指纹检查也偏保守。这是本地实现选择。若官方协议提供另一种合法的时间划分或设备评估方式，应由组长依据明确协议调整，并补上对应的隔离验证。

当前版本不接受训练与验证之间完全相同的特征行，即使 ID 不同。若不同设备确有相同读数，需要审查实际数据来源及重复行处理方案。未提供独立验证集合时，程序仍预测和检测，训练与替换建议不会被执行。

返回字段的语义需核对。

| 字段 | 当前含义 |
| --- | --- |
| predictions、batch_metrics、batch_score | 当前模型在更新前对本批的预测及对应主指标 |
| current_score | 状态中的独立候选验证集主指标，未提供验证集时为 None |
| update_advice | 是否值得尝试训练及证据 |
| retrain | 是否实际尝试训练 |
| decision | keep 为保持当前模型，deploy 为采纳候选，rollback 为拒绝候选 |
| state_applied | 当前调用成功后，内存状态已按本轮决定更新 |

分类主指标为 Macro-F1，寿命主指标为 RMSE。旧代码若将分数全部解释为 accuracy，需要调整。drift_score 现在是 0–1 的 KS 距离，不能沿用旧均值移动分数的阈值含义。相关关系检测证据另放在 joint_drift 中。

模型切换在决定记录成功返回后发生。日志错误、训练异常或候选被拒绝时保护当前模型。记录中的 action_executed=false 表示记录时尚处于决定阶段，之后的内存更新结果由成功返回值表达。真正的生产模型文件切换、原子写入、中断恢复与平台提交需在正式 Harness 中实现。回调自行写出的候选文件不属于此内存保护范围。

状态中包含模型、NumPy 数组及回调。旧保存状态需迁移，正式恢复应重建回调并加载指定检查点。当前状态对象尚未提供通用 JSON 持久化与恢复协议。

## 已做的实际验证

1. 仓库当前保留 test_member3.py 和 test_safe_cycle.py，共 53 项核心测试，本机 Windows、Python 3.12 环境下全部通过。此前 82 项扩展检查也已运行，额外五个测试文件已在成员三本地归档。pip check 通过。
2. main.py 的固定演示中，正常批次显示无报警、keep。变化批次报告第 1、2 列变化，尝试训练后被独立验证拒绝，显示 rollback。
3. 官方 A/B/C 检查点分别经当前主流程完成一轮真实续训接口检查。该检查为验证接口而强制尝试，公开样本已参与原检查点训练，效果不能外推为未见数据性能。
4. 气体官方检查点另完成一次三轮离线 SwanLab 联调，出现两次采纳、一次拒绝。检查点链和记录顺序通过 audit_run 复核。
5. 现存 315 次三任务辅助模拟、1470 个批次通过重新复算。模拟程序有独立驱动，这个数量不能代替对正式 Harness 的完整集成验收。
6. 本次全面检查修正了 Windows 终端图标导致 SwanLab 检查中断、PSI 总报警与明细不一致、样本不足状态覆盖，以及实验复核可能漏检跨批次乱序等问题。故意打乱批次日志时，当前复核会拒绝。

历史版本报告及实验 JSON 已在成员三本地归档。本说明汇总本次验证范围，详细结果可由成员三提供，或按下方命令重新生成。

## 辅助实验的证据范围

模拟只读取官方公开训练文件，用新初始化的模型建立独立分区。A 使用类别分层随机分组。B/C 使用整台设备分组，并为控制运行成本对每台设备抽取有限行。这些分组没有声明为真实工业时间顺序。

五个种子、三个模拟场景、七种策略共 315 次运行。所有策略采用相同初始模型、数据次序和更新预算上限，实际训练次数可能不同。当前条件下的候选验证集经过与当前模拟流相同的人工变换，这是合成实验假设。

公开数据已参与开发。部分气体与发动机偏置场景的检测触发方案有收益，部分轴承场景增加训练次数且误差略高。增强方法也没有稳定超过 KS。详细实验结果保存在成员三本地，可通过本说明中的实验入口复现。

## 队友复现步骤

在仓库根目录打开 PowerShell。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r records/requirements-member3.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m records.check_swanlab
```

真实包入口需要每位队员自行取得官方包并解压到下面的目录，各目录内应直接包含 baselines/、public/、checkpoint.npz 和 training.json。

```text
baseline/cpu-a-guide-20261110-v1/
baseline/cpu-b-rul-20261110-v1/
baseline/cpu-c-guide-20261110-v1/
```

B 必须使用独立的轴承 RUL 包，A/C 包内残留的旧 B 分类配置不能用于当前寿命任务。装好后可运行以下命令。程序通常自动创建新的输出目录，拒绝覆盖已有实验。

```powershell
.\.venv\Scripts\python.exe -m drift.run_cycle_bridge --profiles A,B,C
.\.venv\Scripts\python.exe -m drift.run_baseline_demo --profile all --rounds 3 --swanlab-mode offline
.\.venv\Scripts\python.exe -m drift.compare_detectors --output data/local_records/team_detector_check
.\.venv\Scripts\python.exe -m drift.simulate_profiles --calibration data/local_records/team_detector_check/calibration.json --output data/local_records/team_profiles
.\.venv\Scripts\python.exe -m records.audit_profiles data/local_records/team_profiles
```

SwanLab 离线成功会生成本机日志与检查回执。正式记录还需要团队项目、账号归属、公开权限与官方记录规范的确认和实际同步。

## 组长及其 AI 的后续整合任务

请先阅读本文件、agent/run_cycle.py、drift/policies.py、drift/evaluation.py 与 drift/run_cycle_bridge.py，再对照实际官方接口材料设计整合。

1. 对照成员二的模型训练接口，确定是否采纳当前回调设计，保持训练/验证隔离与任务指标方向正确。
2. 按官方真实协议实现私有 B 包当前批次读取、允许使用的标签时点、结果提交、下一批确认与轮次控制。默认假数据演示不能代替协议接入。
3. 接入比赛允许的 Qwen/PyTRiO 调用，把检测证据、历史实验、训练预算和候选结果交给 Harness。当前主流程使用规则建议。
4. 实现模型文件实际发布、拒绝候选后的保留、进程异常恢复及可复现状态加载。
5. 在 Linux、4 核 8GB 环境核验，完成依赖及镜像制作，按正式材料要求处理模型权重与镜像大小。
6. 同步真实 SwanLab 记录，检查公开访问和正式记录规范，完成符合平台要求的历史读取、实际实验及依据结果决策。

官方平台协议、真实生产切换、资源限制、云端公开及最终评分仍待团队验收。组长的 AI 应明确检查源码与真实输出，发现问题时修复并记录依据，不能根据本交接文档直接宣称完整参赛流程已完成。
