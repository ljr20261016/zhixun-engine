# 智训引擎

本目录是 2026-11-15 的校赛本地整合版。请先读 [校赛运行说明](SCHOOL_INTEGRATION.md)，真实包入口为 `python -m agent.school_workflow`。下面保留队员三原 README 供溯源；`main.py` 是历史假数据演示，不等于真实包验收。

组长及其 AI 请先阅读 [成员三交接说明](docs/给组长及AI的交接说明.md)，其中列有功能、接口变化、验证范围与后续整合任务。

## 安装与检查

在仓库根目录使用 PowerShell。已有项目环境时跳过前两条。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r records/requirements-member3.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m records.check_swanlab
```

固定演示中，正常批次显示 keep。变化批次报告第 1、2 列变化并尝试训练，候选未通过独立验证时显示 rollback。实验编号对应本机 records/experiments_log.jsonl 中的记录。

仓库保留两个核心测试文件，共 53 项检查全部通过，涵盖默认检测、更新判断、记录及主流程保护。官方包与扩展模拟的测试代码在成员三本地归档。SwanLab 成功时显示 Offline recording check PASSED，回执位于 data/local_records/swanlab_setup_check.json。

## 官方模型与辅助实验

官方包在各队员本机单独下载，解压目录和复现命令见交接说明。正式模型需连接官方检查点及续训回调。主流程使用独立候选验证，分类主指标为 Macro-F1，寿命任务为 RMSE。平台协议、Qwen 调用和正式部署仍待整合。

仓库保留功能代码、测试和当前交接说明。历史报告和大段实验 JSON 在成员三本地归档。原始数据、权重、环境和本机日志由 .gitignore 排除。

## 分工与整合

- agent/ 由组长负责，本次 run_cycle.py 包含独立验证和模型保护的修复建议，需组长审阅整合。
- models/ 由成员二负责，目前包含原始最近质心分类演示。
- drift/ 与 records/ 由成员三负责，包含检测、诊断、更新建议、门控、实验记录及验证程序。
- tests/ 仅保留 test_member3.py（核心模块）与 test_safe_cycle.py（主流程保护）。
- data/ 放本机数据和运行产物。
- docs/ 保留团队原有材料及当前交接说明。

接口或指标含义变化需在团队中同步。main.py 当前是本地演示入口，组长及其 AI 接入前应核对交接说明中的行为变化。

