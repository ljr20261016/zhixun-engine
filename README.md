# 智训引擎 · 代码骨架（第一版）

组长及其 AI 可先阅读 [成员三交接说明](docs/给组长及AI的交接说明.md)，其中列有当前功能、主流程改动、接口要求、验证结果与后续整合任务。

## 成员三功能自查

在仓库根目录打开 PowerShell，使用项目已经安装依赖的 Python。下面的命令各自可以单独运行。

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m records.check_swanlab
```

当前固定种子的演示中，第二批显示变化列为空、决定 keep。第三批显示第 1、2 列变化，尝试训练，独立验证后决定 rollback，继续用原模型。输出的实验记录编号对应 records/experiments_log.jsonl 中的一行，多次运行会产生新编号。

本次源码复查共 82 项测试。有本机三个官方包时全部通过。仅用可提交源码时，75 项通过，7 项依赖官方包的测试跳过。SwanLab 离线检查成功时显示 Offline recording check PASSED，生成的凭据在 data/local_records/swanlab_setup_check.json，其中列有本次新增的日志文件。

有官方包时可进一步运行 `python -m drift.run_cycle_bridge --profiles A,B,C`，此处 python 指上述项目解释器。每个任务输出 passed 表示真实检查点完成了受控的一轮续训接口检查。本机留存完整模拟产物时，可用 `python -m records.audit_profiles data/local_records/member3_v1_3_profiles` 复算保存的预测和决策。新克隆的仓库需先按实验说明生成模拟产物。

这是全队的代码架子，已经能自己跑完一整圈：
预测 → 查变化 → 找原因 → 判断要不要重练 → 练新的 → 比分数 → 换或留 → 记账。

## 先跑一遍看看

当前成员三模块使用 Python 3.12，以及 NumPy、SciPy 和可选 SwanLab 后端。
在仓库根目录安装依赖并运行原演示：

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r records/requirements-member3.txt
.venv\Scripts\python.exe main.py
```

能看到三批假数据的处理结果即可检查调用链。是否报警、是否重练以实际输出为准。

当前 `agent/run_cycle.py` 已修复训练数据给候选打分的问题：新旧模型在独立验证集上比较；未提供独立验证集时保留模型。分类使用 Macro-F1，寿命任务使用 RMSE；寿命模型及官方续训必须显式提供模型和预测、续训回调，默认最近质心分类器仅供本地演示。平台数据协议和 Qwen 仍需组长接入。

这仍是团队的合成数据演示，不是官方完整评测流程。成员三公开数据联调入口：

```
.venv\Scripts\python.exe -m drift.run_baseline_demo --profile all --rounds 10
```

这些入口需要各自在本机下载并解压官方 baseline，目录见 `docs/成员三_v1交接说明.md`。仓库不包含 baseline 数据、权重或压缩包。

详细接口、记录方式和组长接入事项见 `docs/成员三_v1交接说明.md`。

新增气体辅助模拟入口（与官方检查点续训分开报告）：

```
.venv\Scripts\python.exe -m drift.simulate_stream --swanlab-mode offline
```

两条入口的区别、数据边界和对照方法见 `docs/成员三_双入口接入说明.md`。

v1.3 新增三任务、整台设备隔离的扩展模拟、KS/PSI/相关关系检测比较，以及安全主流程接法，见 `docs/成员三_v1.3修正与实验.md`。旧 v1/v1.2 文档和结果保留作历史记录，以 v1.3 说明为当前状态。

v1.3.1 再次复查主流程，修复记录失败时提前切换模型、无标签预测校验遗漏及自定义接口缺项等问题，见 `docs/成员三_v1.3.1主流程复查.md`。以此为最新状态，组长需核对兼容性变化后整合。

当前上传范围、检查结果和已知缺陷见 `docs/成员三_上传前审查.md`。本版本可作为开发版本协作，不是已接通官方 B 包的参赛成品。

## 谁负责哪个文件夹

- `agent/` —— 成员一（组长）：总调度 run_cycle，后面接大模型也改这里
- `models/` —— 成员二：训练、预测、打分三件套，后面把里面的最简模型换成随机森林等正式算法
- `drift/` —— 成员三：KS 检测、PSI 辅助证据、诊断、更新建议和候选门控，以及本地验证程序
- `records/` —— 成员三：本地持久化记录与可选 SwanLab 后端
- `data/` —— 本机数据与实验产物，默认不上传 Git
- `docs/` —— 说明文档，每人写自己那块

## 一条铁规矩

每个函数的"喂什么、还什么"已经定死了（见《接口清单》）。
换里面的做法可以，改输入输出格式不行；真要改，先在群里说一声。
