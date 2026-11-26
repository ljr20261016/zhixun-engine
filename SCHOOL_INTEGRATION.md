# 校赛本地整合版

本版把成员二的模型 API、成员三的漂移/门控/日志/模型选择模块接到一个校赛规则工作流。当前阶段不调用 Qwen，不访问比赛平台，不使用平台试运行次数。

2026-11-15 更新：三个实际开发包已取得，真实本地气体/轴承/发动机流程及检查点、指标独立复核已通过，见 [真实运行验收](REAL_VALIDATION_20261115.md)。下文保留接口与运行边界说明。

## 已有与尚未验收

- 新入口：`python -m agent.school_workflow`。
- 读取真实公开训练与验证文件，核对包内哈希、任务、样本与设备隔离。
- 使用官方发布检查点续训，不从零替换正式起点。
- 每轮先读历史并记录依据，再由规则策略选择是否训练与参数。
- 调用成员二续训、成员三门控，获准才保存所选版本；结果包含静态基线与当前选中模型的同一公开验证集分数。
- 规则会根据上次采纳/拒绝结果调整下次学习率，不由人逐轮输入参数；首次允许一个显式标明的初始探索实验，后续没有更新证据可跳过。
- 记录轮数与真实训练次数分别计量。跳过或失败不会被记成完成的三次实验闭环；程序不会为了凑次数强制训练。
- 已完成轮次可重复启动，不重复训练。轮次中途异常后保留证据并停止，需检查后处理；没有实现任意阶段自动无缝续跑。
- 当前验证使用固定公开划分，不是新数据逐批下发、隐藏测试、正式 SDK 或生产推理服务部署。
- 已用实际包验收固定公开划分上的真实工业模型训练流程。新增软件测试仍使用明确标注的合成夹具，与真实运行是两类独立证据，都不是隐藏测试比赛成绩。

## 代码来源

成员二：PR #1 已合并至 main，合并提交 `f9dc296b3e36b4910129a55e2a7b9443637df67b`，模型模块原提交 `6f06cacc931f1cc9792f052741bdd28bda9915b2`。

成员三：`member3/drift-records-review-20261111`，提交 `6b4aaea30330339556b670a9587c632e33354fba`。此本地包组合其模块，但没有替用户合并该远端分支。

本次新增：`agent/rule_strategy.py`、`agent/school_workflow.py`、`tests/test_school_workflow.py` 和校赛运行说明/最小依赖。原 `main.py` 仍为历史假数据演示，不是本版真实模型入口。

本地整合包包含所检查版本的文本源码；队友原提交中的 PNG 图片不在本次源码快照内，图片可从 GitHub 原分支或队友处取得。官方包、权重、环境、凭据及本机实验产物均不随源码包提供。

## 安装与程序检查

在解压后的项目根目录运行。建议使用独立环境，避免改动队友已有环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-school.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m agent.school_workflow --help
```

本机验证环境为 Python 3.12.7 / NumPy 1.26.4 / SciPy 1.13.1。若团队目标环境为 Python 3.10/Linux，需在该环境重新验收；不要将 Windows 检查当作 Linux 镜像完成证明。此入口不需要 PyTorch。成员二的复现绘图命令另需 matplotlib，其依赖文件仍在模型目录。

## 官方包准备

由已经下载的队友提供原包，或直接在其电脑验收；不需要组长手动重做成员二的模型优化。将原包解压，使目录结构如下（不是额外重新训练）：

```text
baseline/
  cpu-a-guide-20261110-v1/
    baselines/
    public/train.jsonl
    public/validation.jsonl
    checkpoint.npz
    training.json
  cpu-b-rul-20261110-v1/
    ...
  cpu-c-guide-20261110-v1/
    ...
```

每个任务可单独准备。仅运行气体时只需要气体包。不放数据、模型权重或密钥进 GitHub。

先只读检查气体包、加载检查点并重算公开验证分数，不训练：

```powershell
.\.venv\Scripts\python.exe -m agent.school_workflow --baseline-root baseline --task gas --check-only
```

通过后运行最多三轮本地规则决策。注意有些轮可能跳过训练，输出会如实说明。

```powershell
.\.venv\Scripts\python.exe -m agent.school_workflow --baseline-root baseline --task gas --output data/local_records/school-gas-01 --rounds 3
```

重复同一命令会校验输入身份和既有记录，已完成轮次不重复训练。状态目录绑定包与配置；禁止逐轮换目录来规避次数。`--rounds` 是本地决策轮，`--local-attempt-limit` 是该运行的本地候选上限，都不宣称对应正式平台 SDK 计量。

## 输出及验收

| 文件/目录 | 用途 |
|---|---|
| run.json | 包、输入摘要、策略及运行配置绑定 |
| events.jsonl | 历史读取、漂移、策略、训练、门控和完成记录 |
| attempts/gas/attempt-XX/ | 成员二生成的候选及 result.json |
| selection/ | 成员三的模型缓存、授权记录及所选指针 |
| summary.json | 静态基线、所选模型指标、轮次与实验次数、是否完成三个本地实验闭环 |

`summary.json` 中 `official_evaluation_completed=false`、`llm_connected=false` 是有意的范围说明。即便三个本地实验闭环达成，也须核验真实记录和官方要求后才能对外宣称满足比赛规范。

本入口使用固定训练/验证划分进行自适应公开开发实验。验证数据可用于模型选择，不参与梯度更新；不是独立最终测试，反复选择存在开发偏差。漂移比较为公开训练分布与公开验证分布，不冒充持续到来的新批次。校赛性能演示与真实未见批次恢复速度需另外设计合法数据协议。

## SwanLab

默认只有本地 JSONL。要开启离线 SwanLab，安装 `requirements-school-swanlab.txt`，在命令后加 `--swanlab-mode offline`。本次未执行新的 SwanLab SDK 联调。

`--swanlab-mode online` 会上传记录，只有在本人完成登录并确认团队项目后才显式使用；程序不会自动替用户登录、修改公开性或把本地成功说成云端同步成功。API Key 不写进代码或聊天。个人项目、团队归属与实际公开链接仍需检查。

## 真实验收下一步

1. 请成员二在有官方包的环境先运行 `--check-only`。
2. 执行真实气体流程，提供 `summary.json`、`events.jsonl` 和候选 result.json。检查点保留在本机，不必上传 GitHub。
3. 如实核验模型参数、父子检查点与指标；需要三个实验时确认没有跳过/失败冒充实验。
4. 补同口径静态对照、合法回放及真实漂移图，再录校赛视频。

这一步完成前，不应将软件接口测试的合成数值放进成绩或 PPT。
