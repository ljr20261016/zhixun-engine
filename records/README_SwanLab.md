# SwanLab 环境准备

## 当前准备状态

- 项目使用独立环境 `.venv`，基于电脑已安装的 Python 3.12。
- 安装版本固定为 SwanLab 0.10.5，依赖清单在 `records/requirements-swanlab.txt`。
- `records/check_swanlab.py` 只验证离线记录，不进行训练，也不创建云端比赛实验。
- 离线日志和检查结果放在 `data/local_records/`，由项目原有的数据忽略规则排除 Git 上传。
- 云端账号登录、团队项目归属、项目公开可见性和官方实验记录规范需分别确认。

## 1. 使用正确的 Python

在仓库根目录打开 PowerShell。为了避免误用电脑上的 Anaconda，直接使用完整命令，不必先激活环境：

```powershell
.\.venv\Scripts\python.exe -m records.check_swanlab
```

成功时会显示 `Offline recording check PASSED`。检查结果保存在 `data/local_records/swanlab_setup_check.json`。

环境可重建：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r records/requirements-swanlab.txt
```

## 2. 由本人登录云端账号

双击 `records/login_swanlab.cmd`，或在仓库根目录执行：

```powershell
.\.venv\Scripts\swanlab.exe login
```

登录 SwanLab 网站，在用户设置 https://swanlab.cn/settings 获取 API Key，将它粘贴到本地登录提示中并按回车。输入内容可能不显示，这是正常现象。密钥不需要写入项目代码，也不需要发到聊天或提交到仓库。

云端登录与离线检查是两件事；离线检查成功不能证明云端账号已登录。

## 3. 团队项目与正式记录

先与组长统一云端项目名称、项目所有者和协作者。按赛题要求检查项目可见性。安装工具本身不会自动创建公开项目或自动改变项目权限。

`log_experiment(info)` 已接入 ExperimentRecorder。在记录会话内，调用方选择离线或在线模式，并传入批次、参数、评价和决策等字段。单独运行 main.py 默认写本地 JSONL。公开项目链接和正式记录要求仍需在平台联调时核验。

本次环境检查不应作为比赛要求的模型迭代次数；没有产生模型训练结果。

## 4. 离线记录与后续同步

SwanLab 的 `mode="offline"` 支持本地记录，日志完整保留后可使用 `swanlab sync` 同步到云端。不要直接把项目外层所有数据作为同步目标，应选择本次运行实际生成的日志目录。正式评测中的同步方式以组委会要求为准。

官方文档：

- https://docs.swanlab.cn/guide_cloud/general/quick-start.html
- https://docs.swanlab.cn/api/py-init.html
- https://docs.swanlab.cn/guide_cloud/experiment_track/sync-logfile.html
