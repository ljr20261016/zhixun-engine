# 三任务评测镜像

同一个 Harness SDK 1.0.2 入口支持气体分类、轴承剩余寿命预测和发动机剩余寿命预测。训练从平台指定的父检查点继续，使用平台挂载的公开数据。独立预测进程加载平台选定的检查点。

镜像内部的三个数据集模块使用下划线包名和显式导入。训练入口检查父产物声明中的 `checkpoint.npz`，调用 SDK 的 `rnd.parent.path("checkpoint.npz")` 获取文件并核对文件及轮次摘要。轮次摘要支持带 `sha256:` 前缀和纯十六进制两种形式。

每轮通过宿主调用平台绑定的模型。模型可以读取本轮 Python 训练配置，用工具决定保留父模型或选择允许的学习率。程序校验配置后执行 CPU 续训。候选提交后，模型可以参考平台返回的测量摘要给出建议，由本地公开验证指标门控是否采纳。训练记录引用宿主返回的实际调用 ID。

运行 `prepare_image.py` 生成新的镜像构建目录，其中原始公开包的文件名与镜像内部的 Python 包名分别映射到 A、B、C。进入新目录构建。构建需要可运行 Linux 容器的 Docker，且构建机需要能获取 Python 基础镜像及依赖。

```powershell
docker build --platform linux/amd64 -t zhixun-harness:1.0.2 .
docker image inspect zhixun-harness:1.0.2 --format '{{.Os}}/{{.Architecture}}'
docker run --rm zhixun-harness:1.0.2 describe
docker save -o zhixun-harness-linux-amd64.tar zhixun-harness:1.0.2
```

镜像架构应为 `linux/amd64`。`describe` 应显示协议 `contest.harness.workspace.v2`、`host_gateway_rpc`、SDK 1.0.2 和任务类型 `classification`、`regression`。构建目录只含代码、配置和官方 SDK。正式训练数据、父检查点和密钥由平台提供。

构建验证后，先上传 tar，选择状态为可用的镜像建立提交版本，在平台界面绑定允许的模型并发起一次试运行。拿到真实回执后核对 A/B/C 是否读取了平台父检查点，是否提交了候选，独立预测是否逐行返回，以及每轮结束记录的选择理由。

## 2026-11-25 正式送评源码

对应试运行 f37e483d…，送评归档 SHA-256 为 160e600400ae491d8f62ca732a8c8c5bba41024d70d17020908f40ca7f5e973c。此摘要用于检查原 tar；重新构建的归档字节可能不同。

从仓库根目录运行以下 PowerShell 命令。先将三个官方开发包分别解压至 baseline/cpu-a-guide-20261110-v1、baseline/cpu-b-rul-20261110-v1、baseline/cpu-c-guide-20261110-v1，并准备官方 SDK 1.0.2 原始归档和解压目录。下面两个 SDK 路径按实际位置填写。

```powershell
python platform_submission/prepare_image.py build-formal <SDK原始tar.gz路径> <包含pyproject.toml的SDK解压目录>
docker build --platform linux/amd64 -t zhixun-formal:20261125 build-formal
docker run --rm zhixun-formal:20261125 describe
$checks = (Resolve-Path platform_submission).Path
$data = (Resolve-Path baseline).Path
foreach ($task in 'A','B','C') {
    docker run --rm --network none --tmpfs /previous:rw,mode=0700,uid=65534,gid=65534 --mount "type=bind,source=$checks,target=/smoke,readonly" --mount "type=bind,source=$data,target=/data,readonly" -e PYTHONPATH=/app --entrypoint python3 zhixun-formal:20261125 /smoke/v6-entry-replay.py $task /app /data
    if ($LASTEXITCODE -ne 0) { throw "回放失败：$task" }
}
```

容器内回放使用模拟的大模型回复和公开数据，覆盖每个任务十轮及独立预测。真实模型回复及正式成绩由比赛平台产生。
