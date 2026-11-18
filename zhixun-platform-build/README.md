# 三任务评测镜像

同一个 Harness SDK 1.0.2 入口支持气体分类、轴承剩余寿命预测和发动机剩余寿命预测。训练从平台指定的父检查点继续，使用平台挂载的公开数据。独立预测进程加载平台选定的检查点。

每轮通过宿主调用平台绑定的模型。模型可以读取本轮 Python 训练配置，用工具决定保留父模型或选择允许的学习率。程序校验配置后执行 CPU 续训。候选提交后，模型可以参考平台返回的测量摘要给出建议，由本地公开验证指标门控是否采纳。训练记录引用宿主返回的实际调用 ID。

从已准备好的 `zhixun-platform-build` 目录构建。构建需要可运行 Linux 容器的 Docker，且构建机需要能获取 Python 基础镜像及依赖。

```powershell
docker build --platform linux/amd64 -t zhixun-harness:1.0.2 .
docker image inspect zhixun-harness:1.0.2 --format '{{.Os}}/{{.Architecture}}'
docker run --rm zhixun-harness:1.0.2 describe
docker save -o zhixun-harness-linux-amd64.tar zhixun-harness:1.0.2
```

镜像架构应为 `linux/amd64`。`describe` 应显示协议 `contest.harness.workspace.v2`、`host_gateway_rpc`、SDK 1.0.2 和任务类型 `classification`、`regression`。构建目录只含代码、配置和官方 SDK。正式训练数据、父检查点和密钥由平台提供。

构建验证后，先上传 tar，选择状态为可用的镜像建立提交版本，在平台界面绑定允许的模型并发起一次试运行。拿到真实回执后核对 A/B/C 是否读取了平台父检查点，是否提交了候选，独立预测是否逐行返回，以及每轮结束记录的选择理由。
