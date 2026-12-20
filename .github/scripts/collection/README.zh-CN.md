# 采集系统配置与命令参考

[English](README.md) · [访问权限](#信任与访问权限) · [Daemon 配置](#daemon-配置) · [站点配置](#站点配置) · [命令与退出码](#命令与退出码) · [监控状态](#监控状态) · [任务调度](#任务调度) · [CLI 提交](#通过-simopus-cli-提交) · [工作流参数](#工作流参数) · [环境变量](#环境变量)

| 要做的事 | 对应指南 |
| --- | --- |
| 了解 `collection-daemon`、`collection-agent`、两级队列和结果回传 | [架构与职责](docs/design.md#架构与职责) · [一次采集的时序](docs/design.md#一次采集的时序) · [设计原则](docs/design.md#设计原则) |
| 部署 daemon、runner 和站点 agent | [准备 runner 主机和配置文件](docs/operations.md#准备-runner-主机) · [站点准备与自动部署](docs/operations.md#站点准备与自动部署) · [一键安装与扩缩容](docs/operations.md#一键安装与扩缩容) · [检查服务](docs/operations.md#检查服务) |
| 管理站点、控制派发或排查故障 | [增删站点](docs/operations.md#增删站点) · [暂停、中止与恢复](docs/operations.md#暂停中止与恢复) · [打开监控页](docs/operations.md#打开监控页) · [排查 NEEDS_ATTENTION](docs/operations.md#排查-needs_attention) |
| 使用或编写采集工作流 | [运行和下载](docs/workflows.md#运行和下载) · [新增工作流](docs/workflows.md#新增工作流) · [总工作流如何合并八份结果](docs/workflows.md#总工作流如何合并八份结果) · [单独合并 PerfDB](docs/workflows.md#单独合并-perfdb) |

## 信任与访问权限

Unix 套接字的文件系统权限是唯一的访问控制。能打开它的作业可以取回任意请求的结果、取消其他人的采集，或在所有站点暂停派发、中止任务。套接字应放在私有目录中。仓库 ID 和运行信息由客户端提供，因此 `trusted_repositories` 只能辅助核对来源。

Runner 标签决定作业能使用哪台主机。公开仓库批准外部贡献者的工作流前，应审查工作流及其调用的每个 Action。安装器为每个作业创建独立容器，注册密钥只留在监听进程的容器内。作业容器无法访问宿主 GPU 和 Docker 套接字。

Daemon 接受所配置源码仓库中的分支或标签，并检查完整提交 ID 能否从指定引用到达。仅存在于 fork 或 PR 专用引用中的提交不能用于采集。应限制哪些分支能执行代码，以及谁能下载产物。

产物清单记录源码版本、输入标识、软硬件版本、文件校验和及可用的工作流来源。各任务和合并输入用站点别名与执行 ID 标识来源。清单省略计算节点名、调度器作业 ID 和宿主机日志路径。

当 `GITHUB_ACTIONS=true` 时，客户端也会在进度、JSON 输出和步骤摘要中隐藏上述主机信息及站点返回的自由文本诊断。能访问套接字的作业仍可主动请求运维详情。在 daemon 主机上用 `collection-daemon status REQUEST --json` 查看实际分配，用 `collection-daemon failures REQUEST` 查看完整诊断。

## Daemon 配置

直接部署时，可用服务管理器运行 `collection-daemon serve --config /etc/collection-daemon/daemon.json`。下表列出这种方式的默认值。JSON 中的文件路径使用绝对路径。使用[安装脚本](host/install.py)时，未指定的 `data` 和 `socket` 分别指向[安装目录](docs/operations.md#检查服务)下的 `data/` 和 `run/daemon.sock`。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `data` | `/var/lib/collection-daemon` | 持久保存调度数据库、任务包、结果和备份。 |
| `socket` | `/run/collection-daemon/daemon.sock` | 客户端连接的私有 Unix 套接字。 |
| `source`、`source_id` | 必填 | Git 源码地址和随提交一起记录的稳定仓库标识。安装器要求后者采用 `owner/repository` 格式。 |
| `sites`、`default_site` | 必填 | 站点别名到站点配置的映射，以及请求未指定站点时优先尝试的别名。 |
| `profiles` | daemon 不限制名称 | 按预设名称配置可用站点、任务路由和构建配方。 |
| `profiles.*.sites` | 全部站点 | 该预设允许使用的站点。 |
| `profiles.*.routes` | 空 | 任务名到站点别名的映射。请求显式指定的路由优先。 |
| `profiles.*.recipe` | 使用预装任务包 | 隔离构建所需的配方摘要，由 `collection-daemon recipe` 计算。 |
| `defaults` | 仅含重试次数 | 请求的缺省参数。 |
| `defaults.gpu`、`defaults.framework`、`defaults.image` | 未设置 | 直接提交配置或计划时，若请求、计划和站点条目均未指定，则采用这些测量条件。镜像须获站点批准。 |
| `defaults.retries` | `1` | 每个任务的自动重试次数，取值为 `0` 到 `5`。 |
| `interval` | 30 秒 | 两轮调度之间的等待时间。Daemon 可被提前唤醒。 |
| `backup` | 启用 | 自动在数据目录下备份调度数据库。 |
| `backup.interval`、`backup.keep` | 3600 秒、48 份 | 备份间隔和最近备份的保留份数。 |
| `retention_days` | 永久保留 | 最后一次确认交付后保留结果的天数。到期删除结果，保留请求记录。 |
| `trusted_repositories` | 不限制 | 由字符串形式的数字仓库 ID 组成的列表，见[信任与访问权限](#信任与访问权限)。 |
| `isolation` | 未配置 | 构建和合并待测版本所用的隔离命令。 |
| `isolation.builder`、`isolation.merger` | 未设置 | 两条离线命令各自的参数数组。 |
| `isolation.timeout` | 1800 秒 | 每条命令的超时时间，必须是大于 60 的整数。 |

### 站点连接与调度能力

以下字段和[站点执行配置](#站点配置)写在同一条 `sites.<别名>` 记录中。远程连接严格校验 SSH 主机密钥，禁用代理转发和端口转发。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `ssh` | 本地站点 | 站点登录主机的 SSH 别名。 |
| `ssh_config` | OpenSSH 默认配置 | 客户端配置文件的绝对路径，指定专用部署密钥和已核验的主机密钥。 |
| `transfer_timeout` | 300 秒 | 通过 SSH 上传任务包或下载结果的超时时间。 |
| `nodes` | 不按节点名分配 | 允许显式选择的节点清单，也是动态选点的查询范围。 |
| `gpu` | 测量时必填 | 站点的 GPU 型号。Daemon 会排除型号不匹配的请求和任务。 |
| `framework`、`image` | 取自 `defaults` | 测量用的框架版本和镜像。站点 GPU 与默认型号不同时，应同时声明 `gpu`、`framework` 和 `image`。 |
| `features` | 空列表 | 站点支持的请求能力列表，下面三项为可选值。 |
| `direct`、`resources` | 禁用 | 分别允许直接提交配置或计划，以及覆盖批处理资源参数。 |
| `placement` | 禁用 | 启用 Slurm 实时容量查询、缓存偏好和节点控制。须提供 `nodes` 并允许查询 Slurm 容量。 |
| `max_in_flight` | 不限 | 该站点同时在途的执行次数上限。 |
| `interval` | 每轮 | 两次核对该站点任务状态的最短间隔，单位为秒。 |

### 隔离构建与合并

Daemon 在 runner 主机上启动构建器和合并器。两者从标准输入接收二进制请求，通过标准输出返回结果。每次调用都使用独立、可写、退出后销毁的工作目录。两者相互隔离，均不能访问凭据、网络、服务状态、用户主目录或容器运行时套接字。两者都要预装 wheel 的运行依赖，构建器还需 Git、uv 和 Hatchling。

使用随附的 Docker 沙箱时，`isolation.builder` 可设为 `["collection-daemon", "sandbox", "/etc/collection-daemon/sandbox.json", "builder"]`。将末项改为 `"merger"` 即为 `isolation.merger` 的配置。沙箱每次分配新的 tmpfs，并在 daemon 的超时期限前停止。

| 沙箱字段 | 默认值 | 含义 |
| --- | --- | --- |
| `runtime` | `docker` | 随附沙箱仅支持 Docker。 |
| `image` | 必填 | 按摘要固定的镜像，内含 Git 和 GNU `timeout`。 |
| `environment` | 必填 | 只读目录，内含 `bin/python`、`bin/uv`、依赖和 `builder.json`。 |
| `model_mounts` | 空 | 将作业声明的模型目录或其上级目录映射到构建主机上可读的目录。 |
| `limits` | 不限 | CPU、内存、进程数和临时存储的[资源上限](#容器资源限制)。 |

| 构建器和合并器字段 | 默认值 | 含义 |
| --- | --- | --- |
| `root` | 必填 | 沙箱内私有、可写的工作目录。 |
| `inputs` | 禁用 | 允许构建器接受直接提交的输入。 |
| `inputs.models` | 空列表 | 获准使用的模型目录或其上级目录，按作业中的容器路径填写。 |
| `profiles` | 无 | 构建器按预设名称指定固定输入、GPU、框架、镜像和模型路径。 |

### 模型路径与内容校验

作业使用测量容器内的模型路径。将该路径或其上级目录列入 `builder.json` 的 `inputs.models`，再在持有模型的站点配置 `model_mounts`。例如，`{"root":"/tmp/work","inputs":{"models":[]}}` 只接受不依赖模型的直接输入。

| 构建器能否读取模型 | 校验方式 |
| --- | --- |
| 只批准路径，未挂载模型 | 这是安装器的默认方式。任务包只记录路径，分配到的计算节点在采集前准备模型。 |
| 在沙箱中用 `model_mounts` 挂载模型 | 构建器记录内容摘要。构建主机、站点入口和每台执行节点须预先放置相同副本。站点在接收任务前及测量前后核对内容，不接受与摘要不符的副本。 |

校验会跟随符号链接。Hugging Face Hub 的快照可能链接到同一缓存中的其他目录，因此应挂载整个缓存根目录，并让作业引用其下的快照。若已记录内容摘要的副本含有指向挂载目录之外的链接，站点会拒绝它。

## 站点配置

以下字段直接写在 `sites.<别名>` 中。Daemon 在[自动部署](docs/operations.md#站点准备与自动部署)时生成私有的 `site.json`。Slurm 从选定版本的目录执行调度器保存的启动脚本。两种后端都将 `worker.log` 写入本次执行的目录。

运行时用 `--pull=missing` 获取本机缺少的镜像，只接受已批准的摘要。拉取失败时不会改用其他镜像或标签。构建、合并、采集和校验容器均以 `--network=none` 运行。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `backend` | 必填 | 选择 [direct](#direct-站点) 或 [Slurm](#slurm-站点)，取值为 `direct` 或 `slurm`。 |
| `root`、`scratch` | 必填 | `root` 是站点账号所有的规范绝对路径，组和其他用户均无写权限。`scratch` 是每次执行可写的工作区。 |
| `worker` | 随 agent 部署的启动脚本 | 仅与 daemon 同机的站点可用绝对路径指定自定义启动脚本并使用进程内适配器。 |
| `nodes` | 不指定节点 | 允许指定的节点清单。启用 `placement` 后也用于[动态选点](#slurm-动态选点)。 |
| `gpu`、`gpu_count` | 型号必填，Slurm 默认不按此字段检查容量 | GPU 型号和可用数量。direct 站点两项均必填。 |
| `images` | 空列表 | 允许执行的镜像清单，每个镜像均须固定摘要。 |
| `runtime` | `podman` | 站点容器运行时，可选 `podman` 或 `docker`。 |
| `verification_runtime` | 同 `runtime` | 恢复任务时执行校验的容器运行时。 |
| `profiles` | 不自动配置预设 | 允许的预设名称。省略时仍可使用预装的预设。 |
| `direct_inputs` | `false` | 允许接收直接提交的配置和计划。 |
| `model_mounts` | 空 | 从任务包中的模型目录或其上级目录映射到站点本地目录，按只读方式挂载。路径须为绝对路径，挂载点不能嵌套。 |
| `model_nodes` | 空 | 从模型 ID 映射到 `nodes` 中某个节点，为 Slurm 提供初始缓存位置。Worker 对同一 Hub 版本的观测优先。 |
| `model_downloads` | 禁用 | 指定下载用的 `python` 绝对路径、模型 ID 到 Hub 完整提交 ID 的映射 `snapshots`，以及可选的 `private_cache`。 |
| `scratch_lifetime` | 持久保留 | 作业结束即清理工作区时设为 `allocation`。此时若暂存结果丢失，需要人工排查。 |
| `python_overlay` | 无 | 将规范目录只读挂载到 `/collection-agent/python`，并加入 Python 搜索路径。 |
| `engine_env` | 空 | 允许调整的[测量引擎环境变量](#测量引擎)。 |
| `group_add` | 空 | 测量进程的附加用户组。Podman 的 `keep-groups` 只能单独使用。 |

只读的 SGLang ROCm 镜像若在 `/sgl-workspace/aiter/aiter/jit` 下预装了 AITER 扩展，请在 `engine_env` 中将 `AITER_JIT_DIR` 设为 `/tmp/pc/c/aiter`。启动脚本将预装模块加入 Python 搜索路径，AITER 在容器私有临时目录编译和加载缺少的扩展。若未指定目录，非 root 进程可能将扩展编译到主目录，却只在安装目录中查找。

### 模型下载与缓存

[站点准备与自动部署](docs/operations.md#站点准备与自动部署)列出 Python 环境和令牌要求。[站点配置示例](docs/operations.md#准备-runner-主机)说明 AAC 的缓存挂载、Flash 和 Kimi 版本选择。站点 Python 的包目录和令牌都应放在容器挂载范围之外。

下面是 `model_downloads` 的示例值。

```json
{
  "python": "/opt/collection/hub/bin/python",
  "snapshots": {
    "deepseek-ai/DeepSeek-V4.1-Flash": "314113f8a7dadb388215396ba5fbee2c610a04d6"
  }
}
```

对[只记录模型路径](#模型路径与内容校验)的任务，只有读取训练权重时才允许下载。下载前，模型 ID、快照路径和提交 ID 必须同时匹配站点策略。分配到的节点先复用本地文件，再由隔离的下载客户端补齐缺少的权重。采集容器只读访问这些文件。

共享 Hub 缓存只读时，将 `private_cache` 设为节点本地的绝对路径，其父目录须已存在且为私有目录。Worker 先查共享快照，确实缺少所需权重时才创建权限为 `0700` 的私有目录。同一节点的并发分片共用同一模型仓库的下载。Worker 将该仓库只读挂到原容器路径。若 Hub 跨仓库保存文件，还会只读挂载同级的 `blobs` 目录，让两层相对符号链接都能解析。调度器参考两处缓存的观测结果。

Flash 的 `server_prompt` 只读取 `/models/DeepSeek-V4.1-Flash` 下的 `config.json`、`tokenizer.json` 和 `tokenizer_config.json`。这三个文件须和 TP2、TP4 使用同一版本，可放在各节点都能访问的共享存储上。若需固定文件内容，可将该目录也挂到构建沙箱。

### direct 站点

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `isolated` | 必填 | 专用机器设为 `true`，多人共享的机器设为 `false`。 |
| `direct_node`、`devices` | 两类机器均必填 | 本地节点标识和分配给站点的设备路径列表。 |
| `idle_check` | 共享站点使用随 agent 部署的设备检查程序 | 可改为站点可执行文件的绝对路径。检查程序接收候选设备路径。 |
| `minutes` | 不限 | 一次采集的最长运行时间，单位为分钟。校验最多运行两分钟。 |

共享站点的测量和恢复均须使用 Docker。`devices` 需包含 `/dev/kfd`，并为 `gpu_count` 中的每张卡列出一个 render 设备。每个站点同时只测一个任务。独立运行的 worker 在测量前持有执行槽锁，按列表顺序选择足够的空闲设备，测量进程只能看到选中的设备。

检查程序退出码为 `0` 表示空闲，`1` 表示忙碌，其他值表示出错。空闲设备不足或扫描超时时，本次执行继续等待，直至设备空闲或任务取消。[allocated-devices.py](allocated-devices.py) 对指定设备采样三次，检查引擎活动、KFD 队列、各进程显存占用，以及是否有至少 1 GiB 无法归属的显存。扫描本身不会预留 GPU。

### Slurm 站点

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `account`、`partition`、`qos`、`reservation` | 调度器默认值 | 计费账号、GPU 分区、服务等级和预约。 |
| `minutes`、`mem`、`cpus_per_task` | 调度器默认值 | GPU 作业的运行时限、内存和 CPU 数。 |
| `mem_per_gpu`、`cpus_per_gpu` | 未设置 | 分别代替 `mem`、`cpus_per_task`，按 GPU 数倍增。请求指定内存或 CPU 时，仅覆盖对应项。 |
| `gpu_gres_type` | 不指定类型 | 申请 GPU 时随数量一起传给 Slurm 的类型。 |
| `placeholder_job` | 禁用 | 提交新作业时保证自动让位的占位作业全名。识别条件见 [AAC 配置](docs/operations.md#准备-runner-主机)。真实作业和异常节点仍按原状态计入。 |
| `whole_node` | `false` | 要求申请的 GPU 数等于节点容量，并申请独占节点。 |
| `overrides` | 无 | 允许请求指定的分区、预约清单，以及时长、内存和 CPU 上限。 |
| `scontrol_status` | `false` | 记账记录缺失且控制器仍保留作业时，向控制器查询状态。 |
| `inherit_slurm_cgroup` | `false` | 让非 root 模式的 Podman 留在已分配的 cgroup 中并校验其身份。 |
| `verify_rocm_devices` | `false` | 检查 KFD 和分配的 render 设备数量是否准确。 |

### 主机测量

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `host_measurement`、`host_gpu_visible` | `false` | 在可见 GPU 的环境中进行 CPU 测量时，两项都须为 `true`。 |
| `host_cpus`、`host_numa` | 未设置 | 固定使用的 CPU 列表和 NUMA 节点。 |
| `host_cpu_count` | 使用固定分配 | 在同一 NUMA 节点内动态选择指定数量的 CPU。要求使用 Slurm、Podman 并继承 cgroup。 |
| `host_cpus_per_task` | `host_cpu_count` | 为动态选核申请的 CPU 数。 |
| `host_partition` | 在 Slurm 上做主机测量时必填 | CPU 测量使用的分区。 |
| `host_gpus` | 不申请 | 设为 `1` 时为主机测量申请一张可见的 GPU。 |

### 容器资源限制

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `limits.tmpfs` | 运行时默认值 | 限制只读根文件系统上可写的 `/tmp` 大小。运行时可能默认分配宿主内存的一半。 |
| `limits.cpus`、`limits.pids` | 不限 | direct 站点和 Docker 沙箱的 CPU 及进程数上限。 |
| `limits.memory` | 不限 | direct 站点和 Docker 沙箱的内存上限。 |
| `shm_size` | `8g` | 站点容器的共享内存大小，设为 `null` 时由运行时决定。Podman 使用独立的可写挂载。 |

只有显式设置的 `limits` 项才会施加额外限制。direct 站点的内存用量包括临时文件系统、共享内存和采集进程已读取的权重所占的内存页。Slurm 站点的 CPU 和内存由调度器限制，`limits` 中只有 `limits.tmpfs` 生效。

## 命令与退出码

用 `collection-daemon COMMAND --help` 查看参数。`submit` 和 `collect` 都要用 `--simopus-revision` 指定源码提交，并在 `--config`（作业配置）、`--plan`（完整计划）和 `--profile`（获准的预设）中选择一项。

| 子命令 | 默认值或必填项 | 用途 |
| --- | --- | --- |
| `serve` | `/etc/collection-daemon/daemon.json` | 按配置启动 daemon。 |
| `submit` | 必填 `--request` | 提交请求，识别相同的重复提交。 |
| `collect` | 自动生成请求 ID，每 30 秒轮询 | 提交、等待并取回结果到 `--output` 目录。 |
| `collector-run` | 自动生成请求 ID，连接宽限期 30 秒 | 处理 [SimOpus CLI 转交的请求](#通过-simopus-cli-提交)。 |
| `status` | 全部请求 | 查询进度，`--json` 显示详情。 |
| `wait` | 每 30 秒轮询，无时限 | 等待指定请求有结果、失败、取消或客户端超时。 |
| `failures` | 全部请求 | 查看失败和运维诊断，见[排查 NEEDS_ATTENTION](docs/operations.md#排查-needs_attention)。 |
| `fetch` | 必填 `--output`，指定新目录 | 下载文件并校验大小和摘要。 |
| `confirm` | 必填 `--artifact` | 保存结果后登记交付信息。 |
| `retry` | 原站点 | 给出请求、任务和上次执行 ID，可指定节点或换站。 |
| `reroute` | 所有符合条件的任务 | 将未启动的任务转到 `--site` 指定的站点。 |
| `cancel` | 整个请求 | 撤销请求。同时提供 `--task` 和 `--attempt` 可仅撤销一次执行。 |
| `sites` | 全部站点 | 用 `--json` 查看全局和各站点的暂停状态、在途和排队任务、待确认的中止数。 |
| `nodes` | 必填站点别名 | 查询节点排除情况、调度容量和缓存位置。`--json` 补充版本与时间戳。 |
| `exclude`、`include` | 必填站点及一个或多个节点 | 批量停用或重新启用节点，见[节点控制](#节点控制)。 |
| `pause` | 全部站点 | 暂停派发，保留已提交的作业。范围见[站点控制](docs/operations.md#暂停中止与恢复)。 |
| `resume` | 全部站点 | 恢复派发并将可恢复的中止任务重新排队。 |
| `abort` | 全部站点，等待 480 秒 | 暂停派发并请求停止排队和运行中的作业，见[中止确认](#中止确认)。 |
| `backup` | 配置路径同 `serve` | 将调度数据库的一致性副本写入新文件。 |
| `dashboard` | `127.0.0.1:8765` | 启动两级队列的[只读监控页](#监控状态)。 |
| `recipe` | 必填配置文件和预设名 | 计算构建配方摘要。 |
| `builder`、`merger` | 每次处理一个请求 | 在隔离环境中构建任务包或合并数据库。 |
| `sandbox` | 必填配置文件和角色 | 在随附的离线 Docker 沙箱中启动 `builder` 或 `merger`。 |

### 站点命令

在站点部署目录用 `./collection-agent COMMAND --help` 查看参数。每条命令的首个位置参数都是同目录的 `site.json`，无需访问 daemon 套接字。

| 命令 | 配置文件之后的参数 | 用途 |
| --- | --- | --- |
| `collection-agent serve` | 无 | 通过标准输入和输出处理一次 daemon 请求。 |
| `collection-agent work` | `ATTEMPT` | 由启动脚本调用，在计算节点执行指定任务。 |
| `collection-agent prime-models` | 无 | 在作业开始前计算所有配置挂载中已审查模型副本的摘要。 |
| `collection-agent attest` | `ATTEMPT DECISION EVIDENCE` | 核查调度器和工作区后，记录未提交（`not-submitted`）或已丢失（`lost`）的结论与证据。 |

### 客户端退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功。等待结束时请求已就绪或已交付也算成功。 |
| `1` | 请求被拒、本地错误或采集需要人工处理。 |
| `2` | 请求已取消或命令参数语法错误。 |
| `3` | `collector-run` 未找到 daemon，调用方转为本机采集。 |
| `69` | 无法连接 daemon。 |
| `75` | 等待结果或中止确认超时，daemon 仍在跟踪任务。 |

## 监控状态

启动、SSH 转发、刷新频率和 HTTP 接口见[打开监控页](docs/operations.md#打开监控页)。监控进程需要读取调度数据库及其 SQLite 辅助文件的权限。默认从 daemon 配置中读取数据目录和站点信息，`--db PATH` 可指定其他数据库或备份，`--port` 可改端口。

平铺视图支持跨请求搜索。页面根据[数据库快照](docs/design.md#架构与职责)和站点设置推断等待原因。`/api/status` 返回的 `status` 是记录在库中的状态，`submission_stage` 是供页面展示的阶段，取值如下。

| 展示阶段 | 含义 |
| --- | --- |
| `NOT_SUBMITTED` | 等待派发。 |
| `DISPATCHING` | Daemon 已登记本次执行，可能已经发往站点。 |
| `SITE_WAITING` | 站点正在等待可用的执行槽。 |
| `SLURM_QUEUED` | Slurm 已接收作业，尚未启动。 |
| `RUNNING` | 站点报告任务正在执行。 |
| `FINALIZING` | 等待封存或取回结果。 |
| `COMPLETED` | Daemon 已接收任务结果。 |
| `ATTENTION` | 需要人工排查。 |
| `ABORTING` | 已请求停止，正在等待站点确认。 |
| `ABORTED` | 本次执行异常中止，任务等待恢复派发。 |
| `CANCELLED` | 任务已取消。 |

## 任务调度

### 拆分与估时

[调整队列 B 的拆分粒度](docs/operations.md#调整队列-b-的拆分粒度)列出了拆分阈值、候选分片数、均衡标准和任务总数上限。[规划器](daemon/helpers/planner.py)按实际需要的 GPU 数分组。同一张量并行度或同一采集项的测点，所需 GPU 数也可能不同。

- 按 GPU 数从多到少拆分和派发，常见顺序为 8、4、2、1 卡。只有 4 卡和 2 卡组可能继续拆分。测点不足或剩余任务名额不够时保留整组。先选满足均衡标准的最小分片数，均不满足时选最长与最短耗时比最小的方案。
- 一个任务对应一个站点作业，内部依次启动进程、引擎或服务。每个分片独立加载模型，按原测量顺序取连续的测点。引擎可复用同一请求的提示词，只需预填充到本分片用到的最长前缀。每个引擎只能使用一种张量并行度，包含多种并行度的作业须分开测量。
- 启动引擎或服务按 330 秒估算，每个测点另计 12 秒。其他进程启动按 30 秒、每个测点按 1 秒估算。引擎每新增预填充 40,000 个 token 另计 1 秒。估时用于拆分和排序，不限定实际运行时长。

任务名 `02-2gpu-1of4-deepseek-v4-1-flash-dspark_segments` 中，`02` 表示作业中的第三个任务，`2gpu-1of4` 表示两卡组的四个分片中的第一片。

拆分校验会比对原计划的全部测点和启动条件，允许各分片使用对应的引擎并行度。校验未通过或只生成一个任务时，按原输入整体执行。执行完成且来源与数据库完整性校验通过后，即使没有测量行也会交付数据库。覆盖率和耗时告警不改变任务状态，也不消耗重试次数。数据保留规则见[设计原则](docs/design.md#设计原则)。

### 选择站点

请求显式指定的站点、节点或任务路由优先。其余直接提交的配置或计划先尝试 `default_site`，再按配置顺序尝试支持相应功能且 GPU 型号匹配的站点。

Daemon 使用指定提交的 SimOpus 和候选站点的 `gpu`、`framework`、`image` 逐一规划。首个能生成计划的站点接收整个请求及其全部任务。若没有可用方案，请求会列出各站点的拒绝原因，等待[人工排查](docs/operations.md#排查-needs_attention)。未指定节点且未启用动态选点时，由站点调度器选择节点。

### Slurm 动态选点

在站点的 `features` 中加入 `placement` 并配置 `nodes`。节点排除由 daemon 管理，启动脚本中不要写死排除列表。

1. Agent 查询节点状态、GPU、CPU、内存和分区归属。计算资源需求时使用生成 Slurm 提交参数的同一套规则，包括请求覆盖项和主机测量所需的可见 GPU。
2. Daemon 按本轮容量快照计算每次选点后各节点的剩余资源。查询失败时等下一轮再试。如果实际分配前资源被占用，作业仍可能在 Slurm 中排队。
3. 所有启用的节点都暂时没有余量时，若站点有已核验的固定节点预约，daemon 可将作业交给 Slurm，在任一容量足够的启用节点上排队。这样整机作业也能进入调度队列，避免小作业持续占用刚释放的 GPU。

报告容量和接收作业前，站点都要确认预约有效且节点集合与配置完全一致。站点向 Slurm 传递排除列表，并在 worker 启动前复核实际节点。排队期间由 Slurm 检查节点健康状况。无法核验预约、请求指定节点或覆盖预约时，daemon 等待匹配的节点空闲。

权重缓存的选点顺序见[一次采集的时序](docs/design.md#一次采集的时序)。Worker 在测量前报告获准版本在本地是否可用。报告和 `model_nodes` 都只提供建议，采集时仍检查实际文件。仅读取配置或分词器的任务可优先选择已有这些文件的节点。无需任何模型文件的任务没有节点偏好。

### 节点控制

节点命令示例见[暂停、中止与恢复](docs/operations.md#暂停中止与恢复)。排除列表跨重启保留。Daemon 在登记执行意图和实际发送前各检查一次。显式指定的节点被排除时，任务会等待该节点重新启用。排除所有节点会阻止向该站点派发新任务。

### 中止确认

[暂停、中止与恢复](docs/operations.md#暂停中止与恢复)说明全局和单站控制的范围、状态变化及恢复行为。[控制和恢复](docs/design.md#控制和恢复)说明暂停期间如何接收新请求。

`abort` 在同一事务中记录暂停状态和全部停止请求。调用 `scancel` 前逐一核对 Slurm 作业与本次执行的绑定关系。direct 站点撤回等待执行槽的任务，worker 在准备权重、等待空闲 GPU 和采集期间检查取消文件。已完成的测量继续封存和交付。

用 `--timeout SECONDS` 指定等待确认的秒数，`--timeout 0` 只登记中止请求并检查一次。站点暂时不可达时，daemon 持续核对，原请求保持活动，工作流可以继续等待。确认中止后，执行历史保留 `ABORTED` 记录。重复执行 `resume` 不会重复启动同一任务。

## 通过 SimOpus CLI 提交

当 `SIMOPUS_COLLECTION_SOCKET` 指向 daemon 套接字且 `collection-daemon` 在 `PATH` 中时，`simopus collector --run` 通过 `collector-run` 提交。试运行和 `--help` 始终在调用端执行。

- **输入**。用 `--config` 或 `--plan` 指定作业，用 `--perfdb-dir` 或 `SIMOPUS_PERFDB_DIR` 指定结果目录。其他采集参数写进作业文件。客户端会指出不支持的命令行选项并返回 `2`。作业文件的主名只保留英文字母、数字、`_` 和 `-`，其他连续字符统一替换为一个 `-`。
- **版本和请求**。请求固定到调用端 SimOpus 的提交。在 Actions 中，该提交必须能从本次运行的分支或标签到达，其他情况下默认从 `main` 核验。同一次工作流运行中，参数完全相同的作业共用一个请求。中断和重跑行为见[运行和下载](docs/workflows.md#运行和下载)。需要人工处理时，先由运维人员[排查并重试](docs/operations.md#排查-needs_attention)，再重跑工作流作业。
- **输出**。使用新目录或没有运行记录的 PerfDB。客户端不会覆盖已有的其他采集结果。交付的[文件清单与数据库](docs/design.md#一次采集的时序)写入指定目录后，标准输出最后一行是包含 `status`、`request` 和 `files` 的 JSON 对象。交付单个 PerfDB 时还包含 `database`。调用方负责保存或上传文件，在 `retention_days` 保留期内可重新取回。

若宽限期内 daemon 没有响应，`collector-run` 返回 `3`，SimOpus CLI 会转为本机采集。应让使用套接字的作业看不到宿主 GPU，以免 daemon 故障时与站点任务争用设备。

## 工作流参数

[新增工作流](docs/workflows.md#新增工作流)给出了调用 [collect.yml](../../workflows/collect.yml) 的示例及 `config`、`plan` 和 `runner` 的用法。调用方需要 `contents: read` 权限。GitHub 会记录步骤环境，输入按公开信息处理。使用站点别名，将节点、分区和预约留在站点配置或运维 CLI 中。

共享工作流用 `python3` 执行检出提交的 SimOpus CLI，runner 环境需要 Python、Git 和 SimOpus 依赖。使用 daemon 时，站点提供初始数据库，runner 无需 GPU 和测量框架。独立运行时，runner 需要完整采集环境，工作流会准备空数据库。若采集步骤失败但已写入本地 PerfDB，仍会上传现有文件并保留失败状态。

以下可选输入仅在使用 daemon 时生效。留空时由 daemon 和站点策略决定，具体传递方式见[客户端与工作流环境变量](#客户端与工作流)。

| 输入 | 含义 |
| --- | --- |
| `site` | 所有任务使用的站点别名。 |
| `gpu`、`framework`、`image` | GPU 型号、框架版本和已批准的容器镜像。 |
| `cpus`、`mem`、`minutes` | 每个站点作业的 CPU 数、内存和运行时限。 |
| `retries` | 每个任务的自动重试次数。 |

[总工作流](docs/workflows.md#总工作流如何合并八份结果)的一个子作业失败时，其余作业继续运行。[单独合并 PerfDB](docs/workflows.md#单独合并-perfdb)的通用模式也保留失败运行和 SDK 运行。

三个手动控制工作流均无输入参数，使用 runner 主机上与 daemon 同版本的客户端。各命令对在途任务的影响见[暂停、中止与恢复](docs/operations.md#暂停中止与恢复)。

| 工作流 | 调用的命令 |
| --- | --- |
| [collection-daemon-abort](../../workflows/collection-daemon-abort.yml) | `collection-daemon abort` |
| [collection-daemon-pause](../../workflows/collection-daemon-pause.yml) | `collection-daemon pause` |
| [collection-daemon-resume](../../workflows/collection-daemon-resume.yml) | `collection-daemon resume` |

## 环境变量

### 客户端与工作流

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `SIMOPUS_COLLECTION_SOCKET` | daemon 默认套接字 | 客户端连接地址，`--socket` 优先。设置此变量会让 `simopus collector --run` 尝试联系 daemon。 |
| `SIMOPUS_COLLECTION_SITE` | 由 daemon 选择 | `collector-run` 请求的 `site`。 |
| `SIMOPUS_COLLECTION_GPU`、`SIMOPUS_COLLECTION_FRAMEWORK`、`SIMOPUS_COLLECTION_IMAGE` | 站点配置 | 对应 `gpu`、`framework`、`image`。 |
| `SIMOPUS_COLLECTION_CPUS`、`SIMOPUS_COLLECTION_MEM`、`SIMOPUS_COLLECTION_MINUTES` | 站点配置 | 对应 `cpus`、`mem`、`minutes`。 |
| `SIMOPUS_COLLECTION_RETRIES` | daemon 配置 | 对应 `retries`。 |
| `SIMOPUS_COLLECTION_WAIT_SECONDS` | 无时限 | `collector-run` 等待结果的最长秒数，超时返回 `75`。 |
| `SIMOPUS_COLLECTION_IN_CONFIG`、`SIMOPUS_COLLECTION_IN_PLAN`、`SIMOPUS_COLLECTION_IN_RUNNER` | 由 `collect.yml` 设置 | 传给 shell 步骤的 `config`、`plan`、`runner` 输入。 |
| `SIMOPUS_COLLECTION_RESULT`、`SIMOPUS_COLLECTION_ARTIFACT`、`SIMOPUS_COLLECTION_ARTIFACT_URL` | 由工作流设置 | 单项采集或总工作流合并后的结果目录、产物名和产物链接。 |

### 执行环境与存储

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `SIMOPUS_COLLECTION_DEVICES` | 空 | Slurm 启动脚本设置的设备路径列表，以逗号分隔。 |
| `SIMOPUS_COLLECTION_MODEL_HASH_WORKERS` | `1` | 并行计算模型摘要的线程数，范围为 1 到 32，受 CPU 亲和性限制。 |
| `SIMOPUS_COLLECTION_TIMEOUT` | 1800 秒 | 传给离线命令的隔离执行时限。 |
| `SIMOPUS_COLLECTION_SOURCE` | 未设置 | 集成测试使用的完整 Git 克隆。 |
| `SIMOPUS_PERFDB_DIR` | worker 内为 `/collection-agent/work` | 本次执行的数据库目录。构建器和合并器使用任务包根目录。`collector-run` 未指定输出目录时交付到此处。 |
| `SIMOPUS_SCRATCH_DIR`、`SIMOPUS_CACHE_DIR` | `/tmp/pc/s`、`/tmp/pc/c` | Worker 的临时工作目录和缓存目录。 |
| `PATH`、`HOME`、`USER`、`LOGNAME` | 沿用宿主机已有值 | 独立运行的 worker 使用的命令搜索路径和账号信息。 |
| `XDG_RUNTIME_DIR`、`TMPDIR` | 沿用宿主机已有值 | Worker 的会话运行目录和临时目录。 |
| `DOCKER_HOST`、`CONTAINER_HOST` | 运行时默认值 | 宿主机上 Docker 和 Podman 的连接地址。 |
| `SLURMD_NODENAME` | Slurm 节点名 | 标识缓存报告对应的计算节点。 |
| `SLURM_JOB_ID` | 未设置 | 启动脚本、worker 和 cgroup 校验使用的作业分配标识。 |
| `SLURM_JOB_GPUS`、`SLURM_STEP_GPUS` | 未设置 | Slurm 为作业和作业步骤分配的物理 GPU 编号。 |
| `ROCR_VISIBLE_DEVICES`、`HIP_VISIBLE_DEVICES` | 未设置 | 运行时的设备可见性掩码，须与实际分配一致。 |

### 测量引擎

| `engine_env` 变量 | 默认值 | 允许的设置 |
| --- | --- | --- |
| `SGLANG_SET_CPU_AFFINITY` | 不覆盖 | `0`，关闭 SGLang 的 CPU 亲和性设置。 |
| `AITER_JIT_DIR` | 不覆盖 | `/tmp/pc/c/aiter`，用于[只读 SGLang 镜像](#站点配置)。 |
| `GLOO_SOCKET_IFNAME`、`NCCL_SOCKET_IFNAME` | 不覆盖 | `lo`，使用回环接口。 |
| `MAX_JOBS` | 不覆盖 | 1 到 32，限制引擎编译的并行任务数。 |

### Runner 和 GitHub Actions

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `NOTIFY_SOCKET` | 由 systemd 设置 | Runner 服务用来报告就绪状态的本地套接字。 |
| `ACTIONS_RUNNER_INPUT_TOKEN` | 仅在注册时设置 | 在一次性容器中传给 GitHub runner 配置程序的短期令牌。 |
| `GITHUB_ACTIONS` | 未设置 | 值为 `true` 时启用[工作流输出和来源记录](#信任与访问权限)。 |
| `GITHUB_REPOSITORY`、`GITHUB_REPOSITORY_ID` | 未设置 | 来源仓库名和数字 ID。 |
| `GITHUB_RUN_ID`、`GITHUB_RUN_ATTEMPT` | 未设置 | 提交和交付时记录的工作流运行 ID 和运行尝试序号。 |
| `GITHUB_REF`、`GITHUB_SHA` | 未设置 | 工作流运行的 Git 引用和提交。 |
| `GITHUB_ACTOR`、`GITHUB_WORKFLOW` | 未设置 | 发起人和工作流名称。 |
| `GITHUB_OUTPUT`、`GITHUB_STEP_SUMMARY` | 未设置 | 分别接收等待状态和公开步骤摘要的文件。 |
