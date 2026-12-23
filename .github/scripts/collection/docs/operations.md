# 采集系统运维手册

在 **runner 主机** 安装 `collection-daemon` 和 GitHub Actions runner。Daemon 通过 SSH 自动部署并调用站点的 `collection-agent`。运维命令默认在 runner 主机的服务账号下执行。

[系统设计](design.md) · [工作流指南](workflows.md) · [全部命令与配置](../README.zh-CN.md)

## 站点准备与自动部署

先由站点管理员准备以下资源，无需在站点检出仓库、安装 agent 或启动常驻服务。

| 位置 | 需要准备的条件 |
| --- | --- |
| 站点入口 | 专用账号、已核验的 SSH 主机密钥和允许执行 Python 的登录权限。登录节点和计算节点均需 GNU `env` 与指向 Python 3.12 的 `python3`。只允许固定旧命令的 SSH 密钥无法完成首次部署。 |
| 存储 | 私有、可写、可执行的绝对路径 `root`，各站点独立。Slurm 登录节点和计算节点应以相同路径访问它。另提供计算节点可写的 `scratch`。 |
| 调度与运行环境 | Slurm 账号有权运行 `sbatch`、`squeue`、`sacct`、`scontrol`、`scancel`。计算节点有 ROCm 设备权限、可用的 Podman 或 Docker，以及拉取已批准镜像的网络和空间。恢复校验所在主机也需容器运行时。使用 [direct 站点](../README.zh-CN.md#direct-站点)时配置节点、设备、共享或独占策略。 |
| 模型 | 配置容器路径到宿主目录的映射。需要补下载时，提供装有已审查 SimOpus 和 `huggingface_hub` 的站点 Python、已批准的模型提交及站点账号保存的 Hugging Face 令牌。只读缓存可加 `private_cache`。只读配置或分词器的任务须提前放好所需小文件。 |

首次联系站点时，daemon 将自己安装版本中的 agent、启动脚本、设备工具和站点策略上传到私有临时目录。站点核验文件和启动能力后，原子发布到 `root/agents/<摘要>`。重复请求复用已验证版本。缺失或损坏时自动修复，代码或策略变化时部署新版本。旧任务仍使用提交时的版本，运行期间保留旧目录。

## 准备 runner 主机

使用独立的 Linux x86-64 非 root 账号，准备 Python 3.12、Git、OpenSSH、Docker 20.10 以上、systemd 用户服务和 `loginctl`。确认用户服务也有访问 Docker 的权限。主机须能访问 GitHub、镜像仓库和 Python 包源。用具备仓库 runner 管理权限的 `gh` 登录，或准备权限为 `0600` 的短期 runner 注册令牌文件。

**套接字访问权等于全部运维权限。** 只允许可信工作流使用这两个 runner 池。把配置、部署私钥和注册凭据放在工作流检出目录之外，站点令牌保留在站点账号下。

在 `~/.config/collection-daemon/daemon.json` 保存私有配置，权限设为 `0600`。下面是一个 Slurm 站点的起点。替换 SSH 别名、主机路径、节点清单、实际软件版本与镜像摘要。`source_id` 使用 GitHub 的 `所有者/仓库名`，并与工作流来源一致。

```json
{
  "source": "https://github.com/ROCm/SimOpus.git",
  "source_id": "ROCm/SimOpus",
  "default_site": "cluster",
  "sites": {
    "cluster": {
      "ssh": "cluster-login",
      "ssh_config": "/etc/collection-daemon/ssh_config",
      "backend": "slurm",
      "root": "/shared/collection/cluster",
      "scratch": "/local/collection",
      "nodes": ["node1", "node2"],
      "features": ["direct", "placement"],
      "direct_inputs": true,
      "gpu": "mi355x",
      "framework": "0.5.22.dev20261029+g1ab008f5b0",
      "image": "docker.io/lmsysorg/sglang-rocm@sha256:45607cdf504132c5c3529092ffbdbd65478013a97ae8fbef99dde6cf4cddd3a0",
      "images": ["docker.io/lmsysorg/sglang-rocm@sha256:45607cdf504132c5c3529092ffbdbd65478013a97ae8fbef99dde6cf4cddd3a0"],
      "model_mounts": {"/models/hub": "/media/NVME/enroot/models"}
    }
  }
}
```

- `direct` 功能允许直接提交作业配置或计划，`backend` 决定执行方式。示例使用默认 Podman 和调度器默认资源。按站点补全[分区、预约和资源策略](../README.zh-CN.md#slurm-站点)。AAC 的每台计算节点使用各自的模型缓存。仅在保证占位作业自动让位的站点添加 `"placeholder_job": "GPUFILL"`。Agent 只计回可核实的单节点占用，不主动取消占位作业。
- 采集 Flash 和 Kimi 真实权重时，按[模型策略](../README.zh-CN.md#模型下载与缓存)在 `model_downloads.snapshots` 中填写与对应 [YAML](../../../config/collector/) 一致的完整提交，并配置 `model_downloads.python`。Flash `server_prompt` 另需映射 `/models/DeepSeek-V4.1-Flash` 下的配置和分词器文件，并启用[主机测量策略](../README.zh-CN.md#主机测量)。它不会触发权重下载。

## 一键安装与扩缩容

在已审查版本的仓库根目录执行一次。下例显式写出默认数量。

```sh
config="$HOME/.config/collection-daemon/daemon.json"
.github/scripts/collection/host/install.py --config "$config" \
  --wait-runners 10 --short-runners 1
```

[安装脚本](../host/install.py)检查并尝试启用当前账号的 linger，下载并校验 Actions runner，准备隔离构建环境，注册缺少的实例，安装和启动用户服务。它检查 daemon 的套接字和容器访问能力，再等待各 runner 开始监听。若主机策略不允许启用 linger，请管理员按报错中的 `loginctl enable-linger` 命令为该账号启用。

| 标签 | 默认数量 | 职责 |
| --- | ---: | --- |
| `collection-wait` | 10 | 提交采集、等待 daemon 交付、上传单项产物。每个实例一次运行一个 job。 |
| `collection-short` | 1 | 执行全局控制工作流和总工作流的合并步骤。 |

- 无 `gh` 时追加 `--token-file /私有目录/注册令牌`。注册失败时检查令牌、网络及 GitHub **Settings → Actions → Runners** 的同名记录。确认归属和离线状态后再处理失效记录，脚本不会替换其他主机的 runner。
- 改变数量后重跑同一命令即可，每类都可以设为 `0`。缩容时空闲实例退出，忙碌实例做完当前作业再退出。保留本地注册信息以便扩容。升级时使用新版本仓库重跑。安装器关闭 runner 自更新，需随 GitHub 的版本要求更新脚本固定的版本与校验值。
- 从旧服务迁移前暂停派发，等已提交作业完成并备份调度数据库。保留原 `data` 和站点 `root`，停用旧服务，使用独立的套接字目录。SSH 站点删除旧 `gateway` 和 `worker` 设置。避免两个 daemon 同时管理同一组任务。

### 检查服务

默认安装目录为 `~/.local/share/collection-daemon`。后续示例沿用下列环境变量。自定义 `socket` 时，使用安装脚本输出的路径。

```sh
root="$HOME/.local/share/collection-daemon"
export PATH="$root/current/code:$PATH"
export SIMOPUS_COLLECTION_SOCKET="$root/run/daemon.sock"
systemctl --user status collection-daemon.service
systemctl --user list-units 'collection-runner@*'
collection-daemon sites --json
collection-daemon nodes cluster --json
```

`nodes` 适用于开启 `placement` 的 Slurm 站点，会触发自动部署和容量查询。检查每个节点的 `capacity` 是否有值。为空时查看 `journalctl --user -u collection-daemon.service`，依次排查 SSH 主机密钥、非交互登录的 `PATH`、目录权限和 Slurm 查询。GitHub 页面应显示预期数量和标签的在线 runner。

## 增删站点

配置在服务启动时读取。修改原始 `daemon.json` 后，从已审查的仓库重跑安装命令，沿用需要的 runner 数量。

- **增加**。在 `sites` 中增加唯一别名，完成[站点准备](#站点准备与自动部署)。安装后用 `sites --json` 核对，启用选点的站点再用 `nodes 别名 --json` 查询。全局暂停也会覆盖新站点。
- **删除**。先停止新增指向该站的请求并执行 `collection-daemon pause SITE`。等待在途任务交付。未启动任务可用 `collection-daemon reroute REQUEST --site OTHER --task TASK` 请求转到兼容站点。复查待派发、待确认和 `ABORTED` 任务，确保没有待恢复工作依赖该站。更新 `default_site`、路由和调用方，移除条目，至少保留一个站点。保留仍用于恢复结果的站点文件。

## 暂停、中止与恢复

![pause 保留已提交任务，abort 等待站点确认中止，resume 将可恢复的已中止任务重新排队。](controls.png)

| 命令 | 行为 |
| --- | --- |
| `collection-daemon pause cluster` | 暂停从队列 B 向该站派发。已提交到 Slurm 队列和正在运行的任务继续执行，daemon 跟踪到交付。 |
| `collection-daemon abort cluster` | 同时暂停派发并停止本 daemon 在该站排队、运行或等待本地执行槽的任务。确认前为 `ABORTING`，确认后为 `ABORTED`。超时返回 `75`，后台继续核对。 |
| `collection-daemon resume cluster` | 解除该站暂停。可恢复的 `ABORTED` 任务重新变为 `PENDING`，新执行不消耗失败重试次数。提前恢复时先等旧执行结束。显式 `cancel` 的任务不会自动恢复。 |

省略站点别名即作用于全局，三个控制工作流均使用全局范围。全局和单站暂停独立生效并跨重启保留。用 `collection-daemon sites --json` 查看状态。临时停用或恢复某个节点可用 `collection-daemon exclude cluster node1` 和 `collection-daemon include cluster node1`，已提交的任务不受影响。

## 打开监控页

在 runner 主机运行 `collection-daemon dashboard --config "$root/current/daemon.json"`。从自己的电脑执行 `ssh -N -L 8765:127.0.0.1:8765 RUNNER_HOST`，将 `RUNNER_HOST` 换成可登录的主机别名，再打开 <http://127.0.0.1:8765/>。

页面每分钟刷新一次，时间为北京时间。页面和 `/api/status` 按入队顺序展示队列 A 最新的 100 个请求，展开后可查看队列 B 的任务和历次执行。站点、节点和 GPU 用量仅统计这 100 个请求，暂停和排除设置仍显示当前全局配置。

候选节点可能与最终分配不同。`/healthz` 检查数据库访问，`/api/status` 返回只读快照。页面含内部诊断且没有登录验证，请仅监听回环地址。

## 排查 NEEDS_ATTENTION

从 Actions 日志复制请求 ID，替换下面的 `REQUEST`。先查请求详情，再看失败原因和最近一次执行。

```sh
collection-daemon status REQUEST --json
collection-daemon failures REQUEST --json
collection-daemon sites --json
```

| 现象 | 处理 |
| --- | --- |
| 没有任务，`detail` 报输入或平台不兼容 | 核对配置、模型路径、GPU 和软件版本。修正输入后发起新工作流。 |
| 没有任务，`failures` 显示构建失败 | 隔离构建连续失败 3 次后，请求转为 `NEEDS_ATTENTION`，工作流结束等待。修复构建环境或代码后，选择 **Run workflow** 发起新运行，或用 `submit`、`collect` 指定新的 `--request`。相同输入的 **Re-run jobs** 会沿用原请求，`retry` 只适用于已有任务。等待源码包或站点预装任务包的请求会保持 `PLANNING`，就绪后自动继续。 |
| 某个任务失败 | 按 `site`、`job` 和 `attempt` 查调度记录及站点 `root/attempts/<attempt>/worker.log`。排查镜像、模型授权、缓存、空间和设备。修复后按提示用 `collection-daemon retry REQUEST TASK LAST_ATTEMPT --node NODE` 指定节点，或用 `--site OTHER` 指向其他兼容站点。从未执行时用 `''` 代替执行 ID。 |
| `UNKNOWN`、`ABORTING` 或告警仍在核对 | 先恢复连接，核对调度器、回执和临时目录，避免重复投递。仅在站点管理员已证实未提交或确实丢失后，使用 [agent 的 attest 命令](../README.zh-CN.md#站点命令)记录证据。 |
| 所有任务均为 `ACCEPTED`，结果尚未交付 | 查 daemon 日志、磁盘、任务包和合并环境。恢复后会重试合并。已是 `READY` 或 `DELIVERED` 但上传失败时，在 Actions 选择 **Re-run jobs** 重新取回。 |

## 调整队列 B 的拆分粒度

先比较任务包 `bundle.json` 各分片的 `gpus`、`points`、`seconds` 和日志中的实际时长，分清模型启动、正常计算与排队耗时。增加 runner 只增加同时等待的 job 数，`max_in_flight` 只限制站点在途执行数。

[规划器](../daemon/helpers/planner.py)先按所需 GPU 数分组。预计超过 `SMALL = 600` 秒的 4 卡组尝试拆为 2 或 3 片，2 卡组尝试 4 到 7 片。每个请求最多 10 个任务，优先让最长耗时不超过最短的 1.25 倍。

- **过细**。若加载模型占比过高，提高 `SMALL` 或减少 `SHARES` 的候选份数。
- **过粗**。若有闲置 GPU 且单片明显过长，先校准 `START`、`POINT`、`OTHER` 和 `PREFILL`，再降低阈值或调整候选份数。检查可拆测点数和总上限 `MOST`。

这些是代码中的规划规则。修改后运行[拆分测试](../tests/test_division.py)、[计划核验测试](../tests/test_split_planning.py)和 [Flash 测试](../tests/test_flash_planning.py)，确认测点和执行条件保持一致。部署新版本并发起新的 Actions 运行，已有请求不会自动重新拆分。
