# 采集工作流使用指南

只采一项时选对应的 `collect-<任务名>`。需要完整的 Dashboard 数据时选 [collect-dashboard](../../../workflows/collect-dashboard.yml)，一次得到八份单项产物和一份合并后的 PerfDB。

[系统设计](design.md) · [运维手册](operations.md) · [编写工作流的技能](../../../../.agents/skills/simopus-collection-workflow/SKILL.md)

![单项工作流调用 collect.yml。总工作流并行调用八项采集，再用短任务 runner 合并并上传一份数据库。](workflows.png)

## 运行和下载

1. 在 GitHub **Actions** 里选择工作流，点击 **Run workflow**，选定已审查的分支或标签后启动。GitHub 仅在默认分支已有带 `workflow_dispatch` 的文件时显示此按钮。只有开发分支含此文件时，页面没有手动入口。
2. 在 **Collect** 步骤中找到请求 ID。`Waiting for a runner` 表示仍在等待匹配标签的 runner，此时尚未提交到 daemon。若显示 `NEEDS_ATTENTION`，把运行链接和请求 ID 交给运维人员。
3. 从运行摘要或 **Artifacts** 下载产物。Daemon 的 `manifest.json` 中，`databases` 列出一份 `perfdb.sqlite` 或多份 `tasks/*.sqlite`。检查清单和实际运行记录，已上传不代表每个测点都执行过。

取消 Actions 作业只会停止客户端等待。相同输入的 **Re-run jobs** 可以继续等待或重新上传。若运维人员已取消 daemon 请求，须发起新运行。不要手工补写测量结果。

## 新增工作流

以 [GEMM](../../../workflows/collect-gemm.yml) 为例，文件名和 Actions 显示名都以 `collect-` 开头，具体工作流在 **job 层** 调用共享的 [collect.yml](../../../workflows/collect.yml)。

1. 在 [.github/config/collector](../../../config/collector/) 新建 `<任务名>.yaml`。从最接近的配置开始，按[采集作业格式](../../../../docs/user/reference/collect-jobs.md)填写测点和启动参数。模型路径使用容器内路径。主机名、宿主路径、密钥和令牌留在站点侧。
2. 新建 `.github/workflows/collect-<任务名>.yml`，把示例中的两个 `gemm` 换成同一个任务名。

```yaml
name: collect-gemm
on:
  workflow_dispatch:
permissions:
  contents: read
jobs:
  collect:
    uses: ./.github/workflows/collect.yml
    with:
      config: .github/config/collector/gemm.yaml
```

3. `config` 和 `plan` 二选一。`plan` 指向完整的 JSON 计划。两种路径都须指向当前提交内的文件。省略 `site` 时由 daemon 选站，也可以提供获准的站点别名。默认 runner 标签为 `collection-wait`。[可选参数](../README.zh-CN.md#工作流参数)由共享工作流传递。
4. 对采用相同写法的独立工作流，在[工作流测试](../tests/test_collect_workflow.py)的 `CALLERS` 登记文件和输入。参数约定不同时增加对应测试。在仓库根目录、装好[开发依赖](../../../../CONTRIBUTING.md)的环境中执行离线检查。

```sh
PYTHONPATH="$PWD/.github/scripts/collection" python -m pytest -q \
  .github/scripts/collection/tests/test_collect_workflow.py \
  .github/scripts/collection/tests/test_merge_perfdb.py
actionlint .github/workflows/collect*.yml
git diff --check
```

实际采集通过 Actions 在指定 runner 上触发。验收时核对提交、输入、运行状态、产物下载链接和清单。不要在工作流中另写调度、测量筛选或上传逻辑。

## 总工作流如何合并八份结果

[子工作流示例](../../../workflows/collect-deepseek-r1.yml)同时声明 `workflow_dispatch` 和 `workflow_call`，传入 `site: cluster`，并从 `jobs.collect.outputs.artifact_id` 导出 `artifact_id`。总工作流的 `merge` 等待八项全部成功，按返回的 ID 分目录下载，校验运行、版本、配置和文件摘要。

合并后的 `perfdb-dashboard-<run_id>-<run_attempt>` 属于总工作流，包含 `perfdb.sqlite` 和记录原始与新 `run_id` 对应关系的 `manifest.json`。合并失败时仍可下载成功的单项产物。

合并成功后，独立的 `publish` 作业在 GitHub 托管的 Ubuntu 上把这两个文件发布到 [`dashboard-data-latest`](https://github.com/ROCm/SimOpus/releases/tag/dashboard-data-latest)。只有该作业使用 `contents: write`。随后可手动运行 [predict-dashboard](../../../workflows/predict-dashboard.yml)，用同一份已校验的 PerfDB 并行执行三组预测。

独立工作流无需加入总工作流。更换成员时一并更新父工作流中的调用、job 的 `name`（等于配置文件名去掉扩展名）、`merge.needs`、下载 ID 列表和测试。成员数由工作流定义。

## 单独合并 PerfDB

[merge_perfdb.py](../merge_perfdb.py) 可以接收任意数量的独立 SQLite 文件、解压后的 daemon 产物目录，或两者混用。使用与输入结构及基础数据匹配的 SimOpus 版本，选择不存在的输出目录。

```sh
PYTHONPATH="$PWD/src" python3 .github/scripts/collection/merge_perfdb.py \
  --output ./combined ./first/perfdb.sqlite ./second-artifact
```

输入数据库须已关闭，不能依赖未合入的 WAL 或回滚日志。目录输入会按清单读取全部分片。脚本保留原始文件和运行状态，重映射关联 ID，在新目录一起发布 `perfdb.sqlite` 与 `manifest.json`。重复文件、结构不兼容或校验失败时整次合并报错，不生成部分结果。

`--workflow <父工作流路径>` 供 Actions 使用。该模式只接受有清单的子工作流产物，按 `merge.needs` 验证本次运行需要的完整配置集合。
