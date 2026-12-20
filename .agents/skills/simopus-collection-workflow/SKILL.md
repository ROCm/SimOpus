---
name: simopus-collection-workflow
description: 新增、修改或审查 SimOpus 的 collect- GitHub Actions 采集工作流、作业配置或 Dashboard 子工作流时使用。涵盖复用 collect.yml、产物合并与离线检查。
---

# 编写 SimOpus 采集工作流

先读 [SimOpus 入口](../simopus/SKILL.md)、[开发流程](../simopus-develop/SKILL.md#development-loop)和[工作流指南](../../../.github/scripts/collection/docs/workflows.md)。在仓库根目录使用 Python 3.12 和项目开发依赖。

1. 确认采集对象、测点、所需模型文件，以及是否加入 Dashboard。没有加入总工作流的要求时，新增独立入口。先检查相近的[作业配置](../../../.github/scripts/collection/jobs/)和调用方。
2. 按[新增工作流](../../../.github/scripts/collection/docs/workflows.md#新增工作流)创建或调整 `collect-<任务名>.yml`，`name` 与去掉扩展名的文件名一致。在 job 层调用 `./.github/workflows/collect.yml`。`config` 和 `plan` 只传一个，使用仓库相对路径。
3. 把选点、拆分和依赖准备留给 daemon 和站点，上传交给共享工作流。不要写入私钥、令牌、宿主路径或站点调度命令。禁止按测量结果筛选行、手工改写结果或直接在机器上启动采集。
4. 修改总工作流时核对[合并约定](../../../.github/scripts/collection/docs/workflows.md#总工作流如何合并八份结果)。检查子工作流的 `workflow_call` 和 `artifact_id`，以及父工作流的任务名称、`merge.needs`、下载 ID 和产物路径。保留无关的工作流与输入。
5. 补充调用方与配置测试，确认提交中存在对应输入。运行以下检查并审阅变更范围。

```sh
PYTHONPATH="$PWD/.github/scripts/collection" python -m pytest -q \
  .github/scripts/collection/tests/test_collect_workflow.py \
  .github/scripts/collection/tests/test_merge_perfdb.py
actionlint .github/workflows/collect*.yml
git diff --check
```

交付时列明工作流和输入路径、是否参与总工作流、检查结果及尚未验证的部分。仅在获准后通过指定 runner 上的 Actions 验证真实采集，远程操作遵守[硬件操作指南](../simopus-silicon-ops/SKILL.md)。只有实际运行成功且核对产物与清单后才能报告端到端通过，并附运行链接。
