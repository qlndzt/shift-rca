# Shift-RCA

Shift-RCA 是一个用于研究**微服务根因分析（RCA）在分布变化下的性能与在线适应能力**的独立实验代码库。

当前主要研究问题是：同一业务和同一故障发生后，如果系统负载、指标 baseline 或故障传播强度发生变化，原环境训练的 RCA 模型是否仍能准确定位根因；在逐步获得少量新环境标签后，模型能否有效适应。

## 当前实验场景

当前主场景为 `load_dependent_propagation`：

- 保持故障 case、根因服务和目标根因指标不变；
- 根据故障类型，改变故障向相关服务传播后的观测症状；
- 主要调整下游服务的 latency、socket 或 error 指标；
- 使用 `severity` 控制传播变化强度；
- 对比 original data 和 shifted data 上的 RCA 排名性能。

该场景测试的是**协变量和传播模式变化**，不是修改测试标签，也不是额外注入一个新的根因。

在线实验采用：

- 15 个 adaptation cases，按每批 5 个标签逐步学习；
- 10 个独立 shifted holdout cases 用于评估；
- 分别在观察 `0 / 5 / 10 / 15` 个新标签后评估；
- holdout 标签不会参与训练。

正式评价指标为 exact metric Top@k 和：

```text
Avg@5 = (Top@1 + Top@2 + Top@3 + Top@4 + Top@5) / 5
```

## 保留的方法

- 无需训练：metric heuristic、N-sigma、BARO、CIRCA、PC 等 RCAEval baseline。
- 原环境训练：pairwise MLP selector、listwise ranker、encoder ranker、hierarchical ranker。
- 在线适应：MLP residual adapter、Passive-Aggressive、full fine-tune、replay、listwise adaptation。
- 结构实验：bottleneck encoder、autoencoder ranker、Set Transformer、GraphSAGE、hierarchical model。
- 特征实验：load propagation、service topology、trace-flow 和传播统计特征。

当前综合表现最好的方案是 hierarchical exact-metric ranker 配合 full pairwise fine-tuning 和 60 个 original replay cases。冻结 base selector 的 MLP residual adapter 作为保守在线适应基线保留。

## 目录结构

```text
shift_rca/
  src/shift_rca/
    data/             case 读取、标签生成和 shift 构造
    features/         metric、propagation、topology 和 trace 特征
    models/           heuristic、pairwise、listwise、encoder 和 graph 模型
    adaptation/       residual 及轻量在线更新方法
    experiments/      当前保留的实验与消融入口
    evaluation/       Top@k、Avg@5 和交叉验证
    service_ranking/  service-level 统计基线
    integrations/     RCAEval 可选适配层
    llm/              selector 上下文生成和可选 LLM baseline
  tests/               核心回归测试
  results/             正式结果汇总
  docs/                方法对比、复现和交接文档
```

模型、数据构造、训练、评估和测试均位于 `shift_rca/` 中。外部 RCAEval 仓库只保留方法注册和 benchmark 调用入口。

## 安装

要求 Python 3.10 或更高版本。

```bash
cd shift_rca
python -m pip install -e ".[dev]"
```

运行测试：

```bash
pytest
```

当前核心测试结果为 `47 passed`。

## 构造 shifted data

查看完整参数：

```bash
shift-rca-shift generate --help
```

构造 load propagation shift：

```bash
shift-rca-shift generate \
  --source-root /path/to/original_dataset \
  --output-root /path/to/shifted_dataset \
  --shift-type load_dependent_propagation \
  --severity 1.0 \
  --seed 7
```

`--source-root` 和 `--output-root` 分别表示原始 case root 与派生数据目录。建议不同 severity 和 seed 使用不同输出目录，避免覆盖实验数据。

## Paired CV 验证

使用相同 case 和相同训练分组比较 original/shifted 性能：

```bash
shift-rca-shift paired-cv \
  --original-root /path/to/original_dataset \
  --shifted-root /path/to/shifted_dataset \
  --dataset re2-ob \
  --output /path/to/paired_result.json \
  --group-column root_service \
  --epochs 40 \
  --seed 7
```

## RCAEval 集成

`src/shift_rca/integrations/` 是唯一直接依赖 RCAEval 的目录。运行相关适配器时，需要将 RCAEval checkout 加入 `PYTHONPATH`：

```bash
PYTHONPATH=/path/to/RCAEval \
python -m shift_rca.integrations.rcaeval_baselines --help
```

LLM baseline 是可选功能：

```bash
python -m pip install -e ".[llm]"
export OPENAI_API_KEY="..."
```

仓库中不保存 API key。

## 结果与文档

- 当前状态与后续计划：[docs/STATUS.md](docs/STATUS.md)
- 方法、协议和结果对比：[docs/shift_method_comparison.md](docs/shift_method_comparison.md)
- Fine-tune/replay 复现说明：[docs/finetune_replay_reproducibility.md](docs/finetune_replay_reproducibility.md)
- 独立仓库边界：[docs/MIGRATION.md](docs/MIGRATION.md)
- 机器可读结果：[results/official_avg5_summary.csv](results/official_avg5_summary.csv)

大规模原始数据和中间实验输出不纳入该目录，正式结果表中的 `source` 字段保留原始 artifact 位置。
