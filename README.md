# BudgetRAG-RL

> **Learning Cost-Aware Adaptive Retrieval Policies for LLM Agents**

BudgetRAG-RL 是一个开发中的研究型工程项目：将多步检索建模为序列决策过程，通过 LoRA SFT 与 GRPO 训练 LLM Agent 在答案质量、证据质量和搜索成本之间进行权衡。

## 项目状态

🚧 **开发中：M0～M4已完成，当前处于M5的LoRA SFT工程验证阶段。**

目前已完成固定版本HotpotQA Distractor数据、确定性四分法、Answer/Evidence指标、按题BM25、严格Search/Answer协议、Environment、Trajectory，以及Direct LLM、Fixed RAG、Fixed 2-Step和Prompt/ReAct四个无训练Baseline。M2 Retriever和M4四种方法均已从干净Git提交在独立目录完成200条Debug重跑、严格回放与指标重算；M4工程验收通过。M5已完成Canonical SFT Schema、Assistant-only Loss Mask、启发式轨迹构造、质量过滤、首个169条真实Smoke轨迹JSONL及Manifest、流式Token加载和动态Padding。单张24GB RTX 4090上的BF16 LoRA 4K一步更新和固定8项多步过拟合验收均已通过；工程Adapter保存后可无损恢复。尚未扩展正式Train/Internal Validation数据或执行正式SFT，也未开始GRPO。现有结果仍只用于开发诊断，不是held-out正式结果或最终简历指标。

## 要解决的问题

固定 RAG 对不同难度的问题采用近似相同的检索流程，而 Prompt 驱动的 Agentic RAG 又可能产生：

- **Over-search：** 证据已经充分仍继续检索，浪费调用、Token 和时间；
- **Under-search：** 证据不足便提前回答，造成错误或缺乏事实依据。

本项目希望研究：

> 在检索具有成本的情况下，Agent 能否学会判断下一次搜索是否值得，并在相近答案质量下使用更少的搜索资源？

## 计划中的核心方法

- 使用 HotpotQA 构建带 Supporting Facts 的可验证多跳问答环境；
- 使用固定本地语料和 BM25 提供可复现检索；
- 将 Agent 动作简化为严格 JSON 格式的 `Search` 和 `Answer`；
- 使用 Qwen2.5-3B-Instruct 作为主模型；
- 先用 LoRA SFT 学习工具格式和基础搜索行为；
- 再用 GRPO 按 B5～B7 依次验证 Answer、Answer+Evidence 和 Answer+Evidence-Search Cost；
- 通过统一 Baseline、Search Cost Sweep、Accuracy-Cost Curve、Reward Ablation 和 Failure Analysis 评价策略；
- B8 多预算训练与 FullWiki 泛化检查只作为核心结果稳定后的条件性扩展。

## 系统流程

```text
Question
   ↓
Agent Policy ── Answer(answer, evidence) ──→ Final Response
   │
   └── Search(query)
          ↓
       BM25 Retriever
          ↓
       Evidence
          └──────────────→ New Agent State

Training: Trajectory → Verifier → Composite Reward → GRPO → Policy Update
```

## 计划技术栈

- Python、PyTorch；
- Hugging Face Transformers、Datasets、PEFT、TRL；
- Qwen2.5-3B-Instruct；
- LoRA/QLoRA、GRPO；
- HotpotQA、当前纯Python BM25（若开展FullWiki扩展，再评估Pyserini）；
- Python `unittest`；
- Git、Linux、CUDA；
- W&B、MLflow 或本地结构化日志，待环境阶段确认。

服务器可见四张 24GB RTX 4090。项目不设最多两张的固定上限：每次任务运行前检查实时占用，可按需要使用任意空闲卡，四张均空闲时可以全部使用；不会抢占已有任务。多卡不会自动合并显存，正式的 SFT/GRPO 并行策略仍将在对应 Smoke Test 后根据实测锁定。

## 学习与实现方式

本项目采用 learning-by-building：以完成真实、可复现的项目为目标，同时把理解过程视为同等重要的交付。高学习价值的核心逻辑由项目作者参与设计和编写，机械性配置与样板工作可以自动完成；所有实现都按“概念与设计讲解 → 一个内聚工作单元 → 测试与真实验收 → 总结”推进，确保项目作者能够解释并维护 Data、Retriever、Agent、Reward、SFT 与 GRPO 的关键实现。

## 路线图

第一版完成线固定为B0～B7：从Direct、Fixed和ReAct基线推进到SFT、Answer-only GRPO、Answer+Evidence GRPO和最终的Answer+Evidence-Cost GRPO。B8不是第一版完成条件。

| 里程碑 | 内容 | 状态 |
| --- | --- | --- |
| M0 | 服务器、Git、Python/GPU 环境与仓库骨架 | 已完成 |
| M1 | HotpotQA、答案/证据指标与测试 | 已完成 |
| M2 | BM25 检索环境与Debug诊断 | 已完成（开发环境） |
| M3 | Agent Loop 与 Trajectory | 已完成 |
| M4 | Direct / Fixed RAG / Fixed 2-Step / ReAct Baseline | 已完成（Debug阶段验收） |
| M5 | SFT 数据、动态Padding与 LoRA SFT | 进行中：小规模多步训练及Adapter恢复通过，尚未正式训练/验证 |
| M6 | Answer-only GRPO | 未开始 |
| M7 | Evidence + Cost-aware GRPO | 未开始 |
| M8 | B0～B7正式对比、Search Cost Sweep、消融与失败分析 | 未开始 |
| M9 | 最小CLI、复现文档与简历材料 | 未开始；第一版完成线 |
| M10 | B8多预算训练或FullWiki泛化检查 | 条件性扩展 |

## 文档导航

- [AGENTS.md](AGENTS.md)：面向 Codex 新会话的项目级协作规则；
- [PROJECT.md](PROJECT.md)：完整项目定义、技术设计、范围、评价与相关工作；
- [PROGRESS.md](PROGRESS.md)：当前实际进度、环境、阻塞项和下一步。
- [M4 Baseline总体验收](reports/tables/m4_debug_baseline_acceptance_v1.md)：四种无训练方法的Accuracy-Cost对比与进入SFT的依据。
- [SFT轨迹Schema v1](reports/sft/sft_trajectory_schema_v1.md)：训练样本、Loss Mask、Gold信息与数据Split边界。
- [SFT真实样例审计](reports/sft/heuristic_gold_v1_real_sample_audit.md)：一条Train两跳轨迹的信息来源、Environment回放与提前停止验收。

早期设计文档中的稳定内容已经合并到 `PROJECT.md` 和 `PROGRESS.md`。

## 实验结果

以下结果来自固定HotpotQA Distractor Debug 200条，四种方法均已从干净提交非覆盖式重跑并严格审计，只用于阶段验收和设计决策：

| 方法 | Answer EM | Answer F1 | Search Calls | Total Tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0.210000 | 0.268131 | 0 | 14,473 |
| Fixed RAG | 0.580000 | 0.655965 | 200 | 159,697 |
| Fixed 2-Step | 0.635000 | 0.708683 | 400 | 430,124 |
| ReAct | 0.285000 | 0.404673 | 518 | 1,501,050 |

当前Prompt/ReAct比固定检索更贵且准确率更低，暴露了停止、Query改写和证据使用问题，也构成M5进行LoRA SFT的直接动机。正式Internal Validation、项目Test、SFT和GRPO结果均尚未产生；FullWiki目前仅为条件性扩展。这些Debug数字不能作为最终性能或简历数字。

## 项目定位

Search-R1、Search Wisely、R1-Searcher、OTC-PO、IKEA、StepSearch 等工作已经研究了 RL 搜索 Agent、自适应检索、工具调用成本和逐步奖励。本项目定位为有限算力下的研究型工程复现与扩展，重点建立清晰、可验证、可复现的 Accuracy-Cost 实验链路，不声称首次提出成本感知搜索。
