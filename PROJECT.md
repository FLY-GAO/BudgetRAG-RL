# BudgetRAG-RL 项目说明

> **英文名称：** BudgetRAG-RL: Learning Cost-Aware Adaptive Retrieval Policies for LLM Agents
> **中文名称：** 基于强化学习的成本感知自适应检索 Agent
> **项目类型：** Agentic RAG / LLM Post-training / Reinforcement Learning 研究型工程项目
> **当前状态：** 开发中

## 1. 一句话定义

BudgetRAG-RL 将多步检索建模为序列决策过程，训练 LLM Agent 在保证答案与证据质量的同时，学会何时搜索、搜索什么、是否继续搜索以及何时停止，从而减少不必要的检索成本。

## 2. 背景与问题定义

传统 RAG 通常对所有问题执行相同的检索流程，例如固定使用原问题检索一次并返回固定 Top-K 文档。这种策略不能适应问题难度：简单问题可能不需要检索，多跳问题则可能需要多次生成不同 Query。

Agentic RAG 将检索作为工具交给 LLM，使模型能够动态选择 Search 或 Answer，但仅靠 Prompt 的 Agent 常出现两类次优行为：

- **Over-search：** 已有充分证据仍重复检索，增加调用次数、Token、延迟和计算成本；
- **Under-search：** 证据不足便提前回答，造成事实错误、缺少依据或推理链断裂。

本项目研究的不是“搜索越少越好”，而是在答案质量、证据质量与搜索成本之间学习合理权衡。

## 3. Budget 与 Cost

Budget 表示 Agent 可使用的检索资源上限；Cost 表示实际消耗。第一版重点记录：

- Search Calls：调用 Retriever 的次数；
- Retrieved Tokens：检索结果占用的上下文 Token；
- Generated Tokens：Agent 生成的 Token；
- Latency：检索和生成耗时，作为辅助指标。

核心目标可以概括为：在给定预算下提高任务成功率，或在相近答案质量下减少平均检索成本。

## 4. 项目定位与边界

BudgetRAG-RL 不是普通的“LLM + 搜索 API”演示，也不以训练最强 Retriever 为主。核心研究对象是 Agent 的搜索策略、轨迹、奖励与可复现实验。

本项目定位为**研究型工程复现与扩展**：借鉴现有 Search + RL 工作，在有限算力下实现统一环境、成本感知奖励、预算评估、消融和失败分析。Search-R1、Search Wisely、R1-Searcher、OTC-PO、IKEA、StepSearch 等工作已经覆盖自主搜索、搜索时机、工具成本、知识边界和逐步奖励等相关方向，因此本项目**不声称首次提出成本感知搜索或 RL 搜索 Agent**。

## 5. 核心研究问题与假设

### RQ1：成本奖励能否减少无效搜索？

加入每次搜索的成本惩罚后，Agent 能否在 Answer F1 基本不下降的情况下减少平均 Search Calls？

### RQ2：证据奖励能否缓解 Under-search？

单独处罚搜索可能导致模型完全不搜。Supporting Fact Reward 能否促使 Agent 在必要时继续寻找关键证据？

### RQ3（条件性扩展）：显式预算能否改变搜索策略？

把 Remaining Budget 加入 State 后，同一模型能否在不同预算下调整 Query 和停止行为？

对应的可验证假设是：

- **H1：** Cost-aware GRPO 相比 ReAct 和 SFT Agent，在相近答案质量下使用更少的 Search Calls；
- **H2：** `Answer + Evidence - Search Cost` 比 `Answer - Search Cost` 更不容易发生 Under-search；
- **H3（扩展假设）：** 多预算训练的 Budget-conditioned Policy 比仅设置硬上限的策略拥有更好的 Accuracy-Cost Trade-off。H3 只在 B7 核心实验稳定且资源允许时验证，不阻塞第一版完成。

这些是假设而不是结论，必须由真实实验支持或否定。

## 6. 与普通 RAG 和 Agentic RAG 的区别

| 系统 | 检索方式 | Query | 停止策略 | 是否训练搜索行为 | 主要评价 |
| --- | --- | --- | --- | --- | --- |
| 普通 RAG | 固定一次或固定 Top-K | 通常直接使用原问题 | 固定流程 | 否 | 答案质量 |
| Prompt Agentic RAG | 动态多步 | LLM 生成或改写 | Prompt 驱动 | 否 | 答案与轨迹 |
| BudgetRAG-RL | 动态多步且受预算约束 | Policy 生成或改写 | Policy 学习 | LoRA SFT + GRPO | 答案、证据、成本与行为 |

## 7. 序列决策建模

### State

```text
Question
+ Search History
+ Retrieved Evidence
+ Current Step
+ Remaining Search Budget（预算版本）
```

### Action

第一版只设置两类动作，降低解析和训练难度：

```json
{"action": "search", "query": "Christopher Nolan birth date"}
```

```json
{
  "action": "answer",
  "answer": "James Cameron",
  "evidence": ["doc_123:sent_4", "doc_456:sent_2"]
}
```

再次输出 `search` 表示继续搜索；生成新 Query 表示 Query Rewrite；输出 `answer` 同时表示停止。因此第一版不单独增加 Continue、Rewrite、Verify 或 Stop 动作。

### Environment

环境负责：

- 在固定本地语料上执行 BM25 检索；
- 返回带稳定 `doc_id` 和 `sent_id` 的 Top-K Evidence；
- 更新搜索历史、证据和剩余预算；
- 处理空 Query、非法 JSON、未知动作和超预算；
- 对证据去重并限制 Observation 长度；
- 保存完整轨迹与运行统计。

### Trajectory

Trajectory 是从问题到答案的完整交互记录：

```text
Question → Search → Observation → Search → Observation → Answer
```

每条轨迹至少保存问题、预算、动作、Query、Evidence ID、最终答案、引用证据、Reward 分项、搜索次数、Token、耗时、终止原因和格式错误。轨迹必须能够序列化、回放并追溯到原始语料。

## 8. 数据、检索器与主模型

### HotpotQA

第一版使用 HotpotQA Distractor：它包含多跳问题、标准答案、候选上下文和句子级 Supporting Facts，可以同时验证答案和证据。第一版的训练、held-out 评估和 B0～B7 主实验都允许在这一受控环境中完成，并必须明确其每题只在自带候选文档内检索的边界。固定 FullWiki/本地 Wikipedia 不再是第一版完成条件；只有 B7 稳定后，才考虑将其作为一项可选泛化检查。

### BM25

第一版只使用 BM25，因为它简单、确定、易于复现，可以把研究重点放在 Agent Policy 而不是 Retriever 调参上。Distractor 开发环境采用每道题自带 Context 组成的独立候选池，以及“段落级检索、句子级引用”：每个 Context 的标题和句子列表组成一条 BM25 记录，Observation 返回带编号的原始句子，Agent 最终引用具体 Evidence ID。这样既保留标题、相邻句和代词指代等检索上下文，又能按 HotpotQA Supporting Facts 精确评价证据。Retriever 语料不保存问题、答案或 Gold 标签；这些信息只由评估层从固定原始数据读取，避免泄漏到检索结果。

稳定 `doc_id` 由版本化规则对原始标题和完整句子列表计算 SHA256 摘要，不能只依赖标题；固定数据中确实存在同标题、不同文本版本。句子 ID 采用 `<doc_id>:sent:<sent_id>`，保证检索结果、Agent Action 和原始句子之间可追溯。初始 Observation 使用 `title + doc_id/sent_id + truncated text`，Top-K 从 3～5、最大搜索次数从 3～4 起步，最终值由 Retriever Recall、上下文长度和显存实测决定。Dense、Hybrid 和 Reranker 均为后续扩展。

Distractor 的每题候选池只有3～10个段落，第一版使用标准库实现可解释的内存BM25：Query和Document共用确定性Unicode Tokenizer，默认 `k1=1.5`、`b=0.75`，使用正值IDF、TF饱和与长度归一化。重复Query Token先去重，防止Agent通过关键词堆砌放大分数；并列分数按稳定 `doc_id` 排序。该实现服务受控的第一版实验，不能把小候选池结果外推为全局检索效果；若未来开展 FullWiki 泛化检查，再换用 Pyserini/Lucene 等可扩展索引。

### Qwen2.5-3B-Instruct

主模型确定为 `Qwen/Qwen2.5-3B-Instruct`。单张 24GB RTX 4090 已足以完成基础推理；BF16 LoRA在4K长度、Micro Batch 1和Gradient Checkpointing下已完成真实前向、反向及一步参数更新，峰值分配显存约14.6 GiB，因此SFT主线继续使用BF16 LoRA，4-bit QLoRA只作为后续实测OOM时的降级方案。GRPO 可先采用一张卡训练 Policy、另一张卡运行 rollout/vLLM 的分工，随后根据实测决定是否利用更多空闲卡并行生成或训练。正式主线保持 3B，1.5B 可用于 Smoke Test，7B 只在主线完成且资源实测允许时尝试，14B 及以上不在当前范围。Agent与Baseline开发从2K上下文起步；固定Train前200条真实Tokenizer诊断表明2K会不成比例地过滤两次Search轨迹，因此SFT v1采用Top-K=3、最大序列长度4K，不以模型的最大上下文作为训练目标。

### 服务器 GPU 使用策略

服务器当前可见四张 24GB RTX 4090，项目不设“最多使用两张”或“必须使用完全空闲显卡”的固定限制。每次运行前都应使用 `nvidia-smi` 检查空闲显存、利用率和已有进程，在能够容纳本次任务并留出安全余量的卡中优先选择空闲显存最大的物理 GPU；空闲显存接近时再优先选择利用率较低的卡。即使卡上已有其他任务，只要剩余显存足够，也允许共享运行，但不得终止、抢占或干预已有进程；余量过小、已有任务可能明显增加显存或共享运行发生 OOM/异常波动时应改选或等待。通过 `CUDA_VISIBLE_DEVICES` 显式选卡，实验必须记录物理卡号、进程内逻辑卡号、启动时空闲显存和实际 GPU 数量，不能把某次使用的卡号视为长期分配。

多张独立显卡不能被当作一张透明的 48GB、72GB 或 96GB 显卡。多卡任务必须明确采用数据并行、模型并行、Policy/rollout 分工或多实验并行中的具体策略，并先通过最小 Smoke Test。更多空闲 GPU 提供的是执行资源，不自动改变 3B 主线、里程碑门槛或项目范围。

## 9. 实现与训练演进路线

```text
Direct LLM
    ↓
Fixed RAG
    ↓
Fixed 2-Step RAG
    ↓
Prompt/ReAct Search Agent
    ↓
LoRA SFT Search Agent
    ↓
Answer-only GRPO
    ↓
Answer + Evidence GRPO
    ↓
Answer + Evidence - Search Cost GRPO
    ↓
Budget-conditioned Policy（核心实验稳定后的扩展）
```

SFT 先教授合法动作格式、Query 生成、Observation 使用、停止和证据引用。只有 SFT 的动作合法率和完整 Agent Loop 达到验收要求后，才进入 GRPO。GRPO 先使用 Answer-only Reward 验证 rollout、评分和参数更新闭环，再一次增加一个 Reward 分项。

### SFT 数据策略

SFT 数据按以下优先级产生：

1. 根据 Gold Supporting Facts 构造启发式轨迹；
2. 使用 Prompt/ReAct Agent 生成候选轨迹；
3. 必要时使用更强 Teacher Model 补充；
4. 只保留答案、证据与动作格式均通过验证的样本。

过滤条件包括：Action 合法、Query 非空、搜索次数不超预算、答案达到最低 EM/F1 要求、Evidence ID 真实存在、无明显重复搜索、无测试集答案泄漏。

规模按阶段扩展，而不是一次生成全部数据：

```text
Smoke Test：当前 169 条轨迹，随后按需要扩展到约 500 条
第一轮：3,000～5,000 条
后续扩展：仅在 Validation 结果和数据质量支持时继续扩大
```

第一版不以达到10,000～20,000条为硬目标。是否扩大必须由数据质量、训练耗时和前一阶段 Validation 结果决定，不能为了数据量好看而持续生成。SFT 验收目标是 Validation Action 合法率约 98% 或以上、空 Query/未知动作显著减少、完整 Agent Loop 可运行、证据引用比 Prompt Agent 更稳定。

### SFT v1监督单元与信息边界

第一版在磁盘中保存一条完整、合法、可回放的Canonical Trajectory，并在训练加载时把每个决策位置展开为独立的“当前Trajectory前缀 → 下一个Action”样本。输入消息必须复用推理时的`render_agent_messages`，目标文本必须复用严格Action Serializer；只对目标Assistant Action及结束Token计算Loss，System、Question、预算、历史Query和Observation Token全部Mask为`-100`。这样一条`Search→Search→Answer`轨迹产生三个监督样本，同时避免训练和推理协议漂移。

Gold Answer和Supporting Facts只允许用于离线轨迹构造、过滤、最终Answer标签及Evidence校验，不能进入System/User输入。目标Search Query中的关键实体必须来源于Question或此前可见Observation，不能把尚未暴露的Gold标题直接复制为Query。当前200条Debug不进入正式SFT训练；训练轨迹来自独立Train ID，Internal Validation不参与参数更新，项目Test不用于构造轨迹或选择配置。SFT v1最大序列长度为4K Token，超过上限的样本先过滤统计，不做可能删除目标Action或被引Evidence的静默截断。该上限来自固定Train前200条真实Tokenizer诊断：Top-K=3时可构造的169条轨迹在4K下全部通过、最长Decision Example为3,021 Token；2K会过滤26条轨迹，其中25条为两次Search轨迹，造成明显行为分布偏差。具体Schema与合成示例见`reports/sft/sft_trajectory_schema_v1.md`。

### SFT训练与恢复的一致性约定

SFT可使用DDP数据并行：各卡持有相同模型并处理不同样本，梯度同步后更新LoRA；显存不合并。必须记录卡数、每卡Batch与梯度累积数，明确全局有效Batch。BF16混合精度允许基础权重为BF16、LoRA参数为FP32；独立评估/重载要复用Trainer的autocast与Loss归一化方式。当前Trainer跨卡Token归一化的Validation Loss不等于单卡逐样本平均Loss，比较时必须固定卡数、每卡评估Batch及统计口径。监督Loss使用Gold轨迹前缀，只是训练诊断；M5仍须通过自由生成的动作合法性与完整Agent行为验收，不能凭Loss下降跳到GRPO。

### SFT自由生成验收口径

在固定Internal Validation问题前缀上比较同配置ReAct与SFT，不只选择Builder接受的轨迹。模型从空历史开始自主生成，生成完成后才连接Gold；非法JSON、未知Evidence、超预算和截断结果均保留，不自动修补。必须分别报告Schema合法动作率、环境合法动作率（有效Search/Answer数除以全部生成动作数）和整题正常Answer终止率（完成题数除以全部题数）；前两者不能代替答案/证据质量。约98%动作门槛优先用更严格的环境合法率验收，同时检查相同条件下的ReAct对照与失败轨迹。

多卡评估可按固定位置分题独立推理，必须先做单卡/分片Smoke一致性检查；合并时验证Policy、Adapter、配置、源码、ID顺序和文件哈希一致，再从全部轨迹重算指标，不能直接平均分片百分比。JSON合法率已接近饱和时，应如实报告没有明显差距，不要求为制造“提升”而改变对照。M5通过表示获得可靠的SFT冷启动，不表示所有问答错误已消除，最终跨方法held-out结果仍在M8完成。

## 10. Reward 设计

第一版复合奖励：

\[
R = w_aR_{answer} + w_eR_{evidence}
    - \lambda_sN_{search} - \lambda_iN_{invalid}
\]

- **Answer Reward：** 使用答案 EM/F1，衡量最终回答是否正确；
- **Evidence Reward：** 使用模型引用或实际检索 Evidence 与 Gold Supporting Facts 的 Precision/Recall/F1，优先使用 F1，避免仅靠扩大检索量刷 Recall；
- **Search Cost：** 每次搜索扣除固定成本，`lambda_search` 通过验证集 Sweep 选择；
- **Invalid Action Penalty：** 处罚无法解析的 JSON、空 Query、未知动作、伪造 Evidence ID 和预算违规。

Retrieved Token Cost、Duplicate Query Penalty 和 Latency Cost 只在基础奖励稳定后加入。第一版不单独设置 Stop Reward，因为 Answer、Evidence 与 Search Cost 已共同约束停止行为。

第一轮 Search Cost 验证网格可从下列值开始，并根据 Reward 尺度调整：

```text
lambda_search ∈ {0, 0.01, 0.03, 0.05, 0.08}
```

不能只训练一个权重便得出结论。每次运行至少记录 Total/Answer/Evidence Reward、Search Penalty、Answer/Evidence F1、Search Calls、Invalid Action Rate 和 Retrieved/Generated Tokens，同时人工检查完全不搜索、大量检索刷 Recall、伪造 Evidence ID、超长答案、同义重复 Query 和格式漏洞等 Reward Hacking。

## 11. Baseline

| 编号 | 方法 | 说明 |
| --- | --- | --- |
| B0 | Direct LLM | 不检索 |
| B1 | Fixed RAG | 用原问题固定检索一次 |
| B2 | Fixed 2-Step RAG | 固定检索两次 |
| B3 | ReAct Agent | Prompt 驱动动态 Search/Answer |
| B4 | SFT Agent | LoRA SFT，不使用 RL |
| B5 | Answer-only GRPO | 只优化答案奖励 |
| B6 | VeriSearch GRPO | Answer + Evidence Reward |
| B7 | BudgetRAG-RL | Answer + Evidence - Search Cost |
| B8 | Budget-conditioned RL | 多预算训练并显式输入剩余预算；条件性扩展 |

所有方法必须共享同一基础模型、语料、Retriever、Top-K、最大搜索次数、上下文限制、评估集、解码设置和随机种子。

第一版的完成线是 B0～B7。B5、B6、B7 的正式对比应尽量从同一个 SFT Checkpoint 出发，分别改变 Reward，避免把额外训练步数误认为 Reward 收益。B8 只在 B7、主表和 Accuracy-Cost Curve 均稳定后开展。

### Fixed 2-Step RAG v1 协议

B2 用于区分“固定增加一次检索是否自然有效”和“Agent 是否真正学会了按需搜索”。第一步始终用原问题检索；模型只能根据原问题与第一次 Observation 生成严格的第二个 Search JSON，不能在这一阶段提前 Answer。第二步 Query 不使用 Gold 标题、Gold Answer 或 Supporting Facts，也不由程序根据 Gold 构造。

合法的第二步 Query 会无条件执行，因此与原问题重复的 Query 仍产生真实的第二次搜索成本，并作为 Duplicate Query 单独记录；系统不静默改写或回退。非法 JSON、Answer 动作等模型行为错误不做启发式修复，并记录实际已经发生的搜索次数。两次 Observation 都原样保存；最终回答上下文按搜索顺序合并，并用稳定 `doc_id` 去除重复文档，不把两个不同 Query 下不可直接比较的 BM25 分数混合重排。

第二次 Query Prompt 当前固定为 `fixed_2step_query_v3`。真实3B模型在包含带引号标题的问题上曾两次生成未转义引号的非法JSON，因此Prompt要求Query使用无引号的普通检索关键词，并提供严格JSON正例；这与BM25将标点视为Token边界的规则一致。Parser仍不修补非法输出，早期失败结果继续保留用于格式错误统计和Prompt版本对照。

成本统计覆盖两次 Retriever 调用、第二步 Query 生成和最终答案生成的实际输入/输出 Token。第一次检索上下文先被 Query 生成调用读取，之后又进入最终回答上下文时，两次读取都属于真实模型计算成本，不能只计算一次。

## 12. 评价与实验设计

### 指标

- 答案质量：Answer EM、Answer F1；
- 证据质量：Supporting Fact Precision、Recall、F1；
- 搜索成本：Average/P50/P90 Search Calls、Retrieved/Generated Tokens、可选 Latency；
- Retriever 诊断：Retrieval Recall@K、Gold Supporting Fact Coverage、查询耗时和 Retrieval Upper Bound；
- Agent 行为：Invalid Action、Empty Query、Duplicate Query、Budget Violation、Premature Stop、Over-search 比例。

Retriever的 `Document Recall@K` 按唯一Gold标题计算Top-K召回的相关段落比例；`Gold Evidence Coverage@K` 按精确 `(title, sent_id)` 计算Top-K完整段落覆盖的Supporting Fact比例。前者衡量相关段落是否找到，后者衡量回答所需句子是否实际可见；两者都对重复文档和重复Gold标注去重，并额外记录是否覆盖全部Gold。当前Distractor Observation返回完整段落，后续若增加截断，还需单独区分“Retriever已召回”和“截断后Observation仍覆盖”。

### 核心实验

- **Accuracy-Cost Curve：** 比较相同成本下的答案质量，或相同质量下的检索成本；
- **Search Cost Sweep：** 在验证集上扫描少量 `lambda_search`，观察 Answer F1、Evidence F1 与平均 Search Calls 的变化；
- **Budget Sweep（B8条件性扩展）：** 在 `B = 0/1/2/3/4` 下评估 Answer F1、Evidence F1 和平均搜索次数；
- **Success@Budget（B8条件性扩展）：** 最多搜索 B 次时的任务成功率；
- **Reward Ablation：** 第一版以同一 SFT Checkpoint 出发的 B5 Answer-only、B6 Answer+Evidence、B7 Answer+Evidence-Cost 为核心，并保留 B4 SFT 对照；无 Budget Input 只属于 B8；
- **统计分析：** 固定评估集并保存逐样本预测；关键配置在算力允许时运行多个随机种子，只有核心差异需要时再补 Bootstrap 置信区间。

### Failure Analysis

第一版正式分析目标是人工检查约20～30条有代表性的失败轨迹，分类为 Over-search、Under-search、Premature Stop、Query Drift、Duplicate Search、Retrieval Miss、Evidence Ignored、Wrong Reasoning、Invalid Action 和 Reward Hacking，并比较 ReAct、SFT 与 RL 阶段的行为变化。应优先覆盖主要失败类型并报告实际检查数量；只有核心结论需要更多证据时再扩大样本。

## 13. 项目模块与建议仓库结构

```text
budgetrag-rl/
├── AGENTS.md
├── PROJECT.md
├── PROGRESS.md
├── README.md
├── pyproject.toml
├── configs/
│   ├── retriever/
│   ├── agents/
│   ├── sft/
│   ├── grpo/
│   └── evaluation/
├── data/
│   ├── manifests/
│   ├── raw/                  # Git 忽略
│   └── processed/            # Git 忽略
├── src/budgetrag/
│   ├── datasets/
│   ├── retrieval/
│   ├── environment/
│   ├── agents/
│   ├── rewards/
│   ├── training/
│   ├── evaluation/
│   └── trajectories/
├── scripts/
├── tests/
├── outputs/                  # Git 忽略
└── reports/
    ├── figures/
    ├── tables/
    └── failure_cases/
```

上面的目录树是随里程碑逐步形成的目标结构，不要求提前创建全部空目录。代码仓库只保存代码、配置、Manifest、说明和小型结果；目录在首次加入真实文件时创建，不使用 `.gitkeep` 维持尚未实现的占位结构。原始数据、索引、模型权重与 Checkpoint 放在服务器数据盘并由 Git 忽略；`data/manifests/` 中的实际 Manifest 应纳入版本控制，只忽略 `data/raw/` 和 `data/processed/` 中的实际数据。

## 14. 范围

### 核心必做

- 版本固定、可评价的 HotpotQA 数据与 BM25 Retriever；
- Search/Answer Agent Loop、严格 Parser、Trajectory 保存与回放；
- B0～B7：Direct、Fixed RAG、Fixed 2-Step、ReAct、SFT、Answer-only GRPO、Answer+Evidence GRPO 和 Answer+Evidence-Cost GRPO；
- Answer、Evidence、Search Cost 与简单 Invalid Action Penalty，以及关键逻辑和高风险边界测试；
- Search Cost 权重 Sweep、Accuracy-Cost Curve、Reward Ablation；
- 约20～30条代表性 Failure Analysis、可复现实验脚本、README 和最小 CLI 展示。

### 后续扩展

- B8 Remaining Budget 显式条件化与多预算训练；
- 固定 FullWiki/本地 Wikipedia 泛化检查；
- Natural Questions 或其他第二数据集候选（2WikiMultiHopQA、MuSiQue、TriviaQA、PopQA）；
- Dense/Hybrid Retriever 与 Reranker；
- Retrieved Token、Duplicate Query 和 Latency Reward；
- Trajectory Viewer；
- Search Value Critic；
- 其他 RL 算法或更大模型。

扩展不得阻塞核心主线。B7和第一版正式评估完成后，最多优先选择一项确有验证价值的扩展；Search Value Critic 需要反事实“下一次搜索是否有用”标签，不属于第一版必做内容。

## 15. 里程碑

| 里程碑 | 内容 |
| --- | --- |
| M0 | Linux/Git/Python/GPU 环境与仓库骨架 |
| M1 | HotpotQA、答案/证据指标和单元测试 |
| M2 | BM25 检索环境与 Recall@K |
| M3 | Agent Loop、Action Parser 与 Trajectory |
| M4 | Direct/Fixed/ReAct 无训练 Baseline |
| M5 | SFT 数据与 LoRA SFT |
| M6 | Answer-only GRPO 闭环 |
| M7 | Evidence + Cost-aware GRPO |
| M8 | B0～B7 正式对比、Search Cost Sweep、消融与失败分析 |
| M9 | 最小 CLI、README、复现说明和简历材料；第一版完成 |
| M10 | B8 Budget-conditioned RL 或 FullWiki 泛化检查；条件性扩展 |

### 执行原则与 Go/No-Go 门槛

- 先环境、数据、指标和 Retriever，后模型训练；
- 每个阶段先用 50～500 条样本做 Smoke Test，再决定是否扩大；
- 一次只增加一个变量或 Reward 分项；
- 每个阶段都必须产生可检查的代码、测试、日志、配置或结果文件；
- 日常围绕一个内聚、可验收的工作单元完成讲解、实现、测试、对应阶段的数据运行与结果保存；提交及发布遵循 `AGENTS.md` 的授权规则；
- Retriever 不可靠，不开发正式 Agent；
- Agent Loop 不稳定，不生成大规模 SFT 数据；
- SFT 格式和行为不稳定，不开始 GRPO；
- Answer-only GRPO 不稳定，不增加复合 Reward；
- B7、正式评估和第一版交付未完成，不开发 FullWiki、第二数据集、Dense/Hybrid Retrieval、Search Critic、更大模型或复杂前端；
- 测试覆盖关键逻辑和高风险边界即可，不以测试数量为目标；普通小步骤不单独生成报告，每个阶段形成一份可复核汇总。

### 学习优先的协作与实现方式

本项目有两个同等重要的目标：一是形成真实可运行、可复现、可用于实习简历的 BudgetRAG-RL 项目；二是让项目作者在实现过程中真正理解 Agent、RAG、Retriever、SFT、GRPO、Reward 与实验评估。项目不能退化为只读教程，也不能变成由 AI 一次性代写、作者无法解释的代码仓库。

默认按以下闭环推进：

1. 开始一个内聚工作单元前，先解释相关概念、它在整体系统中的位置、输入输出、设计选择和验收标准；
2. 将核心概念拆成可理解的小段讲解，但一轮可以完成同一目标必需的少量实现、测试和配置文件，不因一个小函数完成就机械暂停；
3. 根据学习价值选择实现方式：涉及核心概念、算法与关键控制流时，优先让用户亲自编写或参与设计；样板、重复配置、胶水代码和其他低学习收益工作由 Codex 直接完成；
4. 完成后共同阅读关键代码，解释为什么需要它、关键 API 做什么、数据如何流动，再运行单元测试或 Smoke Test；
5. 根据真实输出修正问题，总结本轮完成事项、作用、所学知识、测试结果和未完成内容，然后才进入下一任务。

会话默认按“一个M阶段一个会话”组织，例如当前窗口完成M5再新开窗口做M6；阶段过大或确需交接时才按独立目标拆分，不因子步骤完成就换窗口。阶段收尾时更新 `PROGRESS.md` 的交接信息，明确下一目标与验收方式，并告诉用户何时适合新开会话、提供可粘贴的 prompt；具体操作约定见 `AGENTS.md`。

“用户动手”不是固定仪式，而是教学手段。Codex 应主动判断当前任务是否值得用户练习，并说明判断理由；用户可随时覆盖该选择。无论由谁实现，都必须保持小步、可测试、可讲解，不批量提前生成后续模块，也不能交付无法理解和维护的黑盒代码。

用户参与不能退化为复制粘贴未讲解的完整代码。核心模块应先建立数据流和心智模型，再把实现拆成小段：用户先预测或复述，随后编写少量关键逻辑，Codex 根据代码与真实运行结果讲解和纠错。完整代码只作为已经理解后的汇总或低学习价值工作的实现方式。

项目自写代码默认采用中文注释和中文 Docstring，类名、函数名、第三方 API 名称及必要的通用英文技术术语可以保留。注释不要求对显而易见的语句进行无意义的逐行翻译，但应在不过度淹没代码的前提下尽量清楚、具体，保证项目作者后续复习时能够快速恢复上下文。关键函数应说明用途、输入输出、核心步骤和设计原因；复杂数据结构、关键控制流程、非显然约束、易错边界与重要取舍应结合必要示例解释。关键逻辑变化时必须同步更新相关注释和 Docstring，避免过期说明误导阅读者。

服务器是日常运行与验证环境，项目需要时可以由 Codex 直接同步，无需逐次请求批准，但必须检查路径和 Git 状态、保护数据与输出并报告结果。GitHub 是阶段性发布渠道：Codex 在形成有意义、可复现的阶段快照时提醒用户，只有用户明确同意后才提交用于发布的改动并执行 push。

### 各里程碑任务与验收重点

| 里程碑 | 主要任务与交付物 | 进入下一阶段前的最低验收 |
| --- | --- | --- |
| M0 | 验证 Linux/GPU/CUDA/Git；创建项目环境、依赖锁定、目录骨架和 `scripts/check_environment.py`；掌握 `tmux`、`nvidia-smi` 与日志重定向 | 服务器可拉取仓库；Python 识别目标 GPU；小型 Qwen 完成一次推理；环境检查脚本可重复运行 |
| M1 | 加载 HotpotQA Distractor；固定 Debug/Train/Validation/Test；实现答案标准化、Answer EM/F1、Evidence P/R/F1；生成含来源、版本、大小和哈希的 Manifest | 人工构造指标测试通过；Evidence ID 可映射原文；数据划分不重叠 |
| M2 | 先在 Distractor Context 建小索引；确定文章/段落/句子粒度；实现稳定 ID、Index Builder、`search(query, top_k)`、Recall@K 和耗时报告 | 同 Query 结果确定；Gold Coverage 可计算；Retriever Miss 与 Reasoning Failure 可分离 |
| M3 | 实现 Action Schema/Parser、预算终止、错误处理、Evidence 去重和 Trajectory 序列化；先手工动作再接模型 | 手工完成 Search→Observation→Answer；非法动作不崩溃；至少 10 条轨迹可回放且证据可追溯 |
| M4 | 统一入口运行 Direct、Fixed RAG、Fixed 2-Step、ReAct；保存 50～100 条轨迹和第一张 Baseline 表 | 所有方法输出统一指标；公平配置固定；能够观察并归类 Prompt Agent 典型失败 |
| M5 | 生成、过滤和统计 SFT 数据；BF16 LoRA/必要时 QLoRA；记录 Train/Validation Loss 并保存最佳 Adapter | Action 合法率约 98% 或以上；完整 Agent Loop 稳定；相较 ReAct 的格式和引用明显更可靠 |
| M6 | 先用 1.5B 或小规模 3B 将 Agent Environment 接入 GRPO；Group Size 4、200～500 Prompts 起步；只用 Answer EM/F1；保存 rollout 与 Reward | 无死循环和持续 NaN/OOM；Reward 与人工检查一致；参数确实更新；策略或 Reward 分布有可观察变化 |
| M7 | 依次运行 Answer、Answer+Evidence、Answer+Evidence-Cost；扫描 `lambda_search`；记录 Reward 分解并检查 hacking | 每个 Reward 分项有单元测试；Cost 改变搜索分布；没有全不搜/无限搜塌缩；可与 SFT/Answer-only 公平比较 |
| M8 | 在同一 held-out 集上完成B0～B7主表、逐样本预测、`lambda_search` Sweep、Accuracy-Cost Curve、Reward消融和约20～30条代表性失败分析；关键配置在算力允许时运行多个随机种子 | 不只报告最优Run；Answer/Evidence/Cost结论均能由配置、结果和轨迹复核；200条Debug结果不作为最终数字 |
| M9 | 提供最小CLI；补齐安装、数据、训练、评估、结果、局限性和复现说明；整理三条简历Bullet | 一条命令可展示预算、Query、Evidence、答案和Reward分解；简历数字全部可追溯；第一版至此完成 |
| M10 | 在B7结论稳定且时间、算力允许时，从B8多预算训练或FullWiki泛化检查中优先选择一项 | 扩展有独立问题和对照，不改变或掩盖第一版结论；未开展时明确标记为Future Work |

### 参考时间表

原计划估计全职10～12周、业余14～20周。主线按SFT生成行为验收与B4评估、Answer-only GRPO、Evidence GRPO、Cost-aware GRPO、统一评估与失败分析、CLI/README的顺序推进；具体已完成位置以PROGRESS为准。B8或FullWiki不进入第一版排期。时间表只作顺序参考；阶段验收失败时应顺延，不能通过跳过测试或Baseline追赶时间。

### 风险与降级顺序

| 风险 | 优先处理顺序 |
| --- | --- |
| 显存不足 | 减小模型 → 缩短上下文 → 减少 Group Size → 减小 Micro Batch → LoRA/QLoRA + Gradient Checkpointing → 减少 Top-K/搜索上限 |
| GRPO 不稳定 | 回到 Answer-only → 检查 Reward 归一化和组内方差 → 降低学习率 → 缩短生成 → 人工检查 Rollout |
| Agent 全部不搜 | 降低 Search Cost → 提高 Evidence Reward → 检查 SFT 搜索行为 → 排查参数知识猜答案 |
| Agent 过度搜索 | 提高 Search Cost → 强制最大预算 → 检查 Evidence Reward 是否只鼓励 Recall → 再考虑 Duplicate Penalty |
| Retriever 成为瓶颈 | 先报告 Retrieval Upper Bound → 分离 Retrieval Miss/Reasoning Failure → 主实验后再加 Dense/Hybrid |
| 范围失控 | 在B7和第一版交付前冻结FullWiki、B8、Search Critic、第二数据集、第二种RL算法、Dense/Hybrid Retrieval、更大模型和复杂前端 |

## 16. 最终交付物与成功标准

第一版最终交付物包括：完整仓库、数据与索引 Manifest、SFT/GRPO 配置、真实 Adapter/Checkpoint、B0～B7主表、Accuracy-Cost Curve、Search Cost Sweep、Reward Ablation、代表性失败轨迹、最小CLI、README和复现说明。B8多预算实验和FullWiki泛化结果只有实际完成后才加入交付物。

项目完成必须同时满足：

1. 数据、索引、依赖、配置、随机种子和代码版本可追溯；
2. Retriever 可复现，Agent 轨迹可保存和回放；
3. Direct、Fixed、ReAct、SFT、GRPO 至少五类方法有公平对比；
4. SFT 和 GRPO 均产生经过评估的真实 Checkpoint；
5. Answer、Evidence、Cost 与 Agent 行为可以分别衡量；
6. 完成 B5/B6/B7 的核心 Reward 消融和代表性失败分析；不要求为凑数量增加无关 Reward 组合；
7. 能用真实结果证明或否定成本感知策略是否改善 Accuracy-Cost Trade-off；
8. 简历中的每个数字都能追溯到配置、日志和结果文件。
9. Retriever 可以通过一条命令构建和查询，训练与评估命令写入 README；
10. 项目能够用证据回答“进一步搜索何时值得其成本”。
11. 项目作者能够独立解释各核心模块的输入输出、设计选择、关键代码、测试方法和典型失败，而不是只能运行由 AI 生成的黑盒实现。

## 17. 相关论文与开源项目

### 直接相关工作

| 工作 | 已覆盖的方向 | 与本项目的关系 |
| --- | --- | --- |
| [Search-R1](https://arxiv.org/abs/2503.09516) / [Code](https://github.com/PeterGriffinJin/Search-R1) | RL 训练推理与多轮搜索交错的 LLM，提供开源训练框架 | 证明 Search + RL 主线可行；本项目不复刻其大规模框架，重点做成本、证据、预算和可复现实验 |
| [Search Wisely](https://arxiv.org/abs/2505.17281) | 明确定义 Over-search/Under-search，并用不确定性和 β-GRPO 改善搜索决策 | 与本项目问题高度重合，因此不能声称首次提出过搜/少搜或自适应搜索 |
| [R1-Searcher](https://arxiv.org/abs/2503.05592) / [Code](https://github.com/RUCAIBox/R1-Searcher) | 两阶段结果监督 RL 激活外部搜索能力 | 是 Search Agent RL 的重要对照；本项目采用 SFT 冷启动和独立证据/成本评价 |
| [OTC-PO](https://arxiv.org/abs/2504.14870) | 联合正确性与工具调用次数，优化工具使用效率 | 已直接覆盖“少调用工具且答对”的方向；本项目聚焦可验证检索、Supporting Facts 和 Search Cost Sweep |
| [IKEA](https://arxiv.org/abs/2505.07596) | 根据内部知识边界决定是否调用外部搜索 | 已覆盖搜索时机和减少冗余检索；本项目使用更简单、可复现的成本与证据奖励作为主线 |
| [StepSearch](https://arxiv.org/abs/2505.15107) / [Code](https://github.com/Zillwang/StepSearch) | 信息增益、冗余处罚和逐步过程监督 | 说明逐步 Reward 已被研究；本项目第一版坚持结果奖励，过程奖励只作为后续扩展 |

### 基础工作与资源

- [ReAct](https://arxiv.org/abs/2210.03629)：Reasoning + Acting 的 Prompt Agent 基线；
- [Adaptive-RAG](https://arxiv.org/abs/2403.14403)：根据问题复杂度选择不同检索策略；
- [HotpotQA](https://arxiv.org/abs/1809.09600)：带句子级 Supporting Facts 的多跳 QA 数据集；
- [BM25](https://dl.acm.org/doi/10.1561/1500000019)：第一版可复现稀疏检索方法；
- [LoRA](https://arxiv.org/abs/2106.09685)：参数高效监督微调；
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)：GRPO 的代表性来源；
- [TRL](https://github.com/huggingface/trl)、[PEFT](https://github.com/huggingface/peft) 和 [Pyserini](https://github.com/castorini/pyserini)：计划使用的主要开源工具。

相关工作列表应随项目推进继续核对，但任何新增文献都不能自动转化为项目已实现功能或原创性声明。

## 18. 简历表述约束

项目完成前只能描述“计划、开发中或已完成的具体模块”。不得写入预测指标，不得把公开方法包装为原创。最终简历可描述问题、系统、训练方法和实验设计，但性能数字只能来自仓库内可追溯的真实实验结果。
