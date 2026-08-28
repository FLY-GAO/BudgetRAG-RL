# Fixed RAG Debug 前10条开发诊断与Direct配对审计

> **审计日期：** 2026-08-27（Asia/Shanghai）
> **状态：** development diagnostic
> **Fixed配置：** `configs/evaluation/fixed_rag_debug_first10_v1.json`
> **运行Git状态：** Commit `c94ef55cb3734a923871d59df4f3ee28f5ccda2b`，dirty
> **GPU：** 物理GPU 3，进程内逻辑`cuda:0`
> **适用范围：** 固定Debug划分前10条，不是正式实验或简历指标

## 1. 审计目的

本审计把相同10条样本上的Direct与Fixed RAG结果按`sample_id`严格连接，回答三个问题：

1. 固定原问题BM25 Top-5是否让Qwen答对了更多问题；
2. 失败来自Top-5没有找全Gold证据，还是证据已经找全但模型仍未正确使用；
3. 相比Question-only Direct，固定检索增加了多少Search与Token成本。

审计只依据Question、Prediction、Gold、Supporting Facts和实际Top-5 Observation描述可观察行为，不从最终答案臆测模型隐藏推理过程。

## 2. 运行与完整性

- 第一次尝试选择物理GPU 1；检查后该卡被其他进程占满，模型加载因显存不足退出。失败发生在生成和输出目录创建前，核验确认没有留下半成品；
- 随后选择完全空闲的物理GPU 3，固定revision模型离线加载并完成10条生成；
- 10/10条预测均为有效非空输出，错误数为0，没有样本达到64 Token生成上限；
- `predictions.jsonl`和`answer_retrieval_metrics.jsonl`均为10行，严格领域对象回读通过；
- 预测、指标、Summary和Split Manifest中的样本顺序完全一致；
- 每条结果固定执行1次原问题BM25 Top-5搜索，共10次；
- Summary记录`gold_loaded_only_after_generation=true`，运行进程只看见物理GPU 3映射的一张逻辑GPU；
- 输出文件大小、SHA256与Summary内记录一致。

服务器输出摘要：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `349af9ff19dbb7c1b5f55c376d90baa9a6ddc183ec5e4a78cd72b37904c61f77` |
| `answer_retrieval_metrics.jsonl` | `401c74b77d800a41a3a826a74750a8585ac473a3b921d71bacd1219255de1d46` |
| `summary.json` | `2f5f65c8bdeb5b51f78490e0e8e210b373fd05facf7e1cd2d70d9c569143706b` |

## 3. 总体Accuracy-Cost对比

| 指标 | Direct | Fixed RAG Top-5 | 差值 |
| --- | ---: | ---: | ---: |
| Sample Count | 10 | 10 | 0 |
| Valid / Error | 10 / 0 | 10 / 0 | 0 / 0 |
| Answer EM | 0.10 | 0.40 | +0.30 |
| Answer F1 | 0.23 | 0.49 | +0.26 |
| Answer Precision | 0.25 | 0.50 | +0.25 |
| Answer Recall | 0.216667 | 0.483333 | +0.266666 |
| Search Calls | 0 | 10 | +10 |
| Input Tokens | 649 | 7,152 | +6,503 |
| Generated Tokens | 50 | 43 | -7 |
| Total Tokens | 699 | 7,195 | +6,496 |
| Mean Total Tokens | 69.9 | 719.5 | +649.6 |

Fixed RAG在这10条上多答对3条，但总Token约为Direct的10.29倍，增加约929.3%。Fixed的6,373个Retrieved Context Token占总Token的88.58%，因此额外成本主要来自Top-5文档，而不是最终答案生成。

这只是固定前10条的小样本开发诊断，不能据此声称总体提升，也不能直接用于简历。它的价值是证明项目已经可以同时测量Accuracy与Cost，而不是只报告准确率。

## 4. Retriever诊断

| 指标 | Fixed RAG Top-5 |
| --- | ---: |
| Mean Document Recall | 0.80 |
| Mean Evidence Coverage | 0.75 |
| 全部Gold文档召回率 | 0.60 |
| 全部Gold证据覆盖率 | 0.60 |

10条中有6条完整找回全部Gold文档与句子，其中4条Answer EM正确，2条仍未严格答对。另4条检索不完整样本全部答错。该现象在这批样本上说明：完整检索可能是多跳回答的重要前提，但不是充分条件；Reader仍可能在完整证据中选择错误实体或无法完成关系连接。

## 5. 逐样本配对审计

| # | Direct → Fixed | Gold | Direct / Fixed EM | 检索覆盖 | Token增量 | 可观察诊断 |
| ---: | --- | --- | --- | --- | ---: | --- |
| 1 | Johnny Galecki → Johnny Galecki | Johnny Galecki | 1 / 1 | Doc 1.0；Evidence 1.0 | +674 | 两者都正确。Fixed完整找回`Johnny Galecki`与`Rings`，但没有增加答案收益，是固定检索产生Over-search成本的具体样本。 |
| 2 | Real Betis → RCD Mallorca | RCD Mallorca | 0 / 1 | Doc 1.0；Evidence 1.0 | +709 | Fixed完整找回联赛与球队两篇Gold文档，纠正了Direct的候选球队选择。 |
| 3 | 1946 → 1930 | 1930 | 0 / 1 | Doc 1.0；Evidence 1.0 | +657 | Fixed找回`'Allo 'Allo!`与`Jeremy Lloyd`，正确完成“识别编剧→读取出生年份”的两跳连接。 |
| 4 | Khalīlah wa-lāmūs → Muhammad | The Jewel of Medina | 0 / 0 | Doc 0.5；Evidence 0.333333 | +693 | Top-5包含`Muhammad`但漏掉目标小说`The Jewel of Medina`；模型返回了创始人而不是小说名，是明显Under-search候选。 |
| 5 | Doug Liman → Doug Liman | Douglas Eric "Doug | 0 / 0 | Doc 1.0；Evidence 1.0 | +657 | 两种方法语义上都指向正确人物，但Gold文本疑似截断。官方EM/F1必须保留为0/0.4，不能私自修补Gold或预测。 |
| 6 | Williamson County → Wilson County | Sullivan County | 0 / 0 | Doc 0.5；Evidence 0.333333 | +408 | Top-5混入多所同名Lebanon High School，包含`Grantham`但漏掉Gold学校文档；Fixed缩小了词面差异，却仍是错误县名。 |
| 7 | The Citizen's Manifesto → Anarchism | Manifesto of the Sixteen | 0 / 0 | Doc 0.5；Evidence 0.5 | +726 | Top-5找回`Anarchism`但漏掉目标文档`Manifesto of the Sixteen`，模型返回描述所属思想而非文档名。 |
| 8 | Lenny Henry → Russell Kane | Diane Morgan | 0 / 0 | Doc 1.0；Evidence 1.0 | +643 | Gold文档和句子全部可见，但模型仍选错两档节目的人物交集；这是Reader证据使用/关系连接失败，而非Retriever漏检。 |
| 9 | Martin Scorsese → Jerry Lewis | Jerry Lewis | 0 / 1 | Doc 1.0；Evidence 1.0 | +442 | Fixed完整找回`Arizona Dream`与`Jerry Lewis`，正确完成共演关系和人物属性连接。 |
| 10 | Madonna → Colm Mac Con Iomaire | David Gray | 0 / 0 | Doc 0.5；Evidence 0.333333 | +887 | Top-5包含`Colm Mac Con Iomaire`但漏掉`David Gray`，模型返回了可见的错误歌手；是明显Under-search候选。 |

配对类别：

| 类别 | 数量 | Sample序号 |
| --- | ---: | --- |
| Direct与Fixed都正确 | 1 | 1 |
| 仅Fixed正确 | 3 | 2、3、9 |
| 仅Direct正确 | 0 | — |
| 两者都错 | 6 | 4、5、6、7、8、10 |

## 6. 对BudgetRAG-RL的意义

这10条已经同时展示了项目要处理的两种浪费：

- **Over-search：** 第1条Direct无需检索就能答对，Fixed仍固定搜索并额外消耗674 Token；理想Agent应该考虑直接Answer。
- **Under-search：** 第4、6、7、10条只执行原问题一次检索后漏掉至少一篇Gold文档；理想Agent应该根据首轮Observation生成第二跳Query，而不是立即回答。

同时，第8条说明增加搜索并不一定解决所有问题：证据已经完整出现，失败位于可观察的Reader使用阶段。后续Agent、SFT和Reward不能把所有错误都粗暴归因于“搜索不够”。

## 7. Go/No-Go结论

### 工程扩展：Conditional GO

入口、模型复用、逐题BM25、Gold后连接、严格JSONL和多维汇总均通过真实10条验收。结果也同时产生了检索完整、检索不完整、Fixed纠错、无收益搜索和完整证据仍答错等案例，足以支持下一步扩展到固定200条Debug开发诊断。

### 发布与简历使用：NO-GO

- 样本仅10条；
- 运行Git为dirty，不能对应唯一发布快照；
- 尚未完成完整200条Fixed RAG与Direct配对统计；
- 当前仍是HotpotQA Distractor按题候选池，不是FullWiki检索；
- 第5条存在Gold形式异常，必须在完整失败分析中继续保留。

因此本报告只用于工程决策和学习，不把`EM=0.40`、`F1=0.49`或任何小样本提升写入简历。
