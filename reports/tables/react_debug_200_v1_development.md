# ReAct Debug 200条开发诊断与四Baseline Accuracy-Cost分析

> **分析日期：** 2026-08-28（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/react_debug_200_v1.json`
> **运行Git状态：** dirty（Commit `c94ef55cb3734a923871d59df4f3ee28f5ccda2b`）
> **GPU：** 物理GPU 3，通过`CUDA_VISIBLE_DEVICES=3`映射为进程内逻辑`cuda:0`
> **适用范围：** 固定200条HotpotQA Distractor Debug样本，不是正式实验或简历指标

## 1. 实验目的

ReAct是M4最后一个无训练Baseline。它与Fixed RAG共享同一个Qwen2.5-3B-Instruct、BM25、Top-5候选结果格式和固定数据，但把“是否搜索、搜索什么、何时回答”交给模型动态决定。

本次实验回答三个工程问题：

1. 前10条验收过的动态Agent Loop能否稳定扩展到固定200条；
2. Prompt ReAct是否会自然形成比固定检索更好的Accuracy-Cost权衡；
3. 当前失败主要来自Retriever未找到证据，还是Agent不会停止、回答或引用证据。

配置允许每题最多3次真实Search和4个Action。第4步仍输出Search时，Environment拒绝执行并记录`search_budget_exceeded`，因此超预算请求不会被错误计成第4次Retriever调用。

## 2. 完整性与可追溯性

- 运行前GPU 0、1、2均有他人进程，物理GPU 3完全空闲；本次只暴露GPU 3；
- 固定revision Qwen离线加载一次，随后顺序运行全部200条；
- `predictions.jsonl`和`answer_retrieval_evidence_metrics.jsonl`均为200行，`run.log`为213行；
- 200条预测全部通过严格领域对象恢复，样本顺序与固定Split Manifest完全一致；
- 从磁盘重新连接Gold后的全部Answer/Retrieval/Citation/Behavior/Token统计与Summary完全一致；
- 逐样本指标JSONL、文件大小和SHA256均与重新计算结果一致；
- 预测递归字段检查未发现Gold Answer、Gold Evidence或Supporting Facts标签字段；
- Summary记录`gold_loaded_only_after_generation=true`、`cuda_visible_devices="3"`、单张可见RTX 4090和固定代码/数据哈希；
- 完整200条的前10行预测与独立前10条实验逐字节SHA256一致，证明贪心生成与固定环境在相同输入上确定性复现。

服务器输出摘要：

| 文件 | 大小 | SHA256 |
| --- | ---: | --- |
| `predictions.jsonl` | 4,113,231 B | `78677adeb27972b7071ea363ec57265f773dd0f06510b62398e679c1c2d79c93` |
| `answer_retrieval_evidence_metrics.jsonl` | 127,897 B | `23d1634f22829c9d97c35ee0428b785ed76fdad8e46480f7d93e1cc9ecb982c1` |
| `summary.json` | 12,317 B | `a86c6689692fdf3465b26727fa000bcaa816e583b8c0710d54d765a0b9fb2af6` |
| `run.log` | 47,945 B | `e9c00cbcb31e6f92c6cc1ceb49de9fe47d88a578e054c0d420f0b8815a7bf057` |

## 3. ReAct总体结果

| 指标 | 结果 |
| --- | ---: |
| Sample Count | 200 |
| Valid / Error | 156 / 44 |
| Answer EM / F1 | 0.285 / 0.404673 |
| Mean Document Recall | 0.935 |
| Mean Retrieval Evidence Coverage | 0.936667 |
| 全部Gold文档/证据召回率 | 0.87 / 0.87 |
| Citation Evidence EM / F1 | 0.06 / 0.393833 |
| Actions（总计/均值） | 718 / 3.59 |
| Search Calls（总计/均值） | 518 / 2.59 |
| Duplicate Queries | 129 |
| Retrieved / Unique / Duplicate Documents | 2,585 / 1,228 / 1,357 |
| Input / Generated / Total Tokens | 1,480,384 / 20,666 / 1,501,050 |

输入Token占总Token的98.62%。多步Agent的主要成本不是生成短JSON或答案，而是每一步重新读取逐渐变长的Question、Search History和Observation。2,585个检索文档位置中52.50%是样本内重复文档，说明重复上下文进一步放大了成本。

44条失败的稳定错误分布：

| 错误 | 数量 | 含义 |
| --- | ---: | --- |
| `search_budget_exceeded` | 39 | 已执行3次Search，第4步仍请求Search而未回答 |
| `invalid_json` | 4 | 模型输出未通过严格Action Parser |
| `unknown_evidence` | 1 | Answer引用了当前Episode中未见的Evidence ID |

这些都是模型行为失败，不是程序异常；失败样本继续留在Answer、Evidence和成本指标分母中。

## 4. 四Baseline Accuracy-Cost对比

| 方法 | Answer EM | Answer F1 | Search Calls | Total Tokens | Valid / Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.210 | 0.268131 | 0 | 14,473 | 200 / 0 |
| Fixed RAG | 0.580 | 0.655965 | 200 | 159,697 | 200 / 0 |
| Fixed 2-Step | 0.635 | 0.708683 | 400 | 430,124 | 200 / 0 |
| ReAct | 0.285 | 0.404673 | 518 | 1,501,050 | 156 / 44 |

ReAct相对Direct净增加15条EM正确样本，但总Token约为Direct的103.71倍。相对Fixed RAG，ReAct多执行318次搜索、Token约为9.40倍，却少59条EM正确；相对Fixed 2-Step，多执行118次搜索、Token约为3.49倍，却少70条EM正确。在当前200条开发集和Prompt v1下，ReAct被Fixed RAG与Fixed 2-Step同时在质量和成本上支配，没有形成理想Accuracy-Cost前沿。

按`sample_id`严格配对的EM变化：

| 对比 | 两者都对 | 仅对方正确 | 仅ReAct正确 | 两者都错 |
| --- | ---: | ---: | ---: | ---: |
| Direct vs ReAct | 15 | 27 | 42 | 116 |
| Fixed RAG vs ReAct | 51 | 65 | 6 | 78 |
| Fixed 2-Step vs ReAct | 52 | 75 | 5 | 68 |

配对表比只看均值更具体：ReAct确实能纠正42条Direct错误，说明动态检索具有信息价值；但相对已提供稳定上下文的Fixed RAG，它只纠正6条，却破坏65条。这表明当前主要短板不是“模型完全不会用检索”，而是动态策略与多轮行为尚不稳定。

## 5. 搜索次数、质量和成本

| 实际Search次数 | 样本数 | 有效回答 | Answer EM | Answer F1 | 完整Gold Evidence | Mean Tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 29 | 29 | 0.482759 | 0.635661 | 22 | 2,017.34 |
| 2 | 24 | 23 | 0.458333 | 0.635452 | 22 | 5,031.67 |
| 3 | 147 | 104 | 0.217687 | 0.321426 | 130 | 8,991.75 |

不能把这张表解释为“搜索3次导致答案变差”，因为困难问题可能本来就更容易触发多次搜索，存在选择偏差。但它至少证明：当前模型在147条样本上搜满3次时，并没有把额外成本稳定转化为更高质量；相反，这一组包含绝大多数停止失败，平均Token约为一次搜索组的4.46倍。

200条中有109条至少出现一次精确重复Query，171条至少检索到一篇重复文档。Query字符串不同也可能返回高度重叠的Top-5，因此后续成本分析不能只统计`duplicate_queries`，还必须统计新增文档或新增Evidence的信息增量。

## 6. Retriever、Answer和Citation的职责分离

- 174/200条完整召回Gold Evidence；其中只有55条Answer EM正确，119条在证据已经可见时仍答错；
- 26条未完整召回Gold Evidence，其中2条仍靠已有证据或模型知识得到EM；
- 44条失败中有33条已经完整召回Gold Evidence，占75%；
- 156条有效回答中只有57条EM正确，条件EM为36.54%；
- 76条Citation Evidence F1为0，只有12条精确引用完整Gold Evidence。

这组数据说明三个指标衡量不同层次：

```text
Retrieval Coverage：正确证据是否曾进入Agent视野
Answer EM/F1：Agent最后是否给出正确答案
Citation EM/F1：Agent最后是否引用了正确且不过量的句子
```

高Retrieval Coverage不能替代Answer与Citation评价。当前Agent的大量失败发生在“已经找到证据以后”，所以只继续调BM25或只奖励Evidence Recall无法解决主要问题。

## 7. 对M5 SFT设计的直接启示

SFT不应只教模型输出合法JSON，还必须覆盖以下行为：

1. **充分证据后的停止：** Observation已经包含两跳证据时立即Answer，不继续重复Search；
2. **Query信息增量：** 第二Query应针对缺失桥接实体，避免原Query或同义Query反复返回相同Top-5；
3. **短答案约束：** 当前不少预测把解释性整句作为Answer，导致语义接近但EM/F1下降；
4. **真实Evidence引用：** 只引用当前Trajectory已见、真正支持答案的句子ID；
5. **预算边界：** 剩余预算为0时必须Answer，不能再次Search。

这也支持后续Reward采用Answer、Evidence、Search Cost和Invalid Action的组合：只奖励检索覆盖可能继续鼓励重复搜索，只惩罚Search又可能让Agent过早停止。

## 8. Go/No-Go结论

### M4工程验收：GO

Direct、Fixed RAG、Fixed 2-Step和ReAct四个无训练Baseline均已在相同200条Debug样本上形成可回读预测、逐样本指标、成本和配对结果。ReAct的失败被严格记录且可追溯，没有程序崩溃、跨题状态泄漏、Gold提前读取或事务输出损坏。因此M4开发诊断链路已经闭合。

### 进入M5设计：Conditional GO

可以开始设计最小SFT轨迹构造与过滤规则，但在正式生成大规模SFT数据前，应先建立当前M4代码的干净Git快照并重跑关键Baseline，确保训练数据规则对应唯一代码版本。SFT必须先用小规模轨迹验证停止、格式、Query和Evidence行为，不能直接生成3,000～20,000条。

### 发布与简历使用：NO-GO

四Baseline结果均来自dirty工作区和HotpotQA Distractor按题候选池。尚未在干净Commit上重跑，也不是FullWiki或正式Test结果，因此本文中的提升、下降和成本数字都不能直接写入简历。
