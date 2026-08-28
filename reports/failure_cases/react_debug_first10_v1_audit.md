# ReAct Debug 前10条开发诊断与Baseline配对审计

> **审计日期：** 2026-08-28（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/react_debug_first10_v1.json`
> **运行Git状态：** dirty（Commit `c94ef55cb3734a923871d59df4f3ee28f5ccda2b`）
> **GPU：** 物理GPU 0，通过`CUDA_VISIBLE_DEVICES=0`映射为进程内逻辑`cuda:0`
> **适用范围：** 固定Debug划分前10条，不是正式实验或简历指标

## 1. 本次验证了什么

ReAct与Fixed RAG最大的区别不是换了Retriever或模型，而是把检索控制权交给Qwen：每一步模型都能输出`Search(query)`或`Answer(answer, evidence)`。搜索后，新的Observation会加入Trajectory并进入下一轮Prompt，直到模型回答、动作失败、搜索预算耗尽或达到步骤上限。

本次运行首次批量验证了下面这条真实闭环：

```text
Question
  → Qwen生成Action
  → 严格Parser
  → Search时调用按题BM25并更新State
  → 下一轮Prompt携带历史和Observation
  → Answer或错误终止
```

配置为BM25 Top-5、最多3次真实搜索、最多4次Action、单步最多生成128 Token。`max_steps=4`比搜索预算多1，是为了让Agent用完3次搜索后仍有一次回答机会；如果第4步仍输出Search，Environment会拒绝该动作并记为`search_budget_exceeded`，不会虚构第4次Retriever调用。

## 2. 完整性与可追溯性

- 运行前检查4张RTX 4090：物理GPU 0、1、3空闲，GPU 2有他人进程；本次只暴露物理GPU 0；
- Qwen2.5-3B-Instruct固定revision离线加载一次，10条样本全部完成运行；
- `predictions.jsonl`与`answer_retrieval_evidence_metrics.jsonl`均为10行，完整日志为23行；
- 严格领域对象回读、样本顺序、从磁盘重新连接Gold后的指标重算、指标JSONL和Summary一致性全部通过；
- 预测与指标文件大小及SHA256均与Summary记录一致；预测递归字段检查未发现Gold Answer、Gold Evidence或Supporting Facts标签字段；
- Summary记录`gold_loaded_only_after_generation=true`、`cuda_visible_devices="0"`、`visible_gpu_count=1`和RTX 4090名称；
- 3条失败均为模型在第4步仍请求Search导致的`search_budget_exceeded`，实际搜索次数仍严格限制为3。

服务器输出摘要：

| 文件 | 大小 | SHA256 |
| --- | ---: | --- |
| `predictions.jsonl` | 200,721 B | `864e9c0732e6b56bfa413a7ba9ce1f763bdf1143684b293392e3dcab9282b875` |
| `answer_retrieval_evidence_metrics.jsonl` | 6,402 B | `90e5b7b364c81590731f5f514303cc049e15ed56d747230e4df74d8c4e8a35dc` |
| `summary.json` | 6,215 B | `e481bcc9c10170e597a93927420f6e8f3de9eb79d41b851efad3d355cbc2bb4e` |
| `run.log` | 3,580 B | `5ecf62a62ac403985da04df599b597c656c90f023ad4b3f38943f6e96d5ceab4` |

## 3. 总体结果

| 指标 | ReAct前10条 |
| --- | ---: |
| Sample Count | 10 |
| Valid / Error | 7 / 3 |
| Answer EM | 0.20 |
| Answer F1 | 0.34 |
| Mean Document Recall | 0.90 |
| Mean Retrieval Evidence Coverage | 0.866667 |
| 全部Gold文档/证据召回率 | 0.80 / 0.80 |
| Citation Evidence EM / F1 | 0.00 / 0.263333 |
| Search Calls（总计/均值） | 26 / 2.6 |
| Actions（总计/均值） | 36 / 3.6 |
| Duplicate Queries | 10 |
| Retrieved / Unique / Duplicate Documents | 130 / 60 / 70 |
| Input / Generated / Total Tokens | 74,271 / 991 / 75,262 |

不能把`Document Recall=0.90`理解成模型已经会正确回答。Retriever评价的是“历史搜索是否曾把Gold文档找回来”，Answer评价的是“最终有没有输出正确答案”，Citation评价的是“最终Answer动作引用的句子是否匹配Gold”。本次8/10条已经找全Gold文档和Gold句子，但Answer EM只有2/10、Citation Evidence EM为0，说明停止决策、证据使用和精确引用仍是明显问题。

## 4. 与前三个Baseline的Accuracy-Cost对比

| 方法 | Answer EM | Answer F1 | Search Calls | Total Tokens | Valid / Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.10 | 0.23 | 0 | 699 | 10 / 0 |
| Fixed RAG | 0.40 | 0.49 | 10 | 7,195 | 10 / 0 |
| Fixed 2-Step | 0.30 | 0.39 | 20 | 18,956 | 10 / 0 |
| ReAct | 0.20 | 0.34 | 26 | 75,262 | 7 / 3 |

ReAct相对Direct多答对1条，但相对Fixed RAG和Fixed 2-Step没有形成质量优势，而且成本最高。ReAct总Token约为Fixed 2-Step的3.97倍，原因是每轮生成都会重新读取Question、全部历史Action和累计Observation；动态循环的成本不能只看最终答案长度。

这10条中，ReAct与Fixed RAG同时答对第1、2条；Fixed RAG单独答对第3、9条；ReAct没有单独超过Fixed RAG的样本。这个配对结果只用于定位行为缺陷，样本过少且运行Git为dirty，不能据此宣称ReAct总体劣于Fixed RAG。

## 5. 逐样本行为诊断

| # | 搜索次数 | Gold → Prediction | 终止 | 关键行为 |
| ---: | ---: | --- | --- | --- |
| 1 | 3 | Johnny Galecki → Johnny Galecki | 正常回答 | 第1次已召回完整证据，随后改写一次并精确重复一次Query；15个检索位置中9个是重复文档，答案正确但明显Over-search。 |
| 2 | 2 | RCD Mallorca → RCD Mallorca | 正常回答 | 第1次已获得完整证据，第2次完全重复Query和Top-5，答案不变，属于可避免搜索。 |
| 3 | 3 | 1930 → 22 July 1930 | 正常回答 | 第2次已形成准确第二跳Query，第3次又完全重复；语义答案包含Gold，但严格EM为0、F1为0.5。 |
| 4 | 3 | The Jewel of Medina → The Constant Gardener | 正常回答 | 同一个宽泛Query连续执行3次，结果完全不变且只召回一半Gold文档，是重复搜索和Retrieval Miss并存。 |
| 5 | 2 | Douglas Eric `"Doug` → Doug Liman | 正常回答 | 第1次已完整召回，第2次完全重复；预测语义指向目标人物，但原始Gold疑似截断，官方F1仍只能如实记0.4。 |
| 6 | 1 | Sullivan County → Wilson County | 正常回答 | 只搜索一次便提前停止；同名学校消歧失败，只召回一半Gold文档，属于Under-search/Premature Stop。 |
| 7 | 3 | Manifesto of the Sixteen → 无答案 | 超预算Search | 第3次已完整召回目标文档，但第4步仍重复Search而不Answer，最终被Environment拒绝，是“证据够了却不会停”。 |
| 8 | 3 | Diane Morgan → 无答案 | 超预算Search | 前两次已经完整召回且Top-5几乎不变，第4步仍请求重复Search；这是最直接的Over-search和停止失败案例。 |
| 9 | 3 | Jerry Lewis → Joe Dante | 正常回答 | 第1次检索出现Jerry Lewis且最终完整覆盖Gold，但后续Query逐渐丢失关键约束，最终选择语料中无关人物，属于Query Drift/Reader错误。 |
| 10 | 3 | David Gray → 无答案 | 超预算Search | 第1、3次结果相同且已看到David Gray，仍在第4步继续Search；属于重复行为、证据忽略和停止失败。 |

## 6. 本次最重要的学习结论

1. **“动态”不等于“自适应得好”。** ReAct拥有选择权，但未经训练的3B模型仍会重复Query、重复读取文档和耗尽预算。
2. **Search Budget是硬安全边界，不是学会停止。** 环境可以阻止第4次真实搜索，却不能替模型生成正确Answer；因此还需要SFT和后续Cost Reward教授行为。
3. **找到证据只是必要条件。** 高Retrieval Coverage与低Answer/Citation分数同时出现，说明Policy还要学会读懂证据、选择答案和引用正确句子。
4. **多步Agent的主要成本是重复输入。** 74,271个输入Token远高于991个生成Token；Trajectory越长，每轮Prompt越长，Over-search会放大计算成本。
5. **Reward不能只奖励检索召回。** 如果只奖励Evidence Recall，第7、8、10条可能在证据已经足够后继续搜索；后续必须同时考虑Answer、Evidence、Search Cost和Invalid Action。

## 7. Go/No-Go结论

### 工程扩展：Conditional GO

真实模型、严格Action、BM25 Environment、Trajectory、无Gold批量生成、Gold后连接、三层评价、动态成本统计和事务式输出均已通过前10条验收。所有失败都是被正确记录的模型行为，而不是程序崩溃或数据串题。因此可以进入ReAct完整200条开发诊断，但在扩展前应先固定本次审计结论和运行配置。

### 进入SFT：NO-GO

- 有效回答率只有70%，3/10因不会停止而超预算；
- 10次重复Query、70个重复文档位置显示Over-search明显；
- Citation Evidence EM为0，证据引用行为尚不稳定；
- 尚未完成完整200条ReAct及四Baseline配对。

因此当前仍处于M4.5，不能开始正式SFT数据生成，更不能进入GRPO。

### 发布与简历使用：NO-GO

本次仅10条固定Debug样本，且运行对应dirty工作区。`EM=0.20`、`F1=0.34`、平均搜索2.6次等数字只服务开发判断，不作为正式实验、公开效果结论或简历数字。
