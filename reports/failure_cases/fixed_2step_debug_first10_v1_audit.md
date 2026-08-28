# Fixed 2-Step Debug 前10条开发诊断与Baseline配对审计

> **审计日期：** 2026-08-28（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/fixed_2step_debug_first10_v1.json`
> **运行Git状态：** dirty
> **GPU：** 物理GPU 0，通过`CUDA_VISIBLE_DEVICES=0`映射为进程内逻辑`cuda:0`
> **适用范围：** 固定Debug划分前10条，不是正式实验或简历指标

## 1. 审计目的

Fixed 2-Step先用原问题执行一次BM25 Top-5，再让Qwen根据首轮结果生成第二个Search Query，执行第二次Top-5检索，最后让同一个Qwen基于两轮去重上下文回答。

本审计把相同10条样本上的Direct、Fixed RAG与Fixed 2-Step按`sample_id`严格连接，回答四个问题：

1. 第二次模型生成的Query是否带来新的有效证据；
2. 更多证据是否转化为更高Answer EM/F1；
3. 两次搜索产生了多少重复文档和Token成本；
4. 失败来自检索不完整、Query偏移、Reader选择错误，还是官方字符串指标的边界。

审计只描述Question、生成Query、检索结果、Prediction和Gold之间可观察的关系，不把结果文本当作模型隐藏推理过程。

## 2. 运行与完整性

- 运行前检查4张RTX 4090：物理GPU 0、1、3空闲，GPU 2有他人进程；本次只暴露物理GPU 0；
- 固定revision Qwen离线加载一次，10条样本共完成20次搜索、10次Query生成和10次Answer生成；
- 10/10条预测有效，错误数为0，10条都真正完成第二次搜索；
- `predictions.jsonl`和`answer_retrieval_metrics.jsonl`均为10行，严格领域对象回读通过；
- 预测、指标、Summary和Split Manifest中的样本顺序完全一致；
- 从磁盘重新连接Gold并计算出的Answer、Retrieval、Search与Token汇总和Summary完全一致；
- 预测与指标文件的大小、SHA256均与Summary记录一致；递归字段检查未发现Gold Answer、Gold Evidence或Supporting Facts标签字段；
- Summary记录`gold_loaded_only_after_generation=true`、`cuda_visible_devices="0"`、`visible_gpu_count=1`和GPU名称；
- 输出目录通过同父目录临时目录整体发布，最终只包含三份完整文件。

服务器输出摘要：

| 文件 | 大小 | SHA256 |
| --- | ---: | --- |
| `predictions.jsonl` | 102,297 B | `e06543396bc2919ef47f20fdb2f5ad3be4482c0607510942ebe4293d4cacf95e` |
| `answer_retrieval_metrics.jsonl` | 4,689 B | `ce7a7ed057736d5745c756e662e3ab144196688df55352a0caa3070aa79f3d72` |
| `summary.json` | 6,055 B | `56cadd45c700f3169bca33e9b6692b88bb4917d01c880ee5aec3fcefb423e915` |

## 3. 总体Accuracy-Cost对比

| 指标 | Direct | Fixed RAG | Fixed 2-Step |
| --- | ---: | ---: | ---: |
| Sample Count | 10 | 10 | 10 |
| Valid / Error | 10 / 0 | 10 / 0 | 10 / 0 |
| Answer EM | 0.10 | 0.40 | 0.30 |
| Answer F1 | 0.23 | 0.49 | 0.39 |
| Search Calls | 0 | 10 | 20 |
| Total Tokens | 699 | 7,195 | 18,956 |
| Mean Total Tokens | 69.9 | 719.5 | 1,895.6 |

Fixed 2-Step比Direct多答对2条，但总Token约为Direct的27.12倍；相对Fixed RAG，它多执行10次搜索、多消耗11,761 Token，总Token约为2.63倍，却少答对1条。该结果说明“搜索更多”并不保证答案更准，正是BudgetRAG-RL需要研究的Accuracy-Cost矛盾。

Fixed 2-Step共读取18,740个输入Token、生成216个Token。Query阶段消耗9,446 Token，Answer阶段消耗9,510 Token；两阶段读取的检索上下文合计14,679 Token。额外成本主要来自两次长上下文模型调用，而不是短答案本身。

这些数字只来自固定前10条和dirty代码状态，不能据此声称Fixed 2-Step总体不如Fixed RAG，也不能用于简历。

## 4. Retriever与重复信息诊断

| 指标 | Fixed RAG | Fixed 2-Step | 差值 |
| --- | ---: | ---: | ---: |
| Mean Document Recall | 0.80 | 0.90 | +0.10 |
| Mean Evidence Coverage | 0.75 | 0.866667 | +0.116667 |
| 全部Gold文档召回率 | 0.60 | 0.80 | +0.20 |
| 全部Gold证据覆盖率 | 0.60 | 0.80 | +0.20 |

第二次搜索确实把完整Gold覆盖样本从6条提高到8条，但Answer EM从0.40降为0.30。这表明Retriever指标改善只是必要条件之一，并不是Reader正确作答的充分条件。

10个第二Query都没有与原问题完全相同，因此`duplicate_query_count=0`；但两轮共返回100个文档位置，只得到66个唯一文档，34个位置是跨轮重复。最少重复1篇，最多重复4篇。由此可见，只检查Query字符串是否重复会低估Over-search，还需要检查新检索带来的信息增量。

## 5. 逐样本配对审计

| # | 第二Query | Gold | Fixed → Fixed 2-Step | 覆盖变化 | 重复/唯一文档 | 可观察诊断 |
| ---: | --- | --- | --- | --- | ---: | --- |
| 1 | `Johnny Galecki roles` | Johnny Galecki | Johnny Galecki → Johnny Galecki（1→1） | 1.0/1.0 → 1.0/1.0 | 4 / 6 | Direct已经答对，首轮也已完整覆盖；第二轮只新增1篇且没有答案收益，是明确的Over-search案例。 |
| 2 | `1985–86 Segunda División teams promoted to Primera División` | RCD Mallorca | RCD Mallorca → RCD Mallorca（1→1） | 1.0/1.0 → 1.0/1.0 | 4 / 6 | 第二Query相关，但首轮已经答对且证据完整；额外搜索没有可见收益。 |
| 3 | `Jeremy Lloyd 'Allo 'Allo! birth year` | 1930 | 1930 → 1930（1→1） | 1.0/1.0 → 1.0/1.0 | 3 / 7 | Query准确表达第二跳，但一次检索已足够；仍属于固定第二次搜索成本。 |
| 4 | `wife of founder of Islam novel` | The Jewel of Medina | Muhammad → Rome Haul（0→0） | 0.5/0.333333 → 0.5/0.333333 | 4 / 6 | Query过于泛化，没有找回目标小说；第二轮无检索增益且答案漂移到另一作品。 |
| 5 | `Doug Liman directorial career` | Douglas Eric `"Doug` | Doug Liman → Doug Liman（0→0，F1 0.4） | 1.0/1.0 → 1.0/1.0 | 4 / 6 | 语义上指向正确人物，但Gold疑似截断；官方指标必须原样保留，不能私自修补。第二轮没有效果收益。 |
| 6 | `Lebanon High School location` | Sullivan County | Wilson County → Wilson County（0→0） | 0.5/0.333333 → 1.0/1.0 | 3 / 7 | 第二轮把Gold证据找全，但Reader仍选择错误的同名学校县名；属于检索改进未转化为答案改进。 |
| 7 | `1916 French document Spirit possession` | Manifesto of the Sixteen | Anarchism → Manifeste des seize（0→0） | 0.5/0.5 → 1.0/1.0 | 1 / 9 | Query混入无关短语，但检索最终覆盖完整；预测是Gold标题的法语形式，语义接近却被官方英文字符串EM/F1记0。 |
| 8 | `Russell Kane cast` | Diane Morgan | Russell Kane → Russell Kane（0→0） | 1.0/1.0 → 1.0/1.0 | 3 / 7 | 首轮错误候选进入第二Query，第二轮继续围绕错误人物搜索；完整证据下仍未求出两档节目人物交集。 |
| 9 | `famed director starred alongside Johnny Depp and Faye Dunaway` | Jerry Lewis | Jerry Lewis → Joe Dante（1→0） | 1.0/1.0 → 1.0/1.0 | 4 / 6 | Fixed一次搜索已经正确；增加上下文后Reader反而改选错误人物，是搜索非单调改善的直接反例。 |
| 10 | `1998 Paul Simon album UK chart` | David Gray | Colm Mac Con Iomaire → Paul Simon（0→0） | 0.5/0.333333 → 0.5/0.333333 | 4 / 6 | 第二Query被首轮错误实体`Paul Simon`锚定，没有找回David Gray，属于Query漂移与Under-search并存。 |

相对Fixed RAG的EM配对类别：

| 类别 | 数量 | Sample序号 |
| --- | ---: | --- |
| 两者都正确 | 3 | 1、2、3 |
| 仅Fixed RAG正确 | 1 | 9 |
| 仅Fixed 2-Step正确 | 0 | — |
| 两者都错 | 6 | 4、5、6、7、8、10 |

## 6. 对BudgetRAG-RL的意义

本次诊断已经展示了成本感知Agent必须学会的三种判断：

- **何时停止：** 第1、2、3、5条首轮已经足够，固定执行第二轮只增加成本；
- **搜索什么：** 第4、8、10条第二Query沿着泛化或错误实体继续搜索，没有补足真正缺失的桥接信息；
- **证据够了以后如何回答：** 第6、7、8、9条在完整Gold覆盖下仍未获得官方EM，说明仅优化Retriever或增加Search Reward不足以解决全部错误。

这也解释了为什么后续Reward需要同时考虑Answer、Evidence/Search Cost和Invalid Action：只奖励召回可能鼓励模型持续搜索，只惩罚搜索又可能加重Under-search。最终目标不是固定少搜或固定多搜，而是根据当前State决定继续Search还是Answer。

## 7. Go/No-Go结论

### 工程扩展：Conditional GO

真实批量入口、单模型复用、第二Query协议、两次检索、去重上下文、Gold后连接、严格JSONL、事务发布和多维成本统计全部通过前10条验收。虽然效果没有超过Fixed RAG，但这正是有效的开发诊断，并形成了Over-search、Query漂移、检索增益未转化、Reader退化和字符串指标边界等可复现案例。因此可以进入完整200条配置和无GPU预检。

### 发布与简历使用：NO-GO

- 样本仅10条；
- 运行Git为dirty，不能对应唯一发布快照；
- 尚未完成完整200条Fixed 2-Step和三Baseline配对；
- 当前使用HotpotQA Distractor按题候选池，不是FullWiki检索；
- 至少两条存在Gold截断或跨语言别名等官方字符串指标边界。

因此本报告只用于工程决策和学习，不把`EM=0.30`、`F1=0.39`或任何前10条比较写入简历。
