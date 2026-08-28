# Fixed 2-Step Debug 200条开发诊断与三Baseline对比

> **报告日期：** 2026-08-28（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/fixed_2step_debug_200_v1.json`
> **运行Git：** Commit `c94ef55cb3734a923871d59df4f3ee28f5ccda2b`，dirty
> **GPU：** 物理GPU 0，通过`CUDA_VISIBLE_DEVICES=0`映射为进程内逻辑`cuda:0`
> **适用范围：** 固定HotpotQA Distractor Debug 200条，不是正式Test或简历指标

## 1. 实验目的

Fixed 2-Step在Fixed RAG的一次原问题检索之后，增加一次由Qwen根据首轮Observation生成Query的搜索，再让同一个Qwen使用两轮去重后的上下文回答。本实验在相同200个固定样本上比较：

1. 第二次搜索能否改善Gold文档和句子覆盖；
2. Retriever改善能否转化为Answer EM/F1；
3. 相比Direct与Fixed RAG增加多少Search和Token成本；
4. 固定多搜产生了哪些纠错、退化和重复信息案例。

三种Baseline使用相同Qwen模型和revision。所有比较都按`sample_id`连接同一批200条，不比较不同样本集合的平均数。

## 2. 完整性与可追溯性

- 运行前确认物理GPU 0、1、3空闲，GPU 2有他人进程；本次仅暴露物理GPU 0；
- 200/200条预测有效，错误数为0，全部完成两次搜索；
- 预测和指标JSONL各200行，严格领域对象恢复通过；
- 固定首尾ID及完整顺序与Split Manifest一致；
- 从磁盘结果重新连接Gold、计算逐样本和汇总指标，与Summary完全一致；
- 预测和指标大小、SHA256与Summary记录一致；
- 递归字段检查未发现Gold Answer、Gold Evidence或Supporting Facts标签字段；
- Summary记录生成结束后才连接Gold，并记录单张可见RTX 4090及`CUDA_VISIBLE_DEVICES=0`；
- Query和Answer生成均没有样本达到64 Token上限。

输出摘要：

| 文件 | 大小 | SHA256 |
| --- | ---: | --- |
| `predictions.jsonl` | 2,276,029 B | `b9a6d77dad0c46f1f5a9b9da330b14cca308ec5d74f4686d2b5fb5c3438206a0` |
| `answer_retrieval_metrics.jsonl` | 93,344 B | `c6468d7121ad426d050cf64b0f03aa139d5ffb38accb2aa68c13252c499aea42` |
| `summary.json` | 12,146 B | `589f3c97e863bbba32dcb716961d0ecde39515149457e52b84725b951fe754d4` |

## 3. 三Baseline Accuracy-Cost结果

| 指标 | Direct | Fixed RAG | Fixed 2-Step |
| --- | ---: | ---: | ---: |
| Sample Count | 200 | 200 | 200 |
| Valid / Error | 200 / 0 | 200 / 0 | 200 / 0 |
| Answer EM | 0.210000 | 0.580000 | 0.635000 |
| Answer F1 | 0.268131 | 0.655965 | 0.708683 |
| Mean Document Recall | — | 0.877500 | 0.962500 |
| Mean Evidence Coverage | — | 0.874167 | 0.960000 |
| Search Calls | 0 | 200 | 400 |
| Total Tokens | 14,473 | 159,697 | 430,124 |
| Mean Total Tokens | 72.365 | 798.485 | 2,150.620 |

相对Fixed RAG，Fixed 2-Step：

- EM提高0.055，即净增加11条严格正确；
- F1提高约0.052719；
- Mean Document Recall提高0.085；
- Mean Evidence Coverage提高约0.085833；
- Search Calls增加200次，恰好翻倍；
- Total Token增加270,427，约为Fixed RAG的2.69倍。

相对Direct，Fixed 2-Step净增加85条EM正确，但Total Token增加415,651，约为Direct的29.72倍。该结果不是“Fixed 2-Step一定更好”，而是Accuracy-Cost曲线上的另一个固定策略点：它用明显更高成本换取一部分准确率。

## 4. Fixed RAG与Fixed 2-Step配对

| 类别 | 数量 | 含义 |
| --- | ---: | --- |
| 两者都正确 | 104 | 第二次搜索没有改变严格正确性 |
| 仅Fixed RAG正确 | 12 | 第二次搜索或新增上下文导致答案退化，或触发字符串指标边界 |
| 仅Fixed 2-Step正确 | 23 | 第二Query/上下文帮助纠错 |
| 两者都错误 | 61 | 更多搜索仍未解决问题 |

23条新增正确减去12条退化，得到净增加11条，这与总体EM从116/200上升到127/200完全一致。只报告“多答对23条”会忽略搜索导致的负收益样本，因此配对统计是必要的。

相对Direct，Fixed 2-Step的配对为：两者都正确36条、仅Direct正确6条、仅Fixed 2-Step正确91条、两者都错67条。即使搜索总体明显优于Question-only，仍存在6条Direct原本正确而两次搜索后失败的反例。

## 5. Retriever增益与答案转化

| 诊断 | 数量/结果 |
| --- | ---: |
| Evidence Coverage提高 | 33条 |
| Evidence Coverage不变 | 167条 |
| Evidence Coverage降低 | 0条 |
| Fixed 2-Step完整覆盖Gold Evidence | 185条 |
| Fixed 2-Step未完整覆盖 | 15条 |
| 完整覆盖组Answer EM | 0.664865 |
| 未完整覆盖组Answer EM | 0.266667 |

第二轮合并采用first-seen去重并保留首轮结果，因此Evidence Coverage不会因新增搜索下降。Fixed RAG原有153条完整覆盖，Fixed 2-Step提高到185条；新增的32条完整覆盖中，16条最终答对，另外16条仍答错。

这说明第二Query确实改善了Retriever，但只有一半新增完整覆盖样本转化为严格正确答案。后续不能只优化Document Recall或Evidence Coverage，还需要诊断Reader是否选择了正确实体、回答了问题要求的属性，以及输出是否符合规范答案形式。

## 6. 重复信息与Token成本

| 成本项 | Fixed 2-Step |
| --- | ---: |
| Search Calls | 400 |
| 返回文档位置 | 1,994 |
| 每题合并后的唯一文档总数 | 1,359 |
| 跨轮重复文档位置 | 635 |
| Duplicate Query | 0 |
| Query阶段Input / Generated Token | 201,575 / 3,319 |
| Answer阶段Input / Generated Token | 224,255 / 975 |
| Total Token | 430,124 |

虽然200个第二Query都不与原问题完全相同，但1,994个返回位置中有635个跨轮重复，约占31.85%。这说明字符串不同的Query仍可能检索到高度重合的信息，`duplicate_query_count=0`不能证明第二次搜索有足够信息增量。

每题重复文档数的min/P50/P90/max为1/3/4/5；每题Total Token的min/P50/P90/max为911/2,081/2,804/5,279。Query阶段总计204,894 Token，约占整体47.64%，说明“决定第二次搜什么”本身也是不可忽略的模型成本。

## 7. 代表性纠错与退化案例

### 第二次搜索纠错

| 问题摘要 | Fixed → Fixed 2-Step | 第二Query | 可观察变化 |
| --- | --- | --- | --- |
| Likud主席的祖父 | Dan Meridor → Nathan Mileikowsky | `grandfather of Benjamin Netanyahu` | Evidence Coverage从0.333333升至1，Query明确补充人物关系。 |
| WDAM-TV所在城市人口 | Laurel → 18,548 | `Laurel population` | Evidence Coverage从0.333333升至1，先定位城市再查人口。 |
| 《The Sleepy Time Gal》演员生日 | Steve Shaw → Nick Stahl | `Jacqueline Bisset Sleepy Time Gal cast` | Evidence Coverage从0.666667升至1，第二轮补齐演员链路。 |
| 两位人物是否都是歌手兼词曲作者 | No → Yes | `Gerard Way songwriter` | 首轮证据已完整，但定向Query和新增上下文帮助Reader修正比较答案。 |

### 第二次搜索退化或指标边界

| 问题摘要 | Fixed → Fixed 2-Step | 第二Query | 可观察变化 |
| --- | --- | --- | --- |
| 与Johnny Depp和Faye Dunaway共演者 | Jerry Lewis → Joe Dante | 泛化重述原问题 | 两者Evidence均完整，新增上下文使Reader改选错误人物。 |
| 《辛普森一家》角色 | Lurleen Lumpkin → Lurleen Lumpkin Colonel Homer | `Lurleen Lumpkin Colonel Homer` | 核心实体仍在答案中，但额外文本导致官方EM失败。 |
| 墨西哥毒枭别名 | El Azul → Miguel Ángel Félix Gallardo | `Miguel Ángel Félix Gallardo alias` | Query要求别名，Reader却返回人物本名。 |
| 墓主人问题 | Bakenkhons I → Ramesses II | `Ramesses II reign Dra Abu el-Naga` | Query锚定题目中的法老，Reader回答了限定人物而非被问的墓主人。 |

这些案例说明失败不能统一归为“检索不够”：部分问题是Query偏移，部分是更多上下文造成Reader选择退化，部分是答案格式或别名与官方字符串指标不一致。

## 8. 对BudgetRAG-RL的意义

Fixed 2-Step比Fixed RAG更准，但每题无条件执行第二次搜索，暴露出明确Over-search：167条样本的Evidence Coverage没有提高，且每题至少出现1篇重复文档。另一方面，Fixed 2-Step仍有15条证据不完整，说明固定两次搜索也不能彻底消除Under-search。

因此真正的Agent需要学习两个动态决策：

1. 首轮证据已经足够时选择Answer，避免Query生成、第二次检索和更长最终上下文；
2. 首轮证据不足时生成真正补充缺失关系的Query，而不是围绕错误实体继续搜索。

这正是后续ReAct、SFT和GRPO需要优化的行为，而不是简单地把固定搜索次数从1改成2或3。

## 9. 结论

### M4.4工程验收：PASS

Fixed 2-Step的协议、单样本与批量控制流、真实Qwen生成、两次BM25、去重上下文、Gold后连接、错误与成本统计、严格JSONL、目录级事务发布、前10条审计和完整200条开发诊断均已完成。结果足以作为后续动态Agent的可比较固定策略Baseline。

### 发布与简历使用：NO-GO

- 当前Git为dirty，结果不能对应唯一发布快照；
- 使用的是HotpotQA Distractor按题候选池，不是FullWiki；
- 三Baseline尚未在干净阶段快照上重跑；
- 当前数字是开发诊断，不是官方Test结果。

因此不能把本报告中的EM、F1、Token或提升幅度直接写入简历。下一步进入M4.5 ReAct动态Baseline，之后再形成干净、可追溯的阶段快照。
