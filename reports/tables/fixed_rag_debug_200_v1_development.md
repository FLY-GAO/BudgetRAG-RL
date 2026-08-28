# Fixed RAG Debug 200条开发诊断与Direct配对统计

> **运行日期：** 2026-08-27（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/fixed_rag_debug_200_v1.json`
> **运行Git状态：** Commit `c94ef55cb3734a923871d59df4f3ee28f5ccda2b`，dirty
> **GPU：** 物理GPU 3，进程内逻辑`cuda:0`
> **适用范围：** 固定Debug划分200条，不是官方Test结果或简历指标

## 1. 运行与完整性

- 200条样本全部生成非空输出，基础设施错误数为0；
- 每题固定执行一次原问题BM25 Top-5，共200次Search；
- `predictions.jsonl`和`answer_retrieval_metrics.jsonl`均为200行，严格领域对象回读通过；
- 预测、指标、Summary和Split Manifest中的`sample_id`顺序完全一致；
- 配置、模型revision、Prompt、Retriever和相关代码哈希均保存在Summary中；
- 生成全部结束后才加载Gold，Summary记录`gold_loaded_only_after_generation=true`；
- 预测/指标文件的大小和SHA256与Summary记录一致；
- 无样本达到`max_new_tokens=64`，完整终端输出保存为`run.log`。

服务器输出文件摘要：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `predictions.jsonl` | 200 | `bc746b4b16b525474bec620787016eaf435c2c413e177f6dd4c393f27dbcd56b` |
| `answer_retrieval_metrics.jsonl` | 200 | `b9a9383cc73dd287925cf32a69a00a402c6be95b8839af72294b9a8d2821859c` |
| `summary.json` | — | `ab0ac80882fa9cf709efcb7d39506c7d1ef7b36d6456a34c007a420888509b7c` |
| `run.log` | 214 | `3f12331ac9973cfbf19652a0e2e4f58fc9d3b591ac901cefb2fe6a28a9af350d` |

## 2. Fixed RAG总体结果

| 指标 | 结果 |
| --- | ---: |
| Sample Count | 200 |
| Valid / Error | 200 / 0 |
| Answer EM | 0.580000 |
| Answer F1 | 0.655965 |
| Answer Precision | 0.656480 |
| Answer Recall | 0.679917 |
| Mean Document Recall | 0.877500 |
| Mean Evidence Coverage | 0.874167 |
| 全部Gold文档召回率 | 0.765000 |
| 全部Gold证据覆盖率 | 0.765000 |
| Search Calls | 200 |

Retriever部分与M2同一200条、同一原问题BM25 Top-5诊断一致，为跨模块交叉校验提供了证据。这里的0.765表示153/200条完整覆盖全部Gold文档和句子；其余47条至少漏掉一项Gold证据。

## 3. 与Direct的Accuracy-Cost对比

| 指标 | Direct | Fixed RAG Top-5 | 差值 |
| --- | ---: | ---: | ---: |
| Answer EM | 0.210000 | 0.580000 | +0.370000 |
| Answer F1 | 0.268131 | 0.655965 | +0.387834 |
| Answer Precision | 0.278714 | 0.656480 | +0.377766 |
| Answer Recall | 0.275417 | 0.679917 | +0.404500 |
| Search Calls | 0 | 200 | +200 |
| Input Tokens | 13,507 | 158,662 | +145,155 |
| Generated Tokens | 966 | 1,035 | +69 |
| Total Tokens | 14,473 | 159,697 | +145,224 |
| Mean Total Tokens | 72.365 | 798.485 | +726.120 |

Fixed RAG的总Token约为Direct的11.03倍，增幅约1,003.4%。其中Retrieved Context本身占142,552 Token，即Fixed总Token的89.26%；额外成本主要来自把固定Top-5文档交给模型阅读，而不是答案生成。

该结果给出了一个清晰但尚未优化的Accuracy-Cost点：固定检索显著提高这批Debug样本的答案指标，同时付出200次搜索和约14.5万额外Token。BudgetRAG-RL后续要做的不是否定检索，而是在尽量保留准确率收益时减少无收益搜索和Context。

## 4. 同样本配对结果

| 配对类别 | 数量 | 含义 |
| --- | ---: | --- |
| Direct与Fixed都正确 | 37 | 检索没有增加EM收益，但仍增加Search/Token成本 |
| 仅Fixed正确 | 79 | 固定Top-5 Context纠正了Direct答案 |
| 仅Direct正确 | 5 | 检索遗漏或Context干扰导致原本正确的答案变错 |
| 两者都错 | 79 | 需要继续区分Retriever、Reader和答案形式问题 |

Fixed正确数为116，Direct为42，净增加74条；但`fixed_only=79`和`direct_only=5`说明检索不是单调改进。后续自适应策略既要识别“值得搜索”的问题，也要避免已知答案被无关Context带偏。

## 5. 检索覆盖与Answer表现

| Fixed检索状态 | 样本数 | Fixed EM | Fixed F1 | Direct EM | Direct F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部Gold Evidence覆盖 | 153 | 0.692810 | 0.770947 | 0.235294 | 0.292328 |
| Gold Evidence不完整 | 47 | 0.212766 | 0.281662 | 0.127660 | 0.189362 |

完整覆盖组的Fixed表现明显更高，但这不是随机对照，不能据此直接声称覆盖提升“因果导致”准确率提升：BM25更容易完整召回的问题本身也可能更容易。仍可得到两个工程诊断：

- 47条不完整样本中只有10条EM正确，Under-search是明确的失败来源；
- 153条完整样本中仍有47条官方EM错误，说明Retriever成功不是充分条件，其中还包含Reader关系连接、答案形式、别名和Gold边界等问题。

## 6. Direct正确但Fixed错误的5条反例

| Sample ID | Gold | Direct → Fixed | Evidence覆盖 | 可观察诊断 |
| --- | --- | --- | --- | --- |
| `5a7710cb5542994aec3b71d8` | Trivor | Trivor → Saraghrar | 1.0 | 两篇目标文档都可见，模型在“distinct summit”比较中选反，属于完整Context下Reader失败。 |
| `5a807e11554299485f59861f` | English | English → Portuguese | 0.5 | Top-5包含作品但漏掉目标作者文档，并混入葡萄牙人物`Miguel da Silva`，属于检索遗漏加Context干扰。 |
| `5a8b1fec5542996c9b8d5fb0` | yes | Yes → No | 1.0 | 两座机场的Gold证据完整可见，但模型做出相反的yes/no判断。 |
| `5ac30c6b5542990b17b15508` | Australia | Australia → Southwest Australia | 1.0 | Fixed给出过窄地区，官方EM为0、F1为0.666667；这是答案粒度/证据整合问题。 |
| `5ae268eb5542992decbdccf1` | Paolo Sorrentino | Paolo Sorrentino → Nischal Basnet | 0.5 | Top-5漏掉目标2013电影/导演连接，并包含无关导演`Nischal Basnet`。 |

这5条证明“先搜一次再答”不是对所有问题都安全。对于前两类完整证据下的错误，增加搜索次数未必有效；对于后两类检索不完整样本，二跳Query或更好的停止/继续策略才可能有帮助。

## 7. 分组结果

### 按问题类型

| Type | Count | Fixed EM | Fixed F1 |
| --- | ---: | ---: | ---: |
| bridge | 157 | 0.573248 | 0.647838 |
| comparison | 43 | 0.604651 | 0.685639 |

### 按难度标签

| Level | Count | Fixed EM | Fixed F1 |
| --- | ---: | ---: | ---: |
| easy | 50 | 0.540000 | 0.674000 |
| medium | 122 | 0.606557 | 0.643658 |
| hard | 28 | 0.535714 | 0.677381 |

固定Debug并不是按难度均衡抽样，各组样本数差异明显；不能根据这200条断言模型性能随官方难度单调变化。

## 8. 对后续Agent设计的意义

当前已有两个固定策略端点：

| 策略 | Search/题 | EM | F1 | Mean Total Tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0 | 0.210000 | 0.268131 | 72.365 |
| Fixed RAG Top-5 | 1 | 0.580000 | 0.655965 | 798.485 |

这两个点还不是完整Accuracy-Cost Curve，但已经定义了自适应Agent要超越的基本参照：

- 对Direct已能答对的样本，尽量避免无收益搜索；
- 首轮Observation漏证据时，根据已见实体生成第二跳Query；
- Gold证据已完整可见但仍答错时，问题可能在Reader而不是搜索次数；
- Reward不能只鼓励Search或只惩罚Cost，应同时观察Answer、Evidence、Invalid Action和Search Cost。

## 9. 结论与限制

### 工程结论：GO

Fixed RAG的200条批量生成、逐题检索、Gold后连接、严格持久化和多维汇总均稳定完成，可以继续进行M4.3失败分层与阶段快照整理。

### 发布与简历结论：NO-GO

- 当前运行Git为dirty；
- 数据仍是HotpotQA Distractor按题候选池，不是FullWiki；
- 目前只有一个固定Top-K点，尚未做Budget Sweep或自适应Agent；
- 尚未完成干净Commit上的可复现重跑；
- 分组和失败类型仍需进一步系统化，不能把开发诊断数字直接写入简历。

因此本报告中的`EM=0.58`、`F1≈0.656`和11.03倍Token成本仅用于工程决策与学习。
