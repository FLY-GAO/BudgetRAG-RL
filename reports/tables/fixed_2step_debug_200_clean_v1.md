# Fixed 2-Step RAG：干净提交重跑报告

> 状态：固定 HotpotQA Debug 集上的可追溯 Baseline，不是官方 Test 结果，也不是简历最终指标。

## 1. Baseline 定义

Fixed 2-Step RAG 对每道题固定执行两次搜索：

```text
Question
  → BM25(original question, Top-5)
  → Qwen生成第二个Search Query
  → BM25(second query, Top-5)
  → 按搜索顺序合并并去重文档
  → Qwen(question + two queries + merged context)
  → Short Answer
```

第二 Query 阶段只允许严格的 Search JSON，不能提前 Answer。只要 Query 合法，第二次搜索就一定发生，因此它仍是固定策略，而不是能自主决定继续或停止的 Agent。

## 2. 固定条件

| 项目 | 值 |
| --- | --- |
| Git Commit | `ee815db06d7eabf47d364a8ce52f01359c87516f` |
| Git dirty | `false` |
| 配置 | `configs/evaluation/fixed_2step_debug_200_clean_v1.json` |
| 配置 SHA256 | `aa6825e5a72513cd781b4f01277aee67814e0408012c39620b23b6e6de84cf53` |
| Retriever | 按题 BM25，两次 Top-5 |
| 第一次 Query | 原问题 |
| 第二次 Query | Qwen 生成的严格 Search Action |
| 模型 | `Qwen/Qwen2.5-3B-Instruct` |
| Model revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Query Prompt | `fixed_2step_query_v3` |
| Answer Prompt | `fixed_2step_qa_v1` |
| 解码 | 两阶段均为贪心解码，各最多生成 64 Token |
| GPU | 物理 GPU 1 → `CUDA_VISIBLE_DEVICES=1` → 逻辑 `cuda:0` |

启动前物理 GPU 1 和 GPU 3 均有 24,079 MiB 空闲显存、利用率 0%；条件相同时选择编号更小的物理 GPU 1。运行期间显存占用约 7,000 MiB，进程只暴露一张 GPU。

## 3. 结果

| 指标 | 值 |
| --- | ---: |
| Sample Count | 200 |
| Valid Predictions | 200 |
| Errors | 0 |
| Answer EM | 0.635000 |
| Answer F1 | 0.708683 |
| Answer Precision | 0.717563 |
| Answer Recall | 0.724417 |
| Mean Document Recall | 0.962500 |
| Mean Evidence Coverage | 0.960000 |
| All Gold Evidence Covered | 185 / 200 |
| Search Calls | 400 |
| Completed Second Searches | 200 |
| Duplicate Queries | 0 |
| Retrieved Document Positions | 1,994 |
| Unique Documents After Per-sample Merge | 1,359 |
| Duplicate Document Positions | 635 |
| Total Tokens | 430,124 |
| Mean Total Tokens | 2,150.620 |

## 4. Token 成本为什么增长很多

| 阶段 | Input | Generated | Total |
| --- | ---: | ---: | ---: |
| 生成第二 Query | 201,575 | 3,319 | 204,894 |
| 生成最终答案 | 224,255 | 975 | 225,230 |
| 合计 | 425,830 | 4,294 | 430,124 |

第一次检索上下文先被 Query 生成调用读取，之后两次检索的合并上下文又被最终答案调用读取，所以“只增加一次搜索”并不代表总 Token 只增加一次 Retriever 返回量。检索上下文 Token 已包含在两个阶段的 Input 中，不能再次加到 Total。

## 5. Accuracy-Cost 对比

| 指标 | Direct | Fixed RAG | Fixed 2-Step |
| --- | ---: | ---: | ---: |
| Answer EM | 0.210000 | 0.580000 | 0.635000 |
| Answer F1 | 0.268131 | 0.655965 | 0.708683 |
| Search Calls | 0 | 200 | 400 |
| Total Tokens | 14,473 | 159,697 | 430,124 |

相对 Fixed RAG，第二次搜索带来 EM `+0.055`、F1约 `+0.052719`，但增加200次搜索和270,427个Token。逐样本EM配对为：104条两者都正确、12条仅Fixed RAG正确、23条仅Fixed 2-Step正确、61条两者都错误；净增加11道正确题，但第二次搜索也破坏了12道原本正确的题。

相对 Direct，Fixed 2-Step有36条两者都正确、6条仅Direct正确、91条仅Fixed 2-Step正确、67条两者都错误。固定增加搜索总体提高了质量，但并不单调改善每道题。

## 6. 严格核验

新输出位于服务器 `outputs/baselines/fixed_2step_debug_200_clean_v1/`：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `b9a6d77dad0c46f1f5a9b9da330b14cca308ec5d74f4686d2b5fb5c3438206a0` |
| `answer_retrieval_metrics.jsonl` | `c6468d7121ad426d050cf64b0f03aa139d5ffb38accb2aa68c13252c499aea42` |
| `summary.json` | `d9f8ca4d703f92dee0bd4cc4b1da3f6e9a21f3e23fc6aa40ad3bcfb9a7222ddf` |
| `run.log` | `ff2271ff946ff70837a9c9fbefb8a591d84b5b7b5cfb3cec6cdb9678e3e8c58a` |

审计完成以下检查：

- 用严格 JSONL 读取器恢复全部200个嵌套结果；
- 确认第一次 Query 等于原问题、200条第二 Query 均存在且每题实际搜索两次；
- 重新连接 Gold，独立重算 Answer 与 Retriever 指标；
- 重算逐样本指标、错误、文档重复、分阶段 Token 和批次 Summary；
- 核对 Git Commit、`dirty=false`、配置/数据/代码哈希和 GPU 映射；
- 从三份真实指标文件重新计算 Direct/Fixed/Fixed 2-Step 配对四格表；
- 确认旧输出目录未被覆盖，新旧预测与指标文件逐字节相同。

最终检查输出 `fixed_2step_strict_audit=PASS`。隐藏全部 GPU 后运行完整 `unittest` 246项，全部通过。

## 7. 结论与边界

Fixed 2-Step 是 Accuracy-Cost 曲线上的“固定两次搜索”参考点。它说明第二跳 Query 能提高证据覆盖和答案质量，但固定多搜一次需要很高的模型与上下文成本，而且会让部分原本正确的样本退化。后续 ReAct、SFT 与 BudgetRAG-RL 的目标，是根据当前证据决定是否值得继续搜索，而不是对所有问题统一增加搜索。当前结果仅来自固定 Debug 划分，不能作为官方 Test 性能或最终简历数字。
