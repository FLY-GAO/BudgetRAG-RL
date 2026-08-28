# Fixed RAG：干净提交重跑报告

> 状态：固定 HotpotQA Debug 集上的可追溯 Baseline，不是官方 Test 结果，也不是简历最终指标。

## 1. Baseline 定义

Fixed RAG 对每道题都使用原问题执行一次 BM25 Top-5 检索，再把问题和检索到的文档交给 Qwen2.5-3B-Instruct：

```text
Question → BM25(original question, Top-5) → Qwen(question + context) → Short Answer
```

它是一个固定执行一次搜索的参考点，没有 Agent 的动态 Search/Answer 决策。与零搜索的 Direct 对比后，可以量化一次固定检索带来的答案增益和额外成本。

## 2. 固定条件

| 项目 | 值 |
| --- | --- |
| Git Commit | `a56e4b5e2ee79a2e3ac8ec824b115af19c43b877` |
| Git dirty | `false` |
| 配置 | `configs/evaluation/fixed_rag_debug_200_clean_v1.json` |
| 配置 SHA256 | `afcde65c2c6159a7a4ef606efcb9d5850c87300f848654313de79d19bf50b06c` |
| Retriever | 按题 BM25，原问题 Query，Top-5 |
| 模型 | `Qwen/Qwen2.5-3B-Instruct` |
| Model revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Prompt | `fixed_rag_qa_v1` |
| 解码 | 贪心解码，最多生成 64 Token |
| GPU | 物理 GPU 1 → `CUDA_VISIBLE_DEVICES=1` → 逻辑 `cuda:0` |

启动前物理 GPU 1 和 GPU 3 均有 24,079 MiB 空闲显存、利用率 0%；条件相同时选择编号更小的物理 GPU 1。进程仅暴露这一张卡。

## 3. 结果

| 指标 | 值 |
| --- | ---: |
| Sample Count | 200 |
| Valid Predictions | 200 |
| Errors | 0 |
| Answer EM | 0.580000 |
| Answer F1 | 0.655965 |
| Answer Precision | 0.656480 |
| Answer Recall | 0.679917 |
| Mean Document Recall | 0.877500 |
| Mean Evidence Coverage | 0.874167 |
| All Gold Evidence Covered | 153 / 200 |
| Search Calls | 200 |
| Retrieved Context Tokens | 142,552 |
| Input Tokens | 158,662 |
| Generated Tokens | 1,035 |
| Total Tokens | 159,697 |
| Mean Total Tokens | 798.485 |
| Reached Generation Limit | 0 |

Retrieved Context 是完整 Input 的组成部分，不能把 142,552 与 158,662 再相加；总 Token 只按 `Input + Generated` 计算。

## 4. 与 Direct 的 Accuracy-Cost 对比

| 指标 | Direct | Fixed RAG | 差值 |
| --- | ---: | ---: | ---: |
| Answer EM | 0.210000 | 0.580000 | +0.370000 |
| Answer F1 | 0.268131 | 0.655965 | +0.387834 |
| Search Calls | 0 | 200 | +200 |
| Total Tokens | 14,473 | 159,697 | +145,224 |
| Mean Total Tokens | 72.365 | 798.485 | +726.120 |

Fixed RAG 的总 Token 约为 Direct 的 11.03 倍。在逐样本 EM 配对中，37 条两者都正确、79 条仅 Fixed RAG 正确、5 条仅 Direct 正确、79 条两者都错误。固定检索带来明显总体收益，但不是每道题都需要或都能从检索中获益，这正是后续自适应搜索策略要解决的问题。

## 5. 严格核验

新输出位于服务器 `outputs/baselines/fixed_rag_debug_200_clean_v1/`：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `bc746b4b16b525474bec620787016eaf435c2c413e177f6dd4c393f27dbcd56b` |
| `answer_retrieval_metrics.jsonl` | `b9a9383cc73dd287925cf32a69a00a402c6be95b8839af72294b9a8d2821859c` |
| `summary.json` | `d0edea5c04a424db181f98f2d62488fd2343c59d174dd7543356debae829c838` |
| `run.log` | `bedbbe065336ef9d1c17dadf285a283f0622b4b6586bc9dba38c2df47af77bcc` |

审计完成以下检查：

- 用严格 JSONL 读取器恢复 200 个嵌套 Fixed RAG 结果对象；
- 确认每条检索 Query 等于原问题、每条固定产生一次 Search；
- 按固定样本 ID 重新连接 Gold，独立重算 Answer 与 Retriever 指标；
- 重算逐样本指标、批次 Summary、Search Calls 和全部 Token 统计；
- 核对 Git Commit、`dirty=false`、配置/数据/代码哈希和 GPU 映射；
- 核对新文件实际大小与 SHA256，并确认旧输出目录未被覆盖。

最终检查输出 `fixed_rag_strict_audit=PASS`。新旧预测文件和指标文件都逐字节相同，说明这 200 条 BM25 结果、模型回答与成本统计已在干净提交上确定性复现。

## 6. 结论与边界

Fixed RAG 构成 Accuracy-Cost 图上的“固定一次搜索”参考点：它比 Direct 显著提高当前 Debug 集的答案质量，同时对所有问题无差别支付一次搜索和约 11 倍总 Token。当前数据来自 HotpotQA Distractor 的固定 Debug 划分；它可以用于开发决策和复现检查，不能当作官方 Test 性能或最终简历数字。
