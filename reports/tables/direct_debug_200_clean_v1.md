# Direct LLM：干净提交重跑报告

> 状态：固定 HotpotQA Debug 集上的可追溯 Baseline，不是官方 Test 结果，也不是简历最终指标。

## 1. Baseline 定义

Direct LLM 只把问题交给 Qwen2.5-3B-Instruct，不调用 Retriever，也不提供候选文档：

```text
Question → Qwen → Short Answer
```

它给出了“零搜索成本”参考点。后续 Fixed RAG、Fixed 2-Step 和 ReAct 是否值得增加搜索，必须同时与 Direct 的答案质量和 Token 成本比较。

## 2. 固定条件

| 项目 | 值 |
| --- | --- |
| Git Commit | `673fe94fc8f5956b5d5a1af1d34f727424cf0f8f` |
| Git dirty | `false` |
| 配置 | `configs/evaluation/direct_debug_200_clean_v1.json` |
| 配置 SHA256 | `d2b94369dcea1994ef64efcd6e262170b059f82e207c5fdff4cfa902652952e6` |
| 模型 | `Qwen/Qwen2.5-3B-Instruct` |
| Model revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Prompt | `direct_qa_v1` |
| 解码 | 贪心解码，最多生成 64 Token |
| GPU | 物理 GPU 2 → `CUDA_VISIBLE_DEVICES=2` → 逻辑 `cuda:0` |

运行前选择物理 GPU 2 是因为它当时拥有最大的空闲显存。真正加载模型前该卡出现约 1.5 GiB 其他占用，但仍保留约 22.5 GiB 空闲，明显高于本项目约 5.8 GiB 的历史推理峰值，因此按当前共享 GPU 规则继续运行。

## 3. 结果

| 指标 | 值 |
| --- | ---: |
| Sample Count | 200 |
| Valid Predictions | 200 |
| Errors | 0 |
| Answer EM | 0.210000 |
| Answer F1 | 0.268131 |
| Answer Precision | 0.278714 |
| Answer Recall | 0.275417 |
| Input Tokens | 13,507 |
| Generated Tokens | 966 |
| Total Tokens | 14,473 |
| Mean Total Tokens | 72.365 |
| Reached Generation Limit | 1 |
| Search Calls | 0 |

## 4. 严格核验

新输出位于服务器 `outputs/baselines/direct_debug_200_clean_v1/`：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `5d8349e183b5a1ff7704abddd962e05b82271348f6ed65cbb5db368b5f93772d` |
| `answer_metrics.jsonl` | `2deb597db7bf1b0fa1602456da5df39e5bfda44bd4db3f9e5c53a831d3c48a65` |
| `summary.json` | `8165b8e95926efef1d9d2f83d042fb9fd8e655cef11f1dabb3708d66635006ff` |
| `run.log` | `e19f4a65f819820adc8d53f5efc4da5ad9dff73c0a7c0d312c713b7a87937579` |

审计完成以下检查：

- 用严格 JSONL 读取器恢复 200 个领域对象；
- 按固定样本 ID 重新连接 Gold 并重算 Answer EM/F1；
- 重算逐样本指标、批次 Summary、Token 与生成上限计数；
- 核对 Git Commit、`dirty=false`、配置/数据/代码哈希和 GPU 映射；
- 核对新文件实际 SHA256 与 Summary 自记录值；
- 确认旧 Direct 输出目录及其 Summary 哈希未变化。

最终检查输出 `direct_clean_audit=PASS`。新旧 `predictions.jsonl` 的 SHA256 完全相同，说明固定模型、Prompt 和贪心解码下的 200 条预测逐字复现。新指标文件新增 `reached_generation_limit` 诊断字段，因此其完整文件哈希与旧版本不同，但重新计算的答案指标没有变化。

## 5. 结论与边界

Direct 在零搜索条件下得到 EM 0.21、F1 0.268131，构成 Accuracy-Cost 图上的零 Search Call 参考点。它不能区分模型究竟是缺少事实知识还是推理失败；只有与相同样本上的检索 Baseline 配对后，才能分析检索带来的纠错、退化和额外成本。当前结果来自固定 Debug 集，不能当作官方 Test 性能或最终简历数字。
