# Direct Debug 200条开发诊断

> **运行日期：** 2026-08-26（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/direct_debug_200_v1.json`
> **运行Git状态：** Commit `c94ef55`，dirty
> **GPU：** 物理GPU 3，进程内逻辑`cuda:0`
> **适用范围：** 固定Debug划分200条，不是官方Test结果或简历指标

## 1. 运行与完整性

- 200条样本全部生成非空输出，基础设施错误数为0；
- predictions和answer_metrics均为200行，严格JSONL回读通过；
- 预测、指标和Split Manifest中的`sample_id`顺序完全一致；
- 配置及6个相关代码文件的运行时哈希与当前服务器文件一致；
- 输出目录在运行前不存在，脚本未覆盖历史结果；
- 完整终端输出保存为服务器`outputs/baselines/direct_debug_200_v1/run.log`。

服务器输出文件摘要：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `5d8349e183b5a1ff7704abddd962e05b82271348f6ed65cbb5db368b5f93772d` |
| `answer_metrics.jsonl` | `5d87b07e2e390f036dbd595bae971ce0bc83ad54d1f566f5754359f32df9133e` |
| `summary.json` | `a1ca98a322bfa016fb04511a196104ae10c1d09f77bdeea4e9043939a7933088` |
| `run.log` | `c1e44b3d19d5f5e74500984990b8c175d29dc9c62ccff7781a85ddc62bf13c55` |

## 2. 总体Answer指标

| 指标 | 结果 |
| --- | ---: |
| Sample Count | 200 |
| Valid / Error | 200 / 0 |
| Exact Match Count | 42 |
| Answer EM | 0.210000 |
| Answer F1 | 0.268131 |
| Answer Precision | 0.278714 |
| Answer Recall | 0.275417 |
| F1 = 0 | 135 |
| 0 < F1 < 1 | 23 |
| F1 = 1 | 42 |

这组数字说明Direct模型对大多数样本无法给出与Gold重合的答案：67.5%的样本F1为0。23条部分重合样本可能同时包含“接近正确的别名”和“只碰巧重合一个通用词”，不能统一解释为接近正确，必须逐样本检查。

## 3. Token成本与生成长度

| 项目 | 结果 |
| --- | ---: |
| Input Tokens | 13,507 |
| Generated Tokens | 966 |
| Total Tokens | 14,473 |
| Mean Total Tokens | 72.365 |
| Generated Tokens min / P50 / P90 / max | 2 / 4 / 7 / 64 |
| Total Tokens min / P50 / P90 / max | 51 / 68 / 89 / 148 |
| 达到`max_new_tokens=64` | 1 |

大多数预测只生成2～7个Token，符合“最短答案”Prompt。但样本`5ae2703e554299495565da71`生成满64个Token，输出以不完整句子结束：

```text
Disclosure: I don't have direct access to real-time databases ... which is not the same
```

其问题询问电影名，Gold为`Christmas Dove`，该预测EM/F1均为0。这条记录不能被启发式截取或修补。本次运行生成的历史Summary尚未直接包含“达到生成上限”字段；后续代码已增加逐样本`reached_generation_limit`和批次计数，并在不改写历史JSONL的只读回放中重新得到1条，EM/F1保持不变。

## 4. 数据分组结果

### 按问题类型

| Type | Count | EM | F1 |
| --- | ---: | ---: | ---: |
| bridge | 157 | 0.114650 | 0.171929 |
| comparison | 43 | 0.558140 | 0.619380 |

### 按难度标签

| Level | Count | EM | F1 |
| --- | ---: | ---: | ---: |
| easy | 50 | 0.180000 | 0.273762 |
| medium | 122 | 0.237705 | 0.276230 |
| hard | 28 | 0.142857 | 0.222789 |

### 按答案形式

| Answer Group | Count | EM | F1 |
| --- | ---: | ---: | ---: |
| yes/no/noanswer | 16 | 0.625000 | 0.625000 |
| span answer | 184 | 0.173913 | 0.237099 |

comparison中的16条yes/no类答案EM为0.625；其余27条comparison文本答案EM为0.518519、F1为0.616049。因此comparison优势不能完全归因于yes/no答案。bridge的157条全部为文本答案，EM仅0.114650，是后续Fixed RAG和Agent检索最需要改善的部分。

难度标签结果没有呈现`easy > medium > hard`的单调关系。当前是固定200条开发集，各难度样本数不均衡，不能据此声称模型在medium问题上比easy更强；还需结合问题类型和更多样本分析。

## 5. 当前可以与不可以得出的结论

可以得出：

- Direct批量生成、评估、持久化和来源追踪在200条上没有工程失败；
- Qwen2.5-3B-Instruct仅靠内部知识对bridge问题明显弱于comparison问题；
- 当前Token数据可以作为后续Fixed RAG和Agent成本对比的零检索参照；
- 至少存在1条Prompt不遵循并达到生成长度上限的真实案例。

不可以得出：

- 不能把EM=0.21、F1=0.268131写成发布级或简历结果，因为运行Git为dirty；
- 不能把Debug结果外推到官方Test、FullWiki或其他数据集；
- 没有Fixed RAG对照前，不能把Direct错误简单归因于“模型没有知识”；
- 没有逐样本审计前，不能把全部部分F1样本视为语义接近正确；
- 当前没有置信区间、重复种子、RAG对照、SFT或GRPO结果。

## 6. 下一步

Direct生成长度上限诊断已通过Fake Generator和旧200条结果回放验收。下一项最小工程任务是定义Fixed RAG的输入边界、固定一次BM25检索流程、Prompt和结果Schema；未来形成干净Git快照后仍需重跑Direct 200条，才能获得包含新诊断字段的发布级可追溯结果。
