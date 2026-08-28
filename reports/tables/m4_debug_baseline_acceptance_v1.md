# M4 无训练 Baseline 总体验收

> 状态：固定 HotpotQA Distractor Debug 200 条上的阶段验收。本文只证明无训练 Baseline 的工程链路、评价协议和开发诊断已经成立，不代表官方 Test、FullWiki 或最终简历结果。

## 1. M4 要回答什么

M4 不训练模型，而是在相同基础模型和固定数据上建立四个参考点：

```text
Direct：完全不搜索
Fixed RAG：固定使用原问题搜索一次
Fixed 2-Step：固定搜索两次，第二个 Query 由模型生成
ReAct：模型每一步动态选择 Search 或 Answer
```

这些 Baseline 用来区分三类收益：模型参数知识带来的收益、固定检索带来的收益，以及动态决策是否真的比固定流程更有效。它们也是后续判断 SFT 和 GRPO 是否产生真实改进的共同参照。

## 2. 可比条件与边界

四种方法共享以下条件：

- 相同的固定 200 条 Debug 样本及样本顺序；
- `Qwen/Qwen2.5-3B-Instruct`和固定 revision；
- 贪心解码，不对模型答案或 Action 做启发式修补；
- 相同的按题 HotpotQA Distractor Context；需要检索时使用同一 BM25 实现和 Top-5；
- 预测完成后才连接 Gold，统一使用 M1 的 Answer 指标；
- 保存逐样本结果、配置、Git Commit、数据/代码哈希、GPU 映射和真实 Token；
- 从干净提交写入独立输出目录，不覆盖早期开发结果，并使用严格读取器回放和重算。

生成上限随方法的真实调用协议而不同：Direct和Fixed RAG最多生成64 Token；Fixed 2-Step的Query与Answer阶段各最多64 Token；ReAct每个Action最多128 Token、最多4个Action。总Token统计每次真实模型调用的输入与新增输出，因此可以比较实际模型工作量，但当前报告没有把检索延迟或货币价格合并成单一Cost。

## 3. 统一结果表

| 方法 | 有效结果 | Answer EM | Answer F1 | Search Calls | 平均搜索/题 | Total Tokens | 平均Token/题 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 200 / 200 | 0.210000 | 0.268131 | 0 | 0.000 | 14,473 | 72.365 |
| Fixed RAG | 200 / 200 | 0.580000 | 0.655965 | 200 | 1.000 | 159,697 | 798.485 |
| Fixed 2-Step | 200 / 200 | 0.635000 | 0.708683 | 400 | 2.000 | 430,124 | 2,150.620 |
| ReAct | 156 / 200 | 0.285000 | 0.404673 | 518 | 2.590 | 1,501,050 | 7,505.250 |

所有Answer指标都以200条为分母；ReAct的44条行为失败不会从分母中删除。

## 4. Accuracy-Cost 前沿

如果一种方法的答案质量更高，同时搜索和Token成本更低，那么它在当前结果中支配另一种方法。

- Direct是零搜索、最低成本参考点；
- Fixed RAG以额外145,224 Token和200次搜索，将EM从0.21提高到0.58，净增加74道EM正确题；
- Fixed 2-Step比Fixed RAG再增加270,427 Token和200次搜索，将EM提高0.055，净增加11道EM正确题；
- ReAct比Fixed 2-Step多1,070,926 Token和118次搜索，但少70道EM正确题。

因此当前Debug结果的非支配点是Direct、Fixed RAG和Fixed 2-Step。ReAct同时被Fixed RAG和Fixed 2-Step支配：它的答案质量更低，搜索次数与Token成本却更高。这不是“动态检索一定无效”的结论，只能说明未经训练的3B Prompt Policy没有自然学会高效搜索。

## 5. 检索到证据不等于会使用证据

| 方法 | Document Recall | Retrieval Evidence Coverage | 全部Gold Evidence已检索 | Citation Evidence F1 |
| --- | ---: | ---: | ---: | ---: |
| Direct | 不适用 | 不适用 | 不适用 | 不适用 |
| Fixed RAG | 0.877500 | 0.874167 | 153 / 200 | 不要求引用 |
| Fixed 2-Step | 0.962500 | 0.960000 | 185 / 200 | 不要求引用 |
| ReAct | 0.935000 | 0.936667 | 174 / 200 | 0.393833 |

ReAct有174题已经检索到全部Gold Evidence，但只有57题Answer EM正确；其Citation Evidence EM/F1也只有0.06/0.393833。这说明项目必须分别评价：Retriever有没有把证据放进Observation、模型有没有用证据答对，以及Answer动作有没有引用正确证据。

## 6. 逐样本行为证据

- Direct vs Fixed RAG：37题都正确、79题仅Fixed正确、5题仅Direct正确、79题都错误；
- Fixed RAG vs Fixed 2-Step：104题都正确、12题仅Fixed正确、23题仅Fixed 2-Step正确、61题都错误；
- Fixed RAG vs ReAct：51题都正确、65题仅Fixed正确、6题仅ReAct正确、78题都错误；
- Fixed 2-Step vs ReAct：52题都正确、75题仅Fixed 2-Step正确、5题仅ReAct正确、68题都错误。

配对结果说明检索不是单调收益：额外Context可能纠正答案，也可能引入干扰。后续自适应策略不能只追求更高的Evidence Recall，还必须学会判断进一步搜索是否值得，并在证据足够时停止。

## 7. ReAct失败为何不等于工程失败

ReAct的44条失败包括39条`search_budget_exceeded`、4条`invalid_json`和1条`unknown_evidence`。这些都是被Parser和Environment按设计捕获、写入完整轨迹并计入指标的模型行为错误，没有发生批量崩溃、样本丢失、超预算后偷偷检索或把失败样本移出分母。

因此需要区分：

- **Agent工程链路：通过。** 动态Prompt→Generation→Parser→Environment→Retriever→Trajectory→评价完整运行，错误可观测且可回放；
- **当前Prompt Policy行为：不通过。** 停止、Query改写、短答案和Evidence引用均不稳定；
- **进入SFT的意义：成立。** M5要训练的正是这些已经被量化的行为缺口。

## 8. M4验收表

| 验收要求 | 结果 | 证据 |
| --- | --- | --- |
| 四种无训练方法有统一运行与评价入口 | PASS | 200条Direct、Fixed RAG、Fixed 2-Step、ReAct均完成 |
| 固定公平条件并记录方法差异 | PASS | 固定样本、模型revision、Retriever、解码方式与版本化配置 |
| 保存足够的Agent轨迹 | PASS | ReAct保存200条完整结果，含718个Action和518次Search |
| 输出可恢复、可重算、可追溯 | PASS | 四个干净运行均通过严格审计，新旧预测逐字一致 |
| 能观察并归类Prompt Agent典型失败 | PASS | 超预算、非法JSON、未知Evidence、重复Query和重复文档均已统计 |
| 形成第一张Accuracy-Cost对比表 | PASS | 本文第3～4节 |

**M4工程结论：PASS，允许进入M5。**

## 9. 进入M5的约束

进入M5不代表直接生成大规模训练数据。下一步只设计最小SFT轨迹Schema和信息边界，再用少量人工样例验证以下目标：

1. 合法输出Search/Answer JSON；
2. 根据当前Observation生成有增量信息的Query；
3. 证据足够时停止，而不是用完预算后继续Search；
4. Answer保持简短，并只引用已经观察到的句子Evidence ID；
5. 训练数据不泄漏项目Test，也不把Gold字段放进推理时可见输入。

Retriever当前只在每题3～10篇Distractor Context的受控环境中验收通过，不能据此声称FullWiki检索已经完成。SFT行为和格式稳定前不开始GRPO。

## 10. 结果来源

- Direct干净提交：`673fe94`；
- Fixed RAG干净提交：`a56e4b5`；
- Fixed 2-Step干净提交：`ee815db`；
- ReAct干净提交：`664a25b`；
- 最近一次隐藏GPU完整单元测试：246/246通过；
- 分项报告：`direct_debug_200_clean_v1.md`、`fixed_rag_debug_200_clean_v1.md`、`fixed_2step_debug_200_clean_v1.md`、`react_debug_200_clean_v1.md`。

所有数值均来自固定Debug集的真实输出及严格重算，不是官方Test、SFT、GRPO或最终简历指标。
