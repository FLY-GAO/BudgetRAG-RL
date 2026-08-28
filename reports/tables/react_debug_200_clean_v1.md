# ReAct Agent：干净提交重跑报告

> 状态：固定 HotpotQA Debug 集上的可追溯 Prompt Agent Baseline，不是官方 Test 结果，也不是简历最终指标。

## 1. Baseline 定义

ReAct Agent 在每一步由 Qwen2.5-3B-Instruct 输出严格的 Search 或 Answer JSON：

```text
Question
  → Qwen: Search(query) 或 Answer(answer, evidence)
  → Search时由BM25返回Top-5 Observation
  → 把完整历史再次交给Qwen决策
  → 直到Answer、非法动作、超出搜索预算或达到步数上限
```

当前配置最多执行3次真实Search和4个Action。Search预算用完后仍保留最后一次Answer机会；如果模型在第4步继续请求Search，Environment会以`search_budget_exceeded`终止，而不会偷偷执行第4次检索。

## 2. 固定条件

| 项目 | 值 |
| --- | --- |
| Git Commit | `664a25bb37247242c18c305bd27006acc12d10cc` |
| Git dirty | `false` |
| 配置 | `configs/evaluation/react_debug_200_clean_v1.json` |
| 配置 SHA256 | `e203f6f2926e5bfcc39dd7ca5f10540de2e10e835690ad62fa77d54b18601662` |
| Retriever | 按题 BM25，动态模型 Query，Top-5 |
| Search预算 | 最多3次真实Retriever调用 |
| Action上限 | 最多4步 |
| 模型 | `Qwen/Qwen2.5-3B-Instruct` |
| Model revision | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Prompt | `react_agent_v1` |
| 解码 | 贪心解码，每步最多生成128 Token |
| GPU | 物理 GPU 0 → `CUDA_VISIBLE_DEVICES=0` → 逻辑 `cuda:0` |

启动前物理 GPU 0和1均有24,079 MiB空闲显存、利用率0%；条件相同时选择编号更小的物理GPU 0。运行期间观察到约9.1 GiB显存占用，进程只暴露一张GPU。

## 3. 答案、检索与证据结果

| 指标 | 值 |
| --- | ---: |
| Sample Count | 200 |
| Valid Predictions | 156 |
| Errors | 44 |
| Answer EM | 0.285000 |
| Answer F1 | 0.404673 |
| Answer Precision | 0.381149 |
| Answer Recall | 0.555333 |
| Mean Document Recall | 0.935000 |
| Mean Retrieval Evidence Coverage | 0.936667 |
| All Gold Evidence Retrieved | 174 / 200 |
| Citation Evidence EM | 0.060000 |
| Citation Evidence F1 | 0.393833 |
| Citation Evidence Precision | 0.575000 |
| Citation Evidence Recall | 0.320000 |

`Retrieval Evidence Coverage`衡量Agent实际搜索到的Observation是否包含Gold证据；`Citation Evidence`衡量最终Answer动作主动引用的Evidence ID是否正确。前者很高、后者明显较低，说明“证据曾经出现在上下文里”和“模型会正确使用、引用证据”是两个不同能力。

## 4. Agent行为与错误

| 行为指标 | 值 |
| --- | ---: |
| Total Actions | 718 |
| Mean Actions | 3.590 |
| Total Search Calls | 518 |
| Mean Search Calls | 2.590 |
| Duplicate Queries | 129 |
| Retrieved Document Positions | 2,585 |
| Unique Documents | 1,228 |
| Duplicate Document Positions | 1,357 |

| 失败码 | 数量 | 含义 |
| --- | ---: | --- |
| `search_budget_exceeded` | 39 | 已用完3次搜索，第4步仍请求Search |
| `invalid_json` | 4 | 输出不符合严格Action JSON协议 |
| `unknown_evidence` | 1 | Answer引用了未实际观察到的Evidence ID |

39条超预算失败直接说明当前Prompt Agent没有可靠学会停止；129次重复Query和1,357个重复文档位置说明动态搜索也没有自然形成高效的Query策略。

## 5. Token成本

| 指标 | 值 |
| --- | ---: |
| Input Tokens | 1,480,384 |
| Generated Tokens | 20,666 |
| Total Tokens | 1,501,050 |
| Mean Total Tokens | 7,505.250 |

每一步都会重新输入问题、搜索历史和已见Observation，因此搜索越多，后续Prompt越长。总成本主要来自反复读取历史上下文，而不是生成Action文本本身。

## 6. Accuracy-Cost对比

| 方法 | Answer EM | Answer F1 | Search Calls | Total Tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct | 0.210000 | 0.268131 | 0 | 14,473 |
| Fixed RAG | 0.580000 | 0.655965 | 200 | 159,697 |
| Fixed 2-Step | 0.635000 | 0.708683 | 400 | 430,124 |
| ReAct | 0.285000 | 0.404673 | 518 | 1,501,050 |

逐样本EM配对结果：

- Direct vs ReAct：两者都正确15条、仅Direct正确27条、仅ReAct正确42条、两者都错116条；
- Fixed RAG vs ReAct：两者都正确51条、仅Fixed RAG正确65条、仅ReAct正确6条、两者都错78条；
- Fixed 2-Step vs ReAct：两者都正确52条、仅Fixed 2-Step正确75条、仅ReAct正确5条、两者都错68条。

当前ReAct既没有减少搜索成本，也没有超过固定检索策略的答案质量，因此不在这批Debug样本的Accuracy-Cost前沿。

## 7. 严格核验

新输出位于服务器`outputs/baselines/react_debug_200_clean_v1/`：

| 文件 | SHA256 |
| --- | --- |
| `predictions.jsonl` | `78677adeb27972b7071ea363ec57265f773dd0f06510b62398e679c1c2d79c93` |
| `answer_retrieval_evidence_metrics.jsonl` | `23d1634f22829c9d97c35ee0428b785ed76fdad8e46480f7d93e1cc9ecb982c1` |
| `summary.json` | `0f9beab2dc7df2d60fa22eeab142d16a7671217612f3415bf2e94a12792dcdee` |
| `run.log` | `cac69b0f9d1f1f3cbf6d6f43747507714c3ee58da30ead4adeb925cfb121d352` |

审计完成以下检查：

- 用严格JSONL读取器重建200条完整Trajectory、逐步Generation和终止状态；
- 核对Trajectory与Generation逐步对齐、Action不超过4步、真实Search不超过3次；
- 重新连接Gold，独立重算Answer、Retriever和Citation Evidence指标；
- 重算错误分布、Action/Search/重复Query/文档/Token和批次Summary；
- 核对Git Commit、`dirty=false`、配置/数据/代码哈希和GPU映射；
- 从四个干净Baseline的逐样本指标重新计算配对四格表；
- 确认旧输出未被覆盖，新旧预测与指标文件逐字节相同。

最终检查输出`react_strict_audit=PASS`。隐藏全部GPU运行完整`unittest`246项，全部通过。

## 8. 结论与边界

ReAct证明工程上的动态Search/Answer闭环已经可运行，但当前3B Prompt Policy尚未学会可靠的停止、Query改写、短答案和证据引用。下一阶段LoRA SFT的首要目标不是追求最终Accuracy，而是先稳定Action格式、使用Observation、合理停止和引用Evidence。当前结果仅来自固定Debug划分，不能作为官方Test性能或最终简历数字。
