# BM25 原问题检索：干净提交重跑报告

> 状态：可追溯的 Debug 环境重跑，不是 FullWiki 正式实验，也不是简历最终指标。

## 1. 实验目的

本次实验不修改 BM25 算法，只在干净 Git Commit 上复现 M2 的固定 200 条 HotpotQA Distractor 检索结果。它主要验证三件事：

1. 排名和检索指标能够跨运行稳定复现；
2. 新结果写入独立目录，不覆盖早期 dirty 工作区开发输出；
3. Commit、配置、数据、代码和输出哈希能够形成完整追溯链。

## 2. 固定条件

| 项目 | 值 |
| --- | --- |
| Git Commit | `591d4204631cca5f08291abe6dae2d467ae4a1db` |
| Git dirty | `false` |
| 配置 | `configs/retriever/bm25_debug_original_question_clean_v1.json` |
| 配置 SHA256 | `1df5c9638ee6a8ca1ac8cfe4cb613e510308ccd9a2452c7021990c315fbcbceb` |
| 样本 | 固定 200 条 Debug 样本 |
| Query | HotpotQA 原问题 |
| BM25 | `k1=1.5`，`b=0.75`，Query Token 去重 |
| 检索范围 | 每题自带的 3～10 篇 Distractor Context |
| 运行设备 | CPU；`CUDA_VISIBLE_DEVICES` 为空 |

Corpus Manifest SHA256 为 `43667ec348d6c5f793419cef062739eeb0b55e561fa04e189d6e4e0352d7cef2`，Corpus SHA256 为 `2ed592cb5212bbf0b2d0fd68ceded8eb9f4d6d4945ac6591492f6b010a55bbc1`。

## 3. 结果

| K | Mean Document Recall | Mean Evidence Coverage | All Gold Evidence Rate |
| ---: | ---: | ---: | ---: |
| 1 | 0.400000 | 0.397583 | 0.000000 |
| 2 | 0.660000 | 0.657417 | 0.410000 |
| 3 | 0.780000 | 0.780417 | 0.595000 |
| 4 | 0.840000 | 0.839583 | 0.705000 |
| 5 | 0.877500 | 0.874167 | 0.765000 |

补充诊断：

- Top-5 Miss：47 条；
- 全候选 Retrieval Upper Bound Evidence Coverage：1.000000；
- 400 次 Gold 标题定向 Query 的 Top-1/3/5 成功率：0.872500 / 0.970000 / 0.995000；
- Search 延迟 P50/P90：0.041515 / 0.077686 ms。

## 4. 确定性与输出核验

排除 `index_build_ms` 和 `search_ms` 后，排名、K 级指标和 Gold 标题定向排名的确定性摘要为：

```text
525e8e19edc154642acccad254c1c8cf1c97c488f9ff85fe94972ee50b27e9b0
```

该摘要与早期 dirty 开发运行完全一致，说明检索排名与质量指标成功复现。逐样本文件的完整 SHA256 不同是正常现象，因为文件同时保存了会随 CPU 调度、缓存和服务器负载变化的实测耗时。

新输出位于服务器 `outputs/retrieval/bm25_debug_original_question_clean_v1/`：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `per_sample.jsonl` | 200 | `c6abe6508f156e55639a46e31ddca6fc8882d7c4f2777d081dfb75317174d7c3` |
| `misses_at_5.jsonl` | 47 | `18e1e7ec20dfff3713d6a0db5ba871f30a37f4f4604b9828b125468444becbd2` |
| `summary.json` | — | `7a18bfdbd5cd3a205b1d535bb4f7b2526a9e267962d42f00999b010ed28f2c99` |

审计重新读取 Summary 和两个 JSONL 文件，验证样本数、Miss 数、Git Commit、dirty 状态、指标、Oracle 统计、输出自记录哈希和旧结果保护，最终输出 `clean_m2_audit=PASS`。

## 5. 结论与边界

这次重跑说明 M2 的 BM25 实现、固定数据和评价逻辑具备确定性，能够作为后续四个 Baseline 的共同 Retriever 基础。但当前候选池只是每题 3～10 篇 HotpotQA Distractor Context，不能把 0.8775 的 Top-5 Document Recall 外推为 FullWiki 全局检索能力；毫秒级延迟也不能外推为生产系统延迟。
