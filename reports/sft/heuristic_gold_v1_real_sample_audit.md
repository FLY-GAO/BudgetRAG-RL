# M5.2 `heuristic_gold_v1` 真实Train样例审计

> 状态：一条真实HotpotQA Train样本的人工构造与现有Environment回放已通过。本文验证规则可行性，不代表自动构造器、批量SFT数据或训练已经完成。

## 1. 样本与Split边界

| 字段 | 值 |
| --- | --- |
| Sample ID | `5ab381b155429969a97a816b` |
| 来源 | HotpotQA Distractor官方Train |
| 项目Split | Train候选 |
| Type / Level | `bridge` / `hard` |
| Question | `What U.S Highway gives access to Zilpo Road, and is also known as Midland Trail?` |
| Gold Answer | `US 60` |

程序从固定Split Manifest加载200个Debug ID和5,000个Internal Validation ID，确认该样本不属于二者；它也不是来源于官方Validation，因此不属于项目Test。这个样本只用于手工规则验收，本步没有写入SFT训练JSONL。

Gold Supporting Facts为：

```text
(Zilpo Road, sent 1)
The nine mile byway starts south of Morehead, Kentucky and can be accessed by U.S. Highway 60.

(Morehead, Kentucky, sent 0)
Morehead is a home rule-class city located along US 60 (the historic Midland Trail) ...
```

对应的稳定Evidence ID为：

```text
hpqa:v1:baac9e4ecdf00d147272:sent:1
hpqa:v1:90cc63312b5a33060a9b:sent:0
```

## 2. 为什么需要两次搜索

问题包含两个条件：

1. 哪条美国公路可以进入Zilpo Road；
2. 同一条公路也被称为Midland Trail。

第一次证据只回答条件1：Zilpo Road可以通过U.S. Highway 60进入。它同时提供桥接实体`Morehead, Kentucky`，但尚未证明US 60就是Midland Trail。

第二次证据回答条件2：Morehead位于US 60沿线，并明确说明US 60的历史名称是Midland Trail。此时两个约束均有可见证据，Agent应该停止而不是继续消耗第3次搜索预算。

## 3. 真实Environment轨迹

初始State设置`top_k=5`、`max_search_calls=3`。初始Prompt中没有`Morehead, Kentucky`和答案`US 60`，防泄漏断言通过。

### Step 1：使用原问题搜索

```json
{"action":"search","query":"What U.S Highway gives access to Zilpo Road, and is also known as Midland Trail?"}
```

第一次BM25 Top-5为：

| Rank | Title | Score |
| ---: | --- | ---: |
| 1 | Hawks Nest, West Virginia | 5.965705 |
| 2 | Hawaii Route 64 | 5.677110 |
| 3 | Zilpo Road | 5.650572 |
| 4 | Peterman Hill | 5.200034 |
| 5 | Glen Ferris, West Virginia | 5.184634 |

Rank 3的Zilpo Road段落把`Morehead, Kentucky`和`U.S. Highway 60`暴露给Agent，但Morehead的Gold段落尚未召回。

### Step 2：根据可见桥接信息改写Query

```json
{"action":"search","query":"Morehead Kentucky US 60 Midland Trail"}
```

Query中每部分都有可见来源：

| Query信息 | 来源 |
| --- | --- |
| `Morehead Kentucky` | Step 1的Zilpo Road句子 |
| `US 60` | Step 1的Zilpo Road句子 |
| `Midland Trail` | 原始Question |

因此第二个Query没有复制模型尚未看到的Gold标题或答案。Gold只在离线阶段帮助确认这是一条有效、最短的桥接路径。

第二次BM25 Top-5为：

| Rank | Title | Score |
| ---: | --- | ---: |
| 1 | Morehead, Kentucky | 9.006656 |
| 2 | Zilpo Road | 3.999590 |
| 3 | Peterman Hill | 3.870949 |
| 4 | Glen Ferris, West Virginia | 3.539849 |
| 5 | Hawks Nest, West Virginia | 1.936914 |

缺失的Morehead段落被排在第1位，两个Gold Supporting Facts至此都已进入Agent可见Observation。

### Step 3：证据充分后回答

```json
{
  "action": "answer",
  "answer": "US 60",
  "evidence": [
    "hpqa:v1:baac9e4ecdf00d147272:sent:1",
    "hpqa:v1:90cc63312b5a33060a9b:sent:0"
  ]
}
```

Answer只引用前两次Observation中真实可见的句子ID。Environment接受该动作并以`ANSWERED`终止，没有继续使用剩余的一次搜索预算。

## 4. 真实验收结果

| 检查项 | 结果 |
| --- | ---: |
| Action序列 | `SEARCHED → SEARCHED → ANSWERED` |
| Search Calls | 2 |
| Remaining Search Budget | 1 |
| Answer EM / F1 | 1 / 1.0 |
| Document Recall | 1.0 |
| Retrieval Evidence Coverage | 1.0 |
| Citation Evidence EM / F1 | 1.0 / 1.0 |
| Trajectory Steps | 3 |
| Trajectory JSON大小 | 16,174 bytes |
| 严格Payload回放 | PASS |

完整检查最终输出`heuristic_real_sample_audit=PASS`。本步隐藏全部GPU，只读取固定Train Parquet并调用现有BM25、Parser、Environment、Trajectory和评价函数，没有加载Qwen或写服务器输出文件。

## 5. 展开为SFT Decision Example

这条Canonical Trajectory会确定性展开为三个监督样本：

| Example | 当前模型可见状态 | 目标Action |
| --- | --- | --- |
| 1 | Question、预算3、无Observation | 原问题Search |
| 2 | Question、预算2、Step 1 Observation | Morehead/US 60/Midland Trail Search |
| 3 | Question、预算1、两次Observation | US 60 Answer + 两个Evidence ID |

三个样本的System/User输入都由现有`render_agent_messages`生成；目标JSON都由`serialize_action`生成。训练时只计算对应目标Action及结束Token的Loss。

## 6. 本样例证明了什么、没有证明什么

已经证明：

- Train/Debug/Internal Validation/Test边界可以在构造前检查；
- 一条真实多跳样本可以在不泄漏初始Gold的情况下构造两次Search；
- 第二跳Query的关键实体可以逐项追溯到Question或可见Observation；
- Environment会保留未使用预算，并在证据充分时接受Answer；
- Answer、Retriever、Citation Evidence和Trajectory回放可以共同验收一条SFT轨迹。

尚未证明：

- 同一规则能自动处理其他bridge或comparison样本；
- 程序能自动识别桥接实体和“当前还缺少的关系”；
- 2K上下文能够容纳大多数训练样本；
- 该轨迹经过SFT后一定提高模型效果。

下一步实现最小Canonical SFT包装Schema，先固定版本、来源、Split和Trajectory的一致性约束；暂不实现批量启发式生成或LoRA训练。
