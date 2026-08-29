# M5.2 `heuristic_gold_v1` 真实Train样例审计（Bridge + Comparison）

> 状态：一条Bridge和一条Comparison真实HotpotQA Train样本的完整轨迹、Environment回放及SFT前处理已通过；另按固定顺序完成前100条Bridge与前100条Comparison的边界扫描。第一版单样本构造器已实现一次/两次Search成功路径及稳定拒绝原因，统一质量过滤也已完成单例连接验收；批量统计、SFT数据文件和训练尚未完成。

## 1. Bridge样本与Split边界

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

## 6. Comparison样本：一次检索后停止

为了避免只根据Bridge样本设计规则，程序按固定Split的SHA256顺序选取项目Train中的第一条Comparison样本，而不是人工挑选容易成功的案例。

| 字段 | 值 |
| --- | --- |
| Sample ID | `5aba5bfc5542994dbf0198f1` |
| 来源 | HotpotQA Distractor官方Train |
| 项目Split | Train候选 |
| Type / Level | `comparison` / `medium` |
| Question | `What profession does Roberta Vinci and Jeļena Ostapenko have in common?` |
| Gold Answer | `tennis player` |

该样本确认不属于Debug、Internal Validation或项目Test。初始User消息不包含Gold Answer。两条Gold Supporting Facts分别说明Roberta Vinci是意大利网球运动员，Jeļena Ostapenko是拉脱维亚职业网球运动员，对应Evidence ID为：

```text
hpqa:v1:7eb9ed1f5028fcfc33cb:sent:0
hpqa:v1:f7568e925d41979ecf73:sent:0
```

使用原问题进行第一次BM25检索，Top-5结果为：

| Rank | Title | Score |
| ---: | --- | ---: |
| 1 | Roberta Vinci | 7.090615 |
| 2 | 2017 Dubai Tennis Championships – Women's Doubles | 2.207944 |
| 3 | Jeļena Ostapenko | 1.843669 |
| 4 | 2016 St. Petersburg Ladies' Trophy – Singles | 1.240980 |
| 5 | 2014 Orto-Lääkärit Open – Doubles | 1.223041 |

在K=1和K=2时，Document Recall与Evidence Coverage均为0.5；第二名是关键词匹配较高但不能补齐答案的干扰段落。K=3时两项指标都达到1.0，两名人物的职业证据已经同时可见。因此最短正向轨迹是：

```text
原问题Search → tennis player Answer（引用两条已见Evidence）
```

现有Parser、BM25、Environment、Trajectory、Canonical SFT包装、Decision Example展开、真实Qwen Tokenizer和评价模块的连接验收结果如下：

| 检查项 | 结果 |
| --- | ---: |
| Action序列 | `SEARCHED → ANSWERED` |
| Search Calls / Remaining Budget | 1 / 2 |
| Answer EM / F1 | 1 / 1.0 |
| Document Recall / Retrieval Evidence Coverage | 1.0 / 1.0 |
| Citation Evidence EM / F1 | 1.0 / 1.0 |
| Canonical严格Payload回放 | PASS |
| Decision Example数量 | 2 |
| Search样本Prompt / 监督 / 总Token | 291 / 26 / 318 |
| Answer样本Prompt / 监督 / 总Token | 1,124 / 68 / 1,193 |

两个Decision Example均低于第一版2K上下文上限，最终输出`comparison_heuristic_trajectory=PASS`。本步隐藏全部GPU，没有加载模型权重或写SFT数据文件。

这个样本说明Comparison通常是在两个显式实体之间收集并比较并列证据。它虽然是多跳问题，但第一次Observation已经包含回答所需的两条事实；此时再发起第二次搜索不会增加必要证据，只会制造Over-search。该结论只适用于当前证据充分的状态，不表示所有Comparison问题都只需一次搜索。

## 7. 小规模边界抽查与拒绝规则

边界审计脚本按项目Train的固定SHA256顺序分别读取前100条Bridge和前100条Comparison，在`top_k=5`下只使用原问题检索，然后才用Gold Supporting Facts判断证据是否完整。它不会把Gold答案或Gold标题放入Query或BM25索引。

| 边界现象 | 数量 | 含义 |
| --- | ---: | --- |
| Comparison原问题Top-5证据不完整 | 32 / 100 | Comparison不能固定为“一次搜索” |
| Comparison原问题Top-5证据完整 | 68 / 100 | 证据充分时一次搜索即可停止 |
| Bridge原问题Top-5证据完整 | 77 / 100 | Bridge不能固定为“两次搜索” |
| Bridge原问题Top-5证据不完整 | 23 / 100 | 部分Bridge确实需要继续搜索 |

这是固定Train前缀上的规则诊断，不是正式数据集统计或最终实验指标。

两个Comparison不足样本进一步使用只来自Question的实体聚焦Query：

| Sample | 第二Query | 第二次检索结果 | 处理决定 |
| --- | --- | --- | --- |
| `5a8133945542995ce29dcbdc` | `John Cameron Mitchell American actor` | 缺失Gold文档排Rank 1；两次结果合并后Document Recall/Evidence Coverage均为1.0 | 可构造两次Search轨迹 |
| `5ab298f6554299194fa9342a` | `James Cameron nationality` | 仍被同名人物、电影和公司文档干扰；合并后两项覆盖仍为0.5 | v1拒绝，不用隐藏的`Canadian filmmaker`补Query |

第二个失败案例回答的是Victoria Larimore与James Cameron国籍是否相同。Gold说明前者是美国导演、后者是加拿大电影人，但第一次Observation没有提供能够消歧James Cameron的可靠信息。如果把Gold中的职业或国籍复制进Query，Retriever可能更容易成功，却会让训练输入偷看未来答案。因此“无泄漏Query仍无法补齐证据”必须是合法的拒绝原因。

两个Bridge充分样本也证明了题型不能决定搜索次数：

- `5a7b74355542997c3ec9718f`的原问题Top-2已召回`Billy Joel`和`Fantasies &amp; Delusions`；
- `5adeb11755429975fa854f73`的原问题Top-2已召回`Woody Guthrie`和`Jim Abel`。

结合前面的成功轨迹，`heuristic_gold_v1`冻结为以下最小规则：

1. 所有样本先用原问题执行一次Search；
2. Gold只在检索完成后检查当前可见Evidence是否充分；充分则立即生成Answer，不按题型追加搜索；
3. 证据不足时，第二Query的实体必须逐字来自Question或已见Observation，关系词也必须来自Question或已见内容；
4. 第二次检索补齐全部Gold Evidence后才生成Answer；最终Evidence ID必须真实可见；
5. 无法构造可追溯Query、第二次检索仍不完整、动作非法、超过2K或其他质量检查失败时拒绝样本，不用隐藏Gold修补；
6. 第一版最多使用两次Search；更长路径留到v1质量和覆盖率统计完成后再决定。

这里使用Gold决定“保留还是拒绝”和生成最终Answer标签，属于离线SFT数据构造；Gold仍不会出现在模型的System/User输入中。

## 8. 当前审计证明了什么、没有证明什么

已经证明：

- Train/Debug/Internal Validation/Test边界可以在构造前检查；
- Bridge样本可以在不泄漏初始Gold的情况下，根据首次Observation中的桥接实体构造第二次Search；
- Comparison样本在原问题检索已覆盖全部必要证据时应立即Answer，而不是机械地执行第二次Search；
- 多跳问题的监督搜索次数由可见证据是否充分决定，不能按题型固定为两次；
- 第二跳Query的关键实体可以逐项追溯到Question或可见Observation；
- 无泄漏第二Query可能成功，也可能因实体歧义继续失败；失败样本必须允许拒绝；
- Environment会保留未使用预算，并在证据充分时接受Answer；
- Answer、Retriever、Citation Evidence和Trajectory回放可以共同验收一条SFT轨迹。

尚未证明：

- 程序能自动识别桥接实体和“当前还缺少的关系”；
- 冻结规则在整个Train上的接受率、题型分布和失败原因；
- 2K上下文能够容纳大多数训练样本；
- 该轨迹经过SFT后一定提高模型效果。

“原问题检索后证据已经充分”的分支、第二Query来源证明和第二次Search现已实现。真实Morehead样本成功生成`Search→Search→Answer`；真实James Cameron样本执行合法第二Query后仍缺证据，保留两次Search成本并以`incomplete_evidence_after_second_query`拒绝。

统一质量过滤会在构造器成功后重新计算Answer与Citation Evidence指标，复查首Query、后续Query可见来源和重复行为，再用真实Qwen Chat Template生成Assistant-only Labels并检查2K上限。Morehead样本在Top-K=5时第三个Decision Example达到2,993 Token，因此即使答案、证据和Query均正确仍以`example_too_long`拒绝；改为Top-K=3后，三个Decision Example分别为326、1,103和1,819 Token，全部通过。这个单例为第一版采用Top-K=3提供工程依据，但不能代替全Train的接受率、检索覆盖和Token分布统计。下一步增加批量汇总，仍不直接生成训练JSONL或开始LoRA训练。
