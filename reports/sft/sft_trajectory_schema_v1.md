# M5.1 SFT 轨迹与监督样本 Schema v1

> 状态：设计已确定，尚未实现代码、生成数据或启动训练。本文定义第一版SFT数据的事实来源、模型可见输入、监督目标、Loss边界和防泄漏约束。

## 1. SFT在本项目中学习什么

SFT不是直接教模型背诵HotpotQA答案，而是进行行为克隆：给定当前Agent状态，让模型预测下一步正确的Search或Answer动作。

```text
当前状态
  = Question
  + Remaining Search Budget
  + Search History
  + 已经真实检索到的Observation

监督目标
  = 下一个合法Search JSON
  或下一个合法Answer JSON
```

M4已经证明Agent工程链路可以运行，但Prompt Policy不会稳定停止、改写Query和引用Evidence。M5首先修复这些行为能力，暂不优化Search Cost Reward。

## 2. 两层数据表示

第一版区分“磁盘上的完整轨迹”和“训练时展开的单步样本”。

### 2.1 Canonical SFT Trajectory

磁盘中一行保存一道题的完整、正确、可回放轨迹。它复用M3的`Trajectory`事实结构，并增加SFT来源信息：

```json
{
  "schema_version": 1,
  "trajectory_id": "sfttraj:v1:<deterministic_hash>",
  "source": {
    "sample_id": "hotpotqa_train_sample_id",
    "split": "train",
    "builder": "heuristic_gold_v1",
    "data_revision": "1908d6afbbead072334abe2965f91bd2709910ab",
    "prompt_version": "react_agent_v1"
  },
  "trajectory": {
    "schema_version": 1,
    "sample_id": "hotpotqa_train_sample_id",
    "config": {
      "top_k": 5,
      "max_search_calls": 3
    },
    "initial_state": "复用现有Trajectory Payload",
    "steps": "只包含合法SEARCHED步骤和最终ANSWERED步骤",
    "final_state": "由轨迹严格验证"
  }
}
```

这里的`trajectory`不是另一套新格式，而是直接复用已经通过严格序列化和回放测试的M3 Schema。SFT包装层只补充来源和版本，不复制第二份Question、Action、Observation或Final Answer事实。

### 2.2 Expanded Decision Example

训练加载器不会直接把整行JSON交给模型，而是从完整轨迹的每个决策位置生成一个临时单步样本：

```json
{
  "example_id": "sftex:v1:<trajectory_id>:step:<n>",
  "messages": [
    {"role": "system", "content": "现有Agent System Prompt"},
    {"role": "user", "content": "由当前Trajectory前缀渲染的状态"}
  ],
  "target_action": {
    "role": "assistant",
    "content": "{\"action\":\"search\",\"query\":\"...\"}"
  }
}
```

`messages`必须调用现有`render_agent_messages(trajectory_prefix)`生成；`target_action.content`必须调用现有`serialize_action(action)`生成。它们都是派生值，不作为磁盘中的第二份事实来源。

## 3. 为什么采用“一次决策一个训练样本”

假设一条正确轨迹是：

```text
Question
→ Search 1
→ Observation 1
→ Search 2
→ Observation 2
→ Answer
```

它会展开为三个样本：

| 样本 | 模型输入 | 监督目标 |
| --- | --- | --- |
| Step 1 | Question、初始预算、无Observation | Search 1 JSON |
| Step 2 | Question、Search 1历史、Observation 1 | Search 2 JSON |
| Step 3 | Question、两次搜索历史、两次Observation | Answer JSON |

这样做有四个原因：

1. 与真实推理完全一致：Runner每一步也是根据当前Trajectory重新渲染Prompt；
2. Loss边界简单：只训练当前Action，不训练System、Question或Observation；
3. 每一步可以独立校验、过滤、统计和控制采样比例；
4. 完整Trajectory仍是唯一事实来源，不需要保存大量重复Prompt文本。

第一版不使用新的`tool`角色，也不把Observation伪装成Assistant消息；训练和推理都继续使用当前确定性的System/User两条消息。

## 4. Loss Mask

经过Qwen Chat Template后，一条训练序列可以抽象为：

```text
[System Tokens][User State Tokens][Assistant Prefix][Target Action Tokens][EOS]
```

Labels定义为：

```text
[-100 ................. -100][Target Action Token IDs][EOS ID]
```

- System、Question、预算、历史Query和Observation只作为条件输入，Label设为`-100`，不参与交叉熵Loss；
- 只有目标Search/Answer JSON及结束Token参与Loss；
- 不能对整段输入计算Loss，否则模型会被要求复述问题和检索证据，而不是专注学习动作；
- Prompt Token长度必须通过真实Qwen Tokenizer计算，不能用字符串长度代替。

第一轮上下文上限为2K Token。超过上限的样本先过滤并统计，不能静默右截断，因为右截断可能删除目标Action，左截断又可能删除问题、预算或被引用Evidence。是否扩大到4K必须由超长样本比例和显存实测决定。

## 5. 模型可以看到什么

模型可见输入必须与M4 ReAct推理保持一致：

- 固定Agent System Prompt；
- Question；
- Current Step、已使用Search Calls、Remaining Budget；
- 历史Query；
- 已执行搜索返回的标题、句子Evidence ID和原文。

模型不可见：

- Gold Answer；
- Gold Supporting Facts标记；
- 尚未检索到的Gold标题或句子；
- BM25内部`index_text`和未返回候选；
- 样本难度、类型和最终评价分数；
- 项目Test的任何Question、Answer、Supporting Facts或轨迹。

最终Answer JSON中的答案文本是监督标签，因此允许来自Gold Answer；但它只能出现在Assistant目标中，不能提前出现在System/User输入中。

## 6. Gold信息的允许用途

Gold Answer和Supporting Facts只能在离线轨迹构造与过滤阶段使用：

- 判断当前Observation是否已经包含回答所需证据；
- 从已经可见的句子中选择最终要引用的Evidence ID；
- 验证最终Answer及Evidence是否正确；
- 选择一条候选轨迹是否保留。

Gold不能把当前状态中不可推导的信息偷偷写进Search Query。例如第二跳Gold标题尚未出现在Question或已见Observation时，不能直接把该标题复制成目标Query。否则模型面对输入时根本没有办法推导这个标签，SFT只会学习不稳定的“猜答案式搜索”。

第一版Query必须由以下可见信息构造：

- Question中的实体、关系和约束；
- 已检索句子中明确出现的桥接实体；
- 当前还缺少的关系描述。

Gold可以帮助离线程序从多个可见候选中选择正确桥接实体，但最终Query中的每个关键实体都必须能在模型输入中找到来源。

## 7. 数据Split边界

| 数据部分 | SFT用途 |
| --- | --- |
| 当前200条Debug | 只做代码回归和行为检查，不进入正式训练 |
| 85,247条Train候选 | 构造SFT训练轨迹；先抽200～500条Smoke Test，再扩展 |
| 5,000条Internal Validation | 构造独立验证输入，用于选Checkpoint和配置，不参与参数更新 |
| 7,405条项目Test | 不构造训练轨迹，不用于选择Prompt、Checkpoint或超参数 |

同一个`source.sample_id`不能同时出现在Train与Validation；完整轨迹展开出的多个Decision Example必须继承同一Split，不能按Step重新随机划分，否则会发生同题泄漏。

## 8. 轨迹合法性与过滤条件

一条Canonical SFT Trajectory必须满足：

1. 初始State干净，问题、Top-K和搜索预算有效；
2. 中间步骤全部是合法`SEARCHED`，最后一步且仅最后一步是`ANSWERED`；
3. 每个Action都能通过严格Parser，序列化后与`raw_text`一致；
4. Search Query非空，搜索次数不超过预算；
5. 每个Observation确实由对应Query和固定Retriever得到；
6. Answer引用的Evidence ID全部已经出现在此前Observation中；
7. 最终Answer达到预设质量要求，Evidence引用通过Gold后连接评价；
8. 没有重复Query、未知Evidence、非法JSON或失败终止；
9. 每个目标Query的关键实体都能追溯到Question或此前可见Observation；
10. Chat Template后的每个Decision Example不超过上下文上限。

第一版只使用正向示范，不直接把M4中非法JSON、超预算或未知Evidence轨迹当作训练目标。失败轨迹可以用于分析或构造修正后的新轨迹，但修正结果必须重新通过Environment回放，不能只改字符串。

## 9. 一个合成示例

下面的内容仅用于解释Schema，不来自HotpotQA，也不会进入训练集。

问题：

```text
What country was the director of The Example born in?
```

正确轨迹：

```text
Step 1 target:
{"action":"search","query":"The Example director"}

Observation 1:
evidence_id=demo:film:sent:0 | text=The Example was directed by Alice.

Step 2 target:
{"action":"search","query":"Alice birthplace country"}

Observation 2:
evidence_id=demo:alice:sent:0 | text=Alice was born in France.

Step 3 target:
{"action":"answer","answer":"France","evidence":["demo:film:sent:0","demo:alice:sent:0"]}
```

Step 2的Query可以被监督，是因为`Alice`已经出现在Observation 1；如果Observation 1没有出现`Alice`，却直接使用隐藏Gold把它写入Query，就违反了信息边界。

## 10. M5.1验收与下一步

本设计满足以下要求：

- 复用现有Trajectory、Prompt Renderer和Action Serializer，不创建平行协议；
- 一条完整轨迹可以确定性展开为多个Decision Example；
- 模型输入、监督目标和Loss Mask边界明确；
- Gold只用于离线构造/过滤及Answer目标，不泄漏进推理可见输入；
- Debug、Train、Internal Validation和项目Test职责分离；
- 超长样本、失败轨迹和无法从可见状态推导的Query有明确处理规则。

真实Train样本`5ab381b155429969a97a816b`已经通过两次Search、提前停止、Answer/Evidence满分和严格Trajectory回放验收，详见`reports/sft/heuristic_gold_v1_real_sample_audit.md`。该结果只验证一条人工轨迹的规则可行性，尚未证明自动构造器能够覆盖其他样本。下一步实现最小Canonical SFT包装Schema；构造规则稳定前不实现批量生成、不安装SFT训练依赖，也不启动LoRA训练。
