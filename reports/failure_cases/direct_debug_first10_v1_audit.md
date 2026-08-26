# Direct Debug 前10条开发诊断审计

> **审计日期：** 2026-08-26（Asia/Shanghai）
> **状态：** development diagnostic
> **配置：** `configs/evaluation/direct_debug_first10_v1.json`
> **运行Git状态：** Commit `c94ef55`，dirty
> **适用范围：** 仅固定Debug划分前10条，不是完整Direct Baseline结果

## 1. 审计目的

本审计把固定数据中的Question、Gold Answer和Supporting Facts，与服务器保存的Direct预测及Answer指标按`sample_id`连接，检查三件事：

1. 生成、评估和持久化链路是否发生样本错配、答案泄漏或输出损坏；
2. 自动EM/F1是否能正确反映每条预测，是否存在别名或Gold形式造成的解释边界；
3. 当前流水线是否具备扩展到完整200条Debug的工程条件。

审计只描述从Question、Prediction、Gold和Supporting Facts中能够观察到的行为。仅凭Direct输出无法确定模型究竟是“没有相关知识”还是“有知识但没有完成关系推理”；这需要后续与Fixed RAG在相同样本上的结果对照。

## 2. 总体结果

| 项目 | 结果 |
| --- | ---: |
| 样本数 | 10 |
| 有效非空输出 | 10 |
| 输出格式错误 | 0 |
| Answer EM | 0.10 |
| Answer F1 | 0.23 |
| Answer Precision | 0.25 |
| Answer Recall | 0.216667 |
| 输入 / 生成 / 总Token | 649 / 50 / 699 |
| 平均每题Token | 69.9 |

预测文件连续两次贪心运行的SHA256均为`6bb425dfff4e83d89164351d5e83bb84be3cc384b819759cd98263f5b46b0c1e`。这说明在相同模型revision、Prompt、样本顺序和生成配置下，本次10条预测可重复。该事实只说明确定性链路正常，不代表模型效果稳定性已经在完整数据或多个随机种子上得到验证。

## 3. 逐样本行为审计

| # | Sample ID | Prediction | Gold | EM / F1 | 主要行为诊断 | Supporting Facts给出的判定依据 |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | `5a712aae5542994082a3e610` | Johnny Galecki | Johnny Galecki | 1 / 1.0 | 正确 | `Rings`演员表与Johnny Galecki页面共同连接`Roseanne`和`The Big Bang Theory`。 |
| 2 | `5a7188685542994082a3e86e` | Real Betis | RCD Mallorca | 0 / 0.0 | 候选筛选/关系连接错误 | 升级球队有三支；其中RCD Mallorca页面明确说明其位于Palma。模型选择了错误球队。 |
| 3 | `5a7220bd55429971e9dc92aa` | 1946 | 1930 | 0 / 0.0 | 人物识别后属性错误 | 剧集页面指向贯穿各季的Jeremy Lloyd，其人物页面出生年份为1930。 |
| 4 | `5a72224a55429971e9dc92bf` | Khalīlah wa-lāmūs | The Jewel of Medina | 0 / 0.0 | 目标作品识别错误 | `The Jewel of Medina`讲述Aisha的虚构人生；Muhammad页面说明其为伊斯兰教创始人。 |
| 5 | `5a73316b5542992359bc327b` | Doug Liman | Douglas Eric "Doug | 0 / 0.4 | 语义答案正确，Gold形式异常/不完整 | 两条Supporting Facts都明确指向Doug Liman；Gold文本看起来截断于全名中间。官方指标应保留，但不能把该样本解释为完全事实错误。 |
| 6 | `5a7348e15542992359bc32d9` | Williamson County | Sullivan County | 0 / 0.5 | 同名实体消歧与地理关系错误 | 数据指向New Hampshire的Lebanon High School，再通过Grantham连接到Sullivan County。模型可能关联了另一所同名学校。 |
| 7 | `5a7352c555429901807dafc2` | The Citizen's Manifesto | Manifesto of the Sixteen | 0 / 0.4 | 文档标题识别错误 | `Manifesto of the Sixteen`是1916年文档；Anarchism页面给出“自我治理、志愿机构”的描述。 |
| 8 | `5a73af8855429908901be313` | Lenny Henry | Diane Morgan | 0 / 0.0 | 两个节目人物交集错误 | `Live at the Electric`和Diane Morgan页面共同证明Diane Morgan出现在两个节目中。 |
| 9 | `5a74b1e555429916b01641e0` | Martin Scorsese | Jerry Lewis | 0 / 0.0 | 共演关系与人物属性连接错误 | `Arizona Dream`演员表同时包含Johnny Depp、Faye Dunaway和Jerry Lewis；Jerry Lewis页面同时满足导演、演员、人道主义者描述。 |
| 10 | `5a74c03055429974ef308c54` | Madonna | David Gray | 0 / 0.0 | 专辑、歌手与榜单属性连接错误 | Supporting Facts把1998年专辑`White Ladder`、David Gray及其英国榜首成绩连接起来。 |

## 4. 如何解释这些失败

- 第1条是严格正确样本，证明Direct模型并非对所有多跳问题都无法作答。
- 第5条是指标解释边界：官方EM/F1实现本身没有算错，问题来自Gold文本形式。项目不能私自修改Gold或为了提高分数启发式修补模型答案；应保留官方指标，并在Failure Analysis中另行标注。
- 其余8条是明确的最终答案错误，但当前只能标注为候选筛选、实体消歧、属性连接或集合交集等“行为层失败”。不能仅凭最终答案断言是知识缺失还是推理失败。
- 第2、3、6、8、9、10条尤其适合以后做Direct与Fixed RAG的配对分析：若检索到当前Supporting Facts后转为正确，更支持“缺少可访问证据”；若仍错误，更支持“证据使用或关系推理失败”。

本审计不增加主观的“人工准确率”。第5条只作为单独的语义/标注备注，正式数值仍使用固定官方EM/F1，避免为提高结果而改变评价口径。

## 5. Go/No-Go结论

### 工程扩展：Conditional GO

满足扩展到完整200条Debug的工程条件：

- 10/10样本成功生成，无空输出或基础设施异常；
- 样本顺序与Split Manifest一致，预测与Gold按`sample_id`严格连接；
- Question-only生成边界未发现Gold或Supporting Facts泄漏；
- predictions、answer_metrics和summary均可回读，记录数、哈希和代码来源一致；
- 重复贪心运行得到相同逐样本预测文件哈希；
- 当前输出字段足以通过固定数据Manifest重新连接Question、Gold和Supporting Facts进行审计。

### 发布与简历使用：NO-GO

当前仍不具备正式报告条件：

- 只有固定前10条，样本量不足；
- 运行时Git为dirty，不能唯一对应一个发布快照；
- 尚未运行完整200条Debug，也没有Fixed RAG等对照方法；
- 第5条暴露Gold形式边界，需要在后续失败分析中保留人工标签，但不能修改官方指标。

因此，下一步应先形成可追溯的干净阶段Commit，再使用同一配置体系运行完整200条Debug Direct诊断。完整运行后仍需报告官方指标、Token分布、错误数量和失败类别，不能把本次10条数字写入简历。
