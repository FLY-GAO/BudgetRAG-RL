# M5：LoRA SFT阶段验收

日期：2026-08-30。结论：**M5通过，可进入M6 Answer-only GRPO**。

这是固定Internal Validation前500题上的阶段验收，不是官方Test结果，也不是最终简历性能数字。未进行RL训练，不能据此声称成本奖励有效。

## 1. M5完成了什么

1. 从固定Train前3,000条候选构造2,483条启发式轨迹，展开为5,903个Decision Example；Internal Validation前500条中411条可构造轨迹，展开977个Loss评价样本。
2. 复用推理Prompt和Search/Answer协议，只对Assistant目标动作及EOS计算Loss；输入和Padding的Labels为`-100`，4K超长数据不静默截断。
3. Qwen2.5-3B-Instruct使用BF16基础模型、FP32 LoRA，rank16/alpha32/dropout0.05，三卡DDP完成1 Epoch、246次更新。Validation Loss从0.3703860939降至0.0307862330。
4. 保存正式Adapter，并在相同autocast、卡数和Loss归一化方式下重载全部977项，Loss误差0。训练峰值显存未成功持久化，仍标记缺失，不拿重载或推理显存替代。
5. 将冻结Adapter接入现有Qwen Generator，不合并或修改已保存权重；复用M3/M4的Parser、BM25、Runner及评价函数完成真实自由生成。

核心区别：Loss评价提供正确轨迹前缀；本次Agent评价从空历史开始，Query、后续历史和最终Answer全部由模型自己产生，不能依靠教师给出下一步。

## 2. 公平比较与数据边界

两种Policy仅改变是否加载SFT Adapter，其余一致：

- 基础模型：`Qwen/Qwen2.5-3B-Instruct`；revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`。
- 数据：固定哈希顺序的Internal Validation前500题；与SFT Train样本ID交集为0；官方Validation作为项目Test，本入口不打开它。
- **不筛掉**启发式Builder拒绝的89题；每题在自带Distractor候选文档池内检索，不是全局Wikipedia检索。
- Prompt `react_agent_v1`；BM25 Top-K=3；最多3次实际Search、4个Action；贪心解码，`max_new_tokens=256`，seed42。
- 基础模型BF16，CUDA BF16 autocast；SFT另外加载FP32 LoRA，无Adapter的ReAct只有基础模型。不会修补非法JSON、无效Evidence或超预算动作。
- 生成输入仅读取ID/Question/Context；每个Policy完成全部生成后，才由独立评分步骤读取Gold。失败题仍在500题分母内。
- SFT在物理GPU0/1/3上按位置独立分片，167/167/166题；ReAct在物理GPU2运行。每个进程只见逻辑`cuda:0`，这是分题推理，不是DDP，也不合并显存。
- 单卡10题与三卡分片10题的完整预测对象逐条相同。500题分片合并后严格恢复原顺序，无重无漏。

## 3. 完整500题结果

| 指标 | B3 ReAct | B4 LoRA SFT |
| --- | ---: | ---: |
| Answer EM | 0.388000 | 0.682000 |
| Answer F1 | 0.479834 | 0.759558 |
| Evidence F1 | 0.408832 | 0.741959 |
| Evidence EM | 0.056000 | 0.444000 |
| 检索Evidence Coverage | 0.803833 | 0.895333 |
| Schema合法动作/全部动作 | 1,696/1,699（99.8234%） | 1,247/1,249（99.8399%） |
| 环境合法动作/全部动作 | 1,628/1,699（95.8211%） | 1,246/1,249（99.7598%） |
| 正常Answer终止/全部题目 | 429/500（85.8%） | 497/500（99.4%） |
| 平均Search Calls | 2.398 | 1.498 |
| 总Search Calls | 1,199 | 749 |
| 重复Query计数 | 289 | 14 |
| Input Tokens | 2,269,421 | 1,224,718 |
| Generated Tokens | 50,126 | 59,823 |
| Total Tokens | 2,319,547 | 1,284,541 |
| 平均Total Tokens/题 | 4,639.094 | 2,569.082 |

在这一固定验证前缀上，SFT的Answer F1增加0.279724，Evidence F1增加0.333127；实际搜索减少37.5313%，输入加生成Token减少44.6210%。**生成Token本身增加19.3452%**，不能说所有Token开销都下降。

纯JSON/Schema合法率两者本来都约99.8%，没有明显差距；主要改善是遵守预算、引用和任务质量，不能夸大为格式合法率大幅提升。SFT模仿较短的启发式轨迹，减少搜索不等于已经学会经过RL验证的成本权衡。

搜索次数分布：ReAct的0/1/2/3次分别为2/114/67/317题；SFT的1/2/3次分别为273/205/22题。ReAct有62题超预算、6题未知Evidence、3题非法JSON；SFT有1题未知Evidence、2题非法JSON。

SFT有5次输入超过训练4K长度，最长6,193 Token；ReAct有13次，最长6,211。推理保留完整可见历史，没有静默截断。这是训练/推理长度分布差异，后续仍需观察。

### 为什么不能只测可构造示范的411题

| 分组 | 数量 | ReAct Answer F1 | SFT Answer F1 | ReAct Evidence F1 | SFT Evidence F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Builder可构造 | 411 | 0.520152 | 0.816656 | 0.432256 | 0.792736 |
| Builder拒绝 | 89 | 0.293649 | 0.495880 | 0.300664 | 0.507473 |

只报告第一行会明显高估总体效果。拒绝组SFT平均搜索2.0674次、正常完成88/89题，但答案质量仍较低；可构造组平均搜索1.3747次、正常完成409/411题。Builder是否接受仅用于事后分组，不参与模型输入或评估筛选。

## 4. 20条代表性SFT轨迹复核

按固定结果顺序选取：全部3条协议失败、5条“覆盖Gold但答案F1=0”、4条检索未完整覆盖且答案F1=0、4条部分答案匹配、4条答案正确但证据不完整；去重后20题。逐题核对问题、Query、预测、Supporting Facts原句和引用ID。**这是定向案例检查，不是各错误类型总体比例估计**；也不替代M8跨ReAct/SFT/RL的最终失败分析。

| Sample ID | 可由轨迹直接支持的观察 |
| --- | --- |
| `5a7a58e65542990198eaf11f` | 原始Answer写出正确姓名Kenneth Vermeer，但引用超出可见范围的`:sent:4`；环境拒绝，最终预测与指标按失败处理。 |
| `5adf5ad95542993344016c5d` | Nike问题的Gold证据已覆盖，模型连续列举引用直到256 Token，JSON未闭合；不得自动补齐后算成功。 |
| `5a85d99c5542997b5ce4002f` | 过山车长度问题只覆盖一部分证据，生成达到256 Token且JSON不完整。 |
| `5a890cda554299515336127d` | 正确引用两条证据，却回答Minneapolis而Gold为Twin Cities；存在地名粒度差异，官方F1仍为0。 |
| `5ae1070e55429920d523428f` | 文本同时给出公司运营名和姐妹公司名，模型回答Cielos del Sur S.A.，而问题要Aerolíneas Argentinas；关系选择错误。 |
| `5ae5eb215542996de7b71a6e` | 模型回答Tunisia、Evidence F1=1，但Gold残留HTML字符；官方答案F1=0，记录标注噪声但不改分。 |
| `5ab72c2355429928e1fe382d` | 已见城市Tegucigalpa的“twin sister Comayagüela”，却回答人名Heather Lind；可见证据未正确用于答案。 |
| `5a80314b554299485f598584` | Gold关系指向Funk Volume，模型回答另一个厂牌Undercover Prodigy；有证据仍选择错误实体。 |
| `5a84f0c65542994c784dda93` | 原问题缺少比较对象（“does and have”），Query转向Minister，未召回Gold；需区分输入缺陷与模型失败。 |
| `5a778fc155429967ab1051fe` | 演员问题第二Query漂移到Hazel，未完整覆盖Gold Bella Thorne，最终回答Hazel。 |
| `5a810bab55429903bc27b913` | 第二Query为泛化短语“A live recording”，只覆盖一部分证据，错答巡演而非指定活动。 |
| `5abfc8935542993fe9a41e53` | 问摔跤手从事过的另一项运动，未召回Gold即一次搜索后回答professional wrestling；表现为证据不足时停止。 |
| `5a8a09b955429970aeb7022f` | 两跳找到Amager，引用完整；回答almost 200,000少了inhabitants，Answer F1=0.8、Evidence F1=1。 |
| `5a733d585542992359bc32a6` | Neale Lavis相较Gold少中间名John，答案F1=0.8；同时漏掉姓名对应的Gold句。 |
| `5adca3d75542994d58a2f68c` | 预测完整建筑名，Gold较短；答案F1=0.75，不能一概当作事实错误。 |
| `5ae7337b5542991e8301cbcd` | 已引用Swiss roll定义，却回答上位描述sponge cake roll；答案F1=0.4、Evidence F1=1。 |
| `5a714eeb5542994082a3e7ae` | 大学成立时间比较答对，但引用集合少于Gold支持集合，Evidence F1=0.6667。 |
| `5adfd50455429925eb1afaaa` | 歌名正确，但其中一篇文档引了第0句而非Gold第3句，Evidence F1=0.5。 |
| `5a7776ff5542997042120a6a` | Kwame Nkrumah回答正确，但漏一条Gold支持事实，Evidence F1=0.8。 |
| `5a79e58b5542994bb945713a` | Fabio Capello回答正确，但重复搜索Real Madrid并漏关键支持事实，Evidence F1=0.5。 |

前述3条SFT协议失败，对应ReAct都正常生成了Answer：其中Kenneth Vermeer和Nike题回答正确，过山车题则输出“证据未提供长度”的解释。这说明总体提升不代表SFT逐题支配ReAct，不能只展示获胜样例。

## 5. 验收结论与下一阶段

- 约98%动作合法率门槛：通过；报告的是更严格的环境合法率99.7598%，不是仅JSON可解析率。
- 完整Loop稳定：500题全部运行并可回放，无运行崩溃；497题正常Answer，3题受控失败，失败成本照常统计。
- 相较ReAct的引用与行为可靠性：Evidence F1显著提高、未知引用6→1、超预算62→0；纯Schema合法率基本相同，不作夸张结论。
- 训练、保存、恢复与生成：已闭环。保留这一首轮Adapter作为B4和M6初始化，不为追求完美验证分数继续改Prompt或重训。
- M6只做Answer-only GRPO；先验证Reward、rollout、组内相对优势及参数更新，再小规模训练。不要提前加入Evidence/Cost复合奖励，也不使用项目Test选配置。

## 6. 测试、产物和复现

新增6项关键测试覆盖冻结Adapter接入/错基础模型、配置边界、动作分母、Gold后接入、已有输出保护、无Gold真实Parquet读取、分片完整性/顺序/损坏文件拒绝。完整回归**335/335通过**，`pip check`通过。新增用例内可包含多个相近断言，不以数量为目标。

两组500条预测均严格恢复；原始Gold重算后的逐样本指标、总体质量、行为指标与保存文件一致，输出文件哈希通过；训练/评价ID交集0。审计脚本初次直接比较Python整数键和JSON字符串键时出现断言，统一JSON表示后通过；没有因此改变预测或指标。

主要代码：

- `src/budgetrag/agents/qwen.py`：加载基础模型及可选冻结Adapter，统一混合精度生成。
- `scripts/evaluate_sft_agent.py`：固定Validation选择、无Gold生成、分片、严格回读、后接Gold和统计。
- `configs/evaluation/sft_validation_v1.json`：两种Policy共用配置。
- `tests/test_qwen_generator.py`、`tests/test_evaluate_sft_agent.py`：新增关键测试。

主要产物位于服务器 `/home/GaoLF/projects/budgetrag-rl/`，评价目录已完整取回本地同相对路径：

| 产物 | 路径 | SHA256 |
| --- | --- | --- |
| 正式Adapter权重（仍仅服务器） | `outputs/training/sft_lora_train_v1/adapter/adapter_model.safetensors` | `8ec8d8494c89a55a6bff7ff900553e4e22585f4ca85b8f87e17e2cd339e6824f` |
| SFT完整500题Summary | `outputs/evaluation/m5_validation_v1/sft_first500_merged/summary.json` | `47575a79de287a0debb8802ebafa21086d5b1fefd36295a83a3c683feacc7637` |
| ReAct完整500题Summary | `outputs/evaluation/m5_validation_v1/react_first500/summary.json` | `c132bc6f697993d135613721cd114df4d59e1cc25285164d71db4e4eb45ff15a` |
| 四个进程相同的源码快照 | 各原始分片/单进程目录的`source_snapshot.zip` | `304879fb7f24fd964a9f81d932799e0a2260dda42fe622391cada1a85d7ab59b` |

每个结果目录包含`predictions.jsonl`、`metrics.jsonl`、`summary.json`；原始进程目录另有配置、来源与源码快照，日志在上一级目录。合并Summary引用各分片Summary哈希。预测外层`policy`和`adapter`记录Policy身份，内层复用既有ReAct Loop Schema，不代表SFT被冒充成未训练基线。

来源提交基点为`1481fcd7f5610afe1d7d991bbc3dfdc0f7357aca`，**实际运行时源码有未提交改动且服务器Git未对齐**；精确代码以压缩快照与逐文件哈希为准，不把提交号单独当作完整运行版本。实验执行时尚未推送GitHub；后续发布状态见`PROGRESS.md`，发布不会将当时的dirty实验追溯记录改写成干净提交运行。

已完成运行的命令形式如下。输出已存在，脚本会拒绝覆盖；复现新实验应复制配置、使用新的`output_root`，并重新检查GPU及源码版本，不能直接照抄历史卡号。

```bash
# 激活budgetrag-rl环境，预先按空闲显存选择CUDA_VISIBLE_DEVICES。
PYTHONPATH=src python scripts/evaluate_sft_agent.py --policy react --source-git-commit <完整源码基点SHA>
PYTHONPATH=src python scripts/evaluate_sft_agent.py --policy sft --shard-index 0 --shard-count 3 --source-git-commit <完整源码基点SHA>
# 另两个独立进程分别使用shard-index 1/2；三个分片均完成后：
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/evaluate_sft_agent.py --policy sft --shard-count 3 --merge --source-git-commit <完整源码基点SHA>
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m unittest discover -s tests -q
```

本次推理峰值allocated/reserved：SFT物理0为6.735/7.650 GiB、物理1为6.405/6.938、物理3为6.476/7.145；ReAct物理2为6.452/7.838。它们不是训练显存。三个SFT分片分别耗时1162.7/1194.3/1071.8秒，ReAct1328.6秒；因并行方式和共享GPU条件不同，不直接据此比较推理速度。
