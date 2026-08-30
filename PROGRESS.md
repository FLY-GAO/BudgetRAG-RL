# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-30（Asia/Shanghai）
> **当前里程碑：** M5已完成训练、恢复及500题自由生成行为验收；下一阶段M6 Answer-only GRPO尚未开始
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

M0～M5已完成阶段验收。M5从Train前3,000条候选构造2,483条轨迹/5,903个Decision Example；Internal Validation前500条中411条形成977个Loss评价样本。三卡DDP完成1 Epoch、246次更新，Validation Loss由0.37038609降至0.03078623，正式Adapter全量重载误差0。随后在未经Builder筛选的固定500题上完成自由生成与同配置ReAct对照：SFT环境动作合法率1246/1249=99.7598%，正常Answer终止497/500；Answer F1 0.759558、Evidence F1 0.741959、平均Search 1.498次；ReAct对应为95.8211%、429/500、0.479834、0.408832、2.398次。20条代表性SFT轨迹已复核，3条协议失败均保留。M5门槛通过，M6尚未开始；这些是Internal Validation阶段结果，不是最终Test或RL成本奖励结论。

### M5收尾与M6会话交接（2026-08-30）

用户最新决定：默认一个M阶段一个会话。当前窗口已完成M5，可以新开窗口做M6；不因阶段内的小步骤完成而切换窗口。

- 生成入口`QwenGenerator.from_pretrained(adapter_path=...)`已接入冻结LoRA，保持BF16 autocast/FP32 Adapter；新入口`scripts/evaluate_sft_agent.py`只从官方Train读取内部Validation的ID/Question/Context，全部生成后才读取Gold。权重、来源和输出哈希可核对，dirty源码另存`source_snapshot.zip`。
- 新增6项关键测试后，完整回归335/335、`pip check`通过。固定10题SFT 27/27动作环境合法、10/10正常回答；ReAct 35/36动作环境合法、9/10正常回答。单卡SFT与三卡独立推理分片合并后全部预测对象完全一致。
- **500题评价已完成：** SFT三片在物理GPU0/1/3上独立推理并严格合并，ReAct在物理GPU2完成；500个ID无重无漏、与Train无交集，两组逐样本和总体指标从Gold重新计算一致。三个SFT受控失败为1条未知Evidence、2条256 Token截断导致非法JSON；未修补输出。对照中纯Schema合法率都约99.8%，不能声称格式大幅改善，主要提升为预算遵守、答案和引用质量。
- **产物与运行状态：** 正式Adapter仍位于服务器 `/home/GaoLF/projects/budgetrag-rl/outputs/training/sft_lora_train_v1/adapter/`，哈希未变。两组完整结果位于`outputs/evaluation/m5_validation_v1/sft_first500_merged/`和`react_first500/`；全部评价目录、分片、配置、日志和源码快照已取回本地，同步后49个结果文件哈希核对通过。检查时本项目训练/评价进程均已结束，0/1/3号卡恢复空闲，2号卡只保留其他用户任务。
- **检查与限制：** 完整回归335/335、`pip check`通过；监督Loss评价与自由生成评价均已完成，但训练峰值显存仍标记缺失。阶段总结见`reports/sft/m5_sft_acceptance_v1.md`，包括完整表格、411/89子组比较、20个复核样本ID、限制与复现方式；M8最终held-out及跨RL阶段失败分析仍未完成。
- **版本交接：** 2026-08-30经用户明确授权，M5验收提交`8b2fda53c66e70a0203a3f8c271654804250f167`已推送至GitHub `main`，并核对远端提交号一致；包含此前两个训练提交及训练恢复、Adapter推理、500题评价、测试与阶段文档。本条记录作为后续文档提交保存；实验执行时的dirty源码仍以归档快照和哈希为准。服务器仍采用定向文件同步，Git历史未随本地对齐，且含须保留的无关改动，不能假设服务器工作树干净。数据、Adapter和`outputs/`未上传GitHub。
- **下一会话目标：** 完成M6 Answer-only GRPO，从当前正式SFT Adapter初始化，先解释并验收Reward/rollout/组内优势与参数更新，再进行小规模真实训练。不得重复M5训练/finalize/已有评估，不进入M7复合Reward，不用Test选配置，不推送GitHub。

## 2. 已完成事项

- M5完成：训练数据、Assistant-only监督、BF16 LoRA、保存/恢复、冻结Adapter推理、500题自由生成同口径对照与20条代表性轨迹分析均通过阶段验收。来源、结果和限制见第9节及阶段报告；未启动M6或新增Reward。
- 明确项目方向：成本感知的自适应检索 Agent；
- 明确核心问题：Over-search、Under-search 与 Accuracy-Cost Trade-off；
- 明确主线：HotpotQA → BM25 → Search/Answer Agent → LoRA SFT → GRPO；
- 主模型确定为 `Qwen/Qwen2.5-3B-Instruct`；
- 明确单张 24GB RTX 4090 足以完成 Qwen2.5-3B 基础推理，3B LoRA/QLoRA 核心版本可按任务使用一张或多张空闲 GPU；
- 更新服务器 GPU 授权：不设最多两张或必须完全空闲的限制；每次检查实时状态后，在能容纳任务并保留安全余量的卡中优先选择空闲显存最大的物理GPU，空闲显存接近时再选利用率较低者；允许在剩余显存充足时与已有任务共享显卡，但不得终止、抢占或干预他人进程；
- 明确 Baseline、Reward、Search Cost Sweep、Ablation 和 Failure Analysis 的第一版实验框架；Budget Sweep归入B8条件性扩展；
- 冻结第一版范围：B0～B7及统一held-out评估是完成主线，B8多预算训练和FullWiki泛化检查改为条件性扩展；B7完成前不增加第二数据集、Dense/Hybrid Retriever、Reranker、Search Critic、第二种RL算法、更大模型或复杂前端。SFT先扩展至3,000～5,000条候选并由Validation结果决定是否继续扩大，失败分析目标收缩为约20～30条代表轨迹。
- 核对 Search-R1、Search Wisely、R1-Searcher、OTC-PO、IKEA、StepSearch 等相关工作，项目定位调整为复现与扩展；
- 创建项目级说明、进度交接和公开 README 文档；
- 完成新旧八份文档的交叉审计，补回执行门槛、SFT 数据策略、里程碑验收和风险降级等信息；随后按用户确认删除四份早期设计文档；
- 项目早期曾按 `PROJECT.md` 建立完整目录骨架；进入 M1 后按用户要求删除未来阶段的空占位目录和全部 `.gitkeep`，改为有真实文件时再创建目录；
- 修正数据与输出忽略规则：Manifest 可追踪，`data/raw/`、`data/processed/` 和 `outputs/` 中的实际产物保持忽略；
- 将当前文档、目录骨架、忽略规则和旧文档删除记录提交到 `main`，并同步到 GitHub 和目标服务器；
- 完成 M0.1 服务器只读检查：操作系统、GPU、驱动、CPU、内存、磁盘、Python、Conda、Git、调度工具和网络状态均已记录；
- 服务器原有 Git 历史与当前 GitHub 历史不相交；对齐前已保留服务器本地备份分支和 stash，随后将服务器 `main` 安全对齐到当前 GitHub `main`。
- 明确学习型协作原则：项目成果与学习过程同等重要；由 Codex 按本步学习价值决定让用户动手还是直接实现，核心知识保持参与和讲解，机械性工作由 Codex 完成，所有改动均需解释和测试。
- 用户已在服务器创建 Conda 环境 `budgetrag-rl`，Python 3.11.15、解释器路径和 pip 路径检查通过。
- 用户已安装 `torch 2.11.0+cu128`；CUDA 可用，单卡限制生效，RTX 4090 上的 Tensor 平方和运算得到预期结果 14.0。
- 用户已安装 `numpy 2.4.6`；PyTorch Tensor 与 NumPy Array 互操作和共享内存行为验证通过，原缺少 NumPy 的警告已解决，`pip check` 无依赖冲突。
- 创建最小 `pyproject.toml`，声明 setuptools 构建后端、项目元数据、Python 3.11 约束、已验证的 NumPy/PyTorch 依赖和 `src` 包布局；TOML 解析与关键字段检查通过。
- 创建最小 `src/budgetrag/__init__.py`；服务器 editable install 成功，`import budgetrag` 精确指向当前仓库源码，发行包版本为 0.1.0；
- 为 Python 构建产物补充 `*.egg-info/`、`build/`、`dist/` Git 忽略规则。
- 用户创建 `scripts/check_environment.py` 的第一版：可输出 Python、平台、NumPy、PyTorch 和 PyTorch CUDA Runtime 版本；直接运行和无副作用导入测试通过。
- 环境脚本已增加 CUDA 可用性、可见 GPU 数量和 GPU 名称输出；默认视图识别 4 张 4090，`CUDA_VISIBLE_DEVICES=0` 时只识别一张逻辑 `gpu_0`。
- 环境脚本已完成三元素 GPU Tensor 运算、结果校验、最终 PASS 和 CUDA 缺失失败路径；单卡成功、无卡非零退出和安全导入三组验收通过。
- 固定并安装最小 Hugging Face 推理依赖：`transformers 5.14.1`、`tokenizers 0.22.2`、`safetensors 0.8.0`、`accelerate 1.14.0` 和 `huggingface-hub 1.28.0`；editable 项目元数据已同步这些依赖。
- Hugging Face 组件导入、核心 API 和 `AutoConfig.for_model("qwen2")` 架构注册检查通过；本阶段未访问或下载模型权重。
- 服务器直连 `huggingface.co` 超时，确认 `https://hf-mirror.com` 可访问；通过 `HF_ENDPOINT=https://hf-mirror.com` 和 `HF_HUB_DISABLE_XET=1` 下载固定 revision 的模型快照。
- `Qwen/Qwen2.5-3B-Instruct` revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 已缓存到服务器用户级 Hugging Face Cache；12 个文件、2 个 Safetensors 权重分片均存在，离线加载配置和分词器通过。
- 用户创建 `scripts/smoke_test_qwen.py` 的第一个子步骤，完成固定 revision 的离线 Tokenizer 加载、Qwen Chat Template 构造和输入 Token 统计。
- 随后在同一脚本中加入固定 revision 的 BF16 单卡模型加载与实际模型信息检查；3.09B 参数的 `Qwen2ForCausalLM` 已在一张 RTX 4090 上成功加载。
- `scripts/smoke_test_qwen.py` 已完成确定性生成闭环：输入搬移、`inference_mode()`、贪心 `generate()`、新增 Token 切片、解码、答案断言和进程内峰值显存统计均已验证；M0 验收完成。
- 在 `pyproject.toml` 中加入直接依赖 `datasets==5.0.1`；服务器安装后 `datasets 5.0.1`、`pyarrow 25.0.1` 可正常导入，editable metadata 与 `pip check` 通过。
- 固定 HotpotQA 数据仓库 revision `1908d6afbbead072334abe2965f91bd2709910ab`；确认 Distractor 包含 3 个 Parquet 文件，总计约 342.60 MiB。
- 使用 `streaming=True` 成功读取一条 Distractor Validation 样本，核对了 7 个顶层字段、10 篇候选文档、2 篇支持文档及其金标准句子；尚未下载完整数据集。
- 创建最小 `scripts/inspect_hotpotqa.py`：固定数据集 ID、Distractor 配置、Validation Split 和数据 revision，流式加载第一条样本并输出可复核摘要。
- 完成第一条样本的数据结构学习与检查：将 Supporting Facts 配对为 `(title, sent_id)`，正确标记2篇 Support、8篇 Distractor，并定位两条金标准句子；M1.1 完成。
- 将固定 revision 的3个 Distractor Parquet 下载至服务器 `data/raw/hotpotqa/1908d6afbbead072334abe2965f91bd2709910ab/`；逐文件大小和 Hub LFS SHA256 全部一致，PyArrow 元数据读取通过。
- 创建 `data/manifests/hotpotqa_distractor_1908d6af.json`，记录不可变来源、存储根目录、Split、相对路径、文件大小、SHA256、行数和全局合计；Manifest 与服务器实际文件反向校验通过。
- 完成固定划分的只读候选分析：官方 Train/Validation 内部 ID 均唯一且交集为0；候选方案将官方 Train 哈希划分为200条 Debug、85,247条 Train、5,000条内部 Validation，并将7,405条官方 Validation 保留为项目 Test，四组互不重叠。
- 创建纯函数 `budgetrag.datasets.splits.create_split_ids`，将固定命名空间与样本 ID 的 SHA256 排序封装为与文件顺序无关的四分法逻辑；加入标准库单元测试覆盖确定性、数量、无交集、完整覆盖和非法输入。
- 创建 `scripts/create_hotpotqa_splits.py`，从原始数据 Manifest 定位 Parquet、读取真实 ID、调用纯划分函数并生成 `data/manifests/hotpotqa_distractor_splits_v1.json`；显式保存 Debug/内部 Validation ID，Train/Test 由来源规则定义，并为四组记录 ID 摘要、类型和难度统计，M1.2 完成。
- 按最新编码规范将现有项目级英文 Docstring 和关键英文注释改为中文，并补充近期数据检查/划分代码的用途、输入输出、设计原因和关键边界说明；仅更新说明文本，运行逻辑未改变。
- 创建 `budgetrag.evaluation.answer_metrics`，实现与 HotpotQA 官方评测一致的答案标准化顺序（小写、删除 ASCII 标点、删除英文冠词、合并空白）和 Exact Match；加入中文 Docstring 与人工样例单元测试。
- 在 `answer_metrics` 中实现官方 Token-level Answer F1：使用 `Counter` 多重集合交集计算匹配 Token，返回 F1/Precision/Recall，并对 `yes/no/noanswer` 类别答案和空答案保持官方特殊行为；M1.3 完成。
- 创建 `budgetrag.evaluation.evidence_metrics`，以 `(title, sent_id)` 集合计算 Supporting Fact EM、Precision、Recall 和 F1，覆盖漏证据、多余证据、重复证据、空集合及严格标题/句号匹配；M1.4 和整个 M1 完成。
- 完成 M2.1 检索粒度与 ID 设计：BM25 按 HotpotQA Context 段落检索，Agent 按句子引用；全量只读统计发现 507,494 个唯一标题中有 1,821 个标题对应多个文本版本，因此 `doc_id` 不能只依赖标题。
- 创建 `budgetrag.retrieval.corpus.build_document_record`：使用标题和原始句子列表的版本化 SHA256 摘要生成稳定 `doc_id`，为每句话生成可追溯 `evidence_id`，同时保留原始句子和供 BM25 使用的 `index_text`；真实 Scott Derrickson 样例固定为 `hpqa:v1:41f9fa70f5667317f6cc`。
- 在 `corpus.py` 中增加 `build_sample_documents`，将一道题的并行标题/句子列表转为保持原顺序的 `DocumentRecord` 列表，并拒绝列长度错位、单题重复标题和重复 `doc_id`；`Ed Wood`/`Ed Wood (film)` 人工样例验证二者具有不同 ID。M2.2 的纯转换子步骤完成，Parquet I/O 尚未开始。
- 创建 `scripts/build_debug_corpus.py`：根据来源/Split Manifest 分批扫描两个 Train Parquet，只选择固定200条 Debug 样本；按 Split ID 顺序构建每题独立的 Context 语料，并在写出前验证全部 Gold `(title, sent_id)` 都能映射到内部 Evidence ID。
- 生成服务器端 `data/processed/hotpotqa/debug_corpus_v1.jsonl` 及可追踪 Manifest；实际包含200个按题语料、1,979次段落出现、1,975个唯一 `doc_id`、7,970次句子出现和490条已完整映射的 Gold Evidence。JSONL 不包含 question、answer 或 Gold 标签，M2.2 完成。
- 将代码直接使用且服务器已安装的 `pyarrow==25.0.1` 补为 `pyproject.toml` 直接依赖；editable metadata、`pip check` 和全部测试通过。
- 创建 `budgetrag.retrieval.bm25.tokenize`：统一对 Query 和 `index_text` 提取 Unicode 字母/数字片段并使用 `casefold()` 归一化；第一版不删除停用词、不做词干还原或同义词扩展，先保证规则简单、确定、可解释。M2.3 的分词子步骤完成。
- 在 `budgetrag.retrieval.bm25` 中实现单题内存 `BM25Index`：预计算词频、文档频率和平均长度，使用 `k1=1.5`、`b=0.75` 的TF饱和/长度归一化公式和正值IDF，提供 `scores(query)` 与确定性 `search(query, top_k)`。
- BM25 Query重复Token先去重，防止Agent关键词堆砌；并列分数使用稳定 `doc_id` 作为后备排序键。人工 `Ed Wood` 样例中人物段落排在电影干扰段落之前，M2.3完成。
- 创建 `budgetrag.evaluation.retrieval_metrics.retrieval_scores`：按唯一Gold标题计算Document Recall，按精确 `(title, sent_id)` 计算Gold Evidence Coverage，并返回是否覆盖全部Gold文档/句子的布尔诊断；重复输入先去重，空Gold视为数据错误。
- 人工多跳样例验证K从1增至2时只增加电影干扰项，Recall/Coverage保持0.5；K=3召回第二篇Gold文档后两项均升至1，M2.4完成。
- 创建固定配置 `configs/retriever/bm25_debug_original_question_v1.json` 和 `scripts/evaluate_debug_retriever.py`；按`sample_id`连接无标签Debug JSONL与原始Question/Supporting Facts，只搜索一次完整候选排名并按K=1～5前缀计算指标，保存逐样本结果、Top-5 Miss、P50/P90延迟和完整来源/代码哈希。
- 完成200条Debug原问题BM25诊断：Top-5平均Document Recall为0.8775、Evidence Coverage为0.874167、全Gold Evidence成功率为0.765；全候选Retrieval Upper Bound为1，47条Top-5 Miss已单独保存。
- 完成400次Gold标题Oracle Query诊断：目标文档Top-1/3/5成功率分别为0.8725/0.97/0.995；原问题Miss主要来自第二跳实体未出现在初始Query，而不是目标段落不存在。两次运行的确定性结果摘要均为 `525e8e19edc154642acccad254c1c8cf1c97c488f9ff85fe94972ee50b27e9b0`，M2.5和M2验收完成。
- 完成M3.1严格Action Schema：定义不可变`SearchAction`和`AnswerAction`，固定动作名称、非空Query/Answer、tuple形式Evidence及确定性JSON序列化；空Evidence保留为合法行为，未知Evidence ID留给Environment做语义检查，Parser与Environment职责边界已通过测试固定。
- 完成M3.2严格Action Parser：仅接受顶层JSON对象和Search/Answer精确字段，不从Markdown说明中猜测或提取JSON；重复键、非标准常量、未知动作、字段缺失/多余、类型错误和空值被转换为10类稳定错误码，合法结果转换成M3.1可信动作而不执行环境语义检查。
- 完成M3.3的Episode State子步骤：定义不可变状态快照、搜索历史、已见Evidence集合、最终回答和三类终止原因；剩余搜索预算为0不会自动终止，引用Evidence必须已见且去重，状态计数与历史长度不一致会被立即拒绝。
- 完成M3.3的Search Observation子步骤：将真实BM25 Top-K结果逐字段复制为不可变`SearchObservation → ObservedDocument → ObservedSentence`结构，保留排名、分数、标题和稳定ID，不暴露`index_text`、Question、Answer或Gold标签，并可汇总Agent实际可见的Evidence ID集合。
- 完成M3.3合法Search状态转移：`apply_search`在未终止且有预算时调用BM25、构造Search Observation，再原子性创建新Episode State；同步增加步骤/搜索次数与Query历史、合并去重已见Evidence，旧状态保持不变，最后一次搜索用完预算后仍等待Answer。
- 完成M3.3合法Answer状态转移：`apply_answer`允许零预算直接回答和空Evidence，保留已见Evidence与搜索计数；引用按首次出现顺序去重，未见Evidence通过专门`UnknownEvidenceError`交给上层处理，成功后增加一步并生成`ANSWERED`终态。
- 完成M3.3统一Step入口：`step_from_text`把原始文本依次接入Parser和合法Search/Answer转移；Parser失败、未知Evidence和超预算Search分别生成带稳定错误码的`INVALID_ACTION`或`SEARCH_BUDGET_EXCEEDED`终态，合法Search返回Observation，合法Answer正常终止。人工JSON已跑通完整Search→Observation→Answer闭环。
- 完成M3.4 Trajectory Schema子步骤：版本化`Trajectory`从初始State连续验证每个`AgentStepResult`，检查问题/预算/步骤、搜索计数、Query历史和已见Evidence不可跳变；保存原始文本、Action、Observation、错误和每步State，终止后不可追加，并生成键/集合顺序稳定的紧凑JSON。
- 完成M3.4严格Payload反序列化子步骤：逐层重建Action、Observation、Episode State、Step和Trajectory，复用既有领域约束，并交叉核对Schema版本、精确字段、派生预算、原始模型文本与Action、Search Query、Answer内容、引用Evidence、步骤索引和最终State；未知版本、额外字段及不一致数据不会被静默接受。
- 完成M3.4 Trajectory JSONL子步骤：以“一行一条完整轨迹”原子写入同目录临时文件，全部序列化并`fsync`成功后才替换目标文件；读取采用Iterator逐行恢复可信对象，拒绝空行、重复JSON字段、非标准常量、损坏JSON和无效Payload，并报告准确文件与行号。成功轨迹和Parser失败轨迹的多条往返已通过测试，M3整体完成。
- 完成M4.1 Agent Prompt Renderer子步骤：System消息固定Search/Answer JSON协议、证据引用和预算规则，User消息从活动Trajectory渲染Question、步数、搜索消耗、剩余预算、Query历史和全部已见Observation；只展示标题、可引用句子Evidence ID和原文，不展示BM25内部`index_text`或不可引用`doc_id`，函数不接收Gold Answer或Supporting Facts。终止轨迹不能继续生成Prompt，同一轨迹输出保持确定。
- 完成M4.1 Qwen生成接口子步骤：固定Qwen2.5-3B-Instruct模型ID和revision，单设备BF16离线加载一次后可重复生成；输入经真实Chat Template和Tokenizer，使用`inference_mode()`与贪心解码，只切出新增Token并返回未经修补的原始文本、输入Token数和生成Token数。物理GPU由进程外`CUDA_VISIBLE_DEVICES`选择，源码只引用逻辑`cuda:0`。
- 完成M4.1模型驱动单步闭环：新增真实集成脚本，从固定Debug语料和原始Parquet按`sample_id`连接Question与无标签Context，只读取`id/question`而不读取Answer或Supporting Facts；依次执行Prompt、Qwen生成、M3 Step和Trajectory追加，并输出Token、Action、Observation、预算和终止状态。首次真实运行生成合法Search，BM25返回目标人物文档，状态与轨迹连续更新。
- 完成M4.1多步Agent Runner的确定性实现：从干净Trajectory开始，每轮重新渲染包含完整历史与Observation的Prompt，调用最小Generator协议，把原始输出交给M3并追加Trajectory，直到Environment终止或达到独立`max_steps`保护上限；`AgentLoopResult`保留逐步Generation、配置、停止原因，以及输入/生成/总Token累计。真实Qwen与Fake Generator共用同一协议，基础设施异常不会被伪装成Agent错误。
- 完成M4.1真实多步链路首次验收：扩展原单步脚本支持可配置`max_steps`并逐步输出Action、Outcome、检索标题、预算、终止原因和累计Token；同一Qwen实例完成Search→Observation→第二轮Prompt→Answer Action。Runner与M3全程无崩溃且停止原因正确，但3B模型第二步引用了不可引用的文档`doc_id`而不是带`:sent:<n>`的句子Evidence ID，因此轨迹以`INVALID_ACTION`终止；该结果保留为Prompt歧义和模型引用失败样例。
- 完成M4.1句子级Evidence引用修复与复测：Environment/Trajectory继续保留稳定`doc_id`用于检索追踪，但Prompt不再展示不可引用文档ID；每条句子显式渲染为`evidence_id=... | text=...`，System消息要求复制含`:sent:<number>`后缀的完整ID。定向与全量测试通过，同一真实样本第二步改为引用两个已见句子ID，轨迹以`ANSWERED`正常终止；修复前失败样例仍保留用于后续Failure Analysis。
- 完成M4.2 Direct LLM最小定义：固定`direct_qa_v1` Prompt只接收Question并要求最短答案，不接收Retriever Context、Gold Answer或Supporting Facts；逐样本Schema保存`sample_id`、Question、原始输出、仅去除两端空白的预测答案、HotpotQA规范化答案、模型/revision/Prompt/生成配置、输入/生成/总Token及错误。空输出记录稳定`empty_output`，解释性输出不会被启发式截取，模型/CUDA异常继续上抛；Fake Generator已验证输入边界与Payload。
- 完成M4.2真实Direct单样本闭环：新增Smoke Test从固定Debug划分选择样本，只读取`id/question/answer`，将Question单独传给Direct生成，模型完成后才由评估层连接Gold并复用M1 Answer EM/F1；固定Qwen、revision、Prompt版本与Token成本均输出。首条真实预测为`Johnny Galecki`，与Gold一致；该结果只证明生成/评估链路可用，不作为数据集级Baseline指标。
- 完成M4.2 Direct结果JSONL持久化：逐行Payload被视为不可信输入并严格恢复领域对象，拒绝未知Schema/方法、缺失或额外字段、重复JSON键、NaN/Infinity、被篡改的规范化答案、答案与原始输出不一致、错误状态不一致及Token总数不一致；文件级检查`sample_id`唯一和配置完全一致。写入使用同目录临时文件、`flush/fsync`和`os.replace`，空输入、类型错误、重复样本、混合配置或中途异常均不会覆盖旧完整文件，读取采用带准确行号的Iterator。
- 完成M4.2 Direct批量核心：`DirectGenerationInput`从类型上只允许`sample_id/question`进入生成阶段；`run_direct_batch`使用同一Generator按固定顺序逐条生成并拒绝空输入、重复ID或错误类型。`evaluate_direct_batch`在生成结束后要求Gold映射与结果ID集合完全一致，再计算逐样本Answer EM/F1/P/R；空输出作为空预测自然计0分。批次对象验证顺序和配置一致，派生有效/错误数、平均Answer指标及输入/生成/总Token，并输出不含Gold文本和原始预测的汇总Payload。
- 完成M4.2真实Direct前10条开发诊断入口：固定配置从Split Manifest选择Debug前10个ID，一次扫描Parquet后把Question输入与Gold映射分离，只加载一次Qwen并按固定顺序生成；预测、逐样本Answer指标和汇总均原子写入服务器Git忽略目录。汇总记录完整实验配置、数据/代码/Git/运行时来源及输出哈希，并明确标记`development_diagnostic`。真实运行使用物理GPU 2映射逻辑`cuda:0`，10条均有效，EM=0.10、F1=0.23、总Token=699。
- 完成M4.2前10条行为审计：按`sample_id`连接Question、Prediction、Gold与Supporting Facts，逐条标注正确、候选筛选、人物属性、目标作品、同名实体消歧、文档标题、人物交集、共演关系和专辑归属等可观察失败。审计不从最终答案臆测模型内部原因，也不新增主观人工准确率；`Doug Liman`对截断Gold的案例单独标为语义正确/Gold形式边界。结论为工程扩展`Conditional GO`、正式发布与简历使用`NO-GO`。
- 完成M4.2完整200条运行预检：新增固定`direct_debug_200_v1`配置，并把实验入口拆为无GPU`prepare/preflight`与真实`run`两个阶段。预检严格验证配置、Raw/Split Manifest关系、两个Train Parquet的大小与SHA256、200个ID的存在性/唯一性/固定首尾顺序和输出路径；隐藏全部GPU后仍通过，且运行前后完整200条输出目录均不存在，证明没有加载模型或写入结果。
- 完成M4.2完整200条Direct开发诊断：在用户明确暂不推送GitHub的前提下，保留dirty状态并明确降级运行。物理GPU 3当时完全空闲并映射为逻辑`cuda:0`；200/200条均生成有效非空输出，EM=0.21、F1=0.268131，输入/生成/总Token为13,507/966/14,473。预测、指标、Summary和终端日志均保存并验证哈希，逐样本ID与固定Debug顺序完全一致。
- 完成M4.2生成长度上限诊断：`DirectBaselineResult.reached_generation_limit`只记录生成Token是否等于配置上限，不武断等同于截断；若Fake Generator返回超过上限的计数则拒绝结果。批次汇总记录达到上限的样本数，逐样本`answer_metrics.jsonl`记录布尔诊断，不修改预测、错误状态或EM/F1。旧200条预测无需迁移即可只读回放出1条达到上限，原EM/F1保持不变。
- 完成M4.3 Fixed RAG单样本核心：`run_fixed_rag`强制使用去除两端空白后的原问题固定检索一次，按配置截取Top-K并复用不可变`SearchObservation`；当前最终Prompt只展示文档排名、标题和原始句子，不展示稳定ID、BM25分数、`index_text`、Gold Answer、Supporting Facts或未召回候选。结果Schema仍保存完整Doc/Evidence ID、分数、可见原文、原始与规范化答案、配置、Token和错误，兼顾模型输入效率与离线追溯。
- 完成M4.3 Retrieved Context Token成本：`QwenGenerator.count_text_tokens`使用生成所用的同一Tokenizer并显式关闭特殊Token，对实际渲染的Context（含文档排名、标题、格式和原句）计数；0篇文档固定记0。该值是完整输入Token的子集，不重复加入总Token，并拒绝布尔/非整数、非正的有文档计数及超过完整输入Token的不一致结果。
- 完成M4.3真实单样本Smoke Test：新增脚本在生成前只读取固定Debug无标签Context与Parquet的`id/question`，验证Manifest/语料哈希并提供隐藏GPU预检；Qwen生成结束后才第二次读取`answer/supporting_facts`，再计算Answer与Retriever覆盖指标。固定第一条Top-5真实运行覆盖全部Gold文档/句子并回答`Johnny Galecki`，Answer EM/F1均为1。
- 完成Fixed RAG Prompt成本审计与配对修正：临时含长Doc/Evidence ID的Context为1,267 Token，其中606 Token（47.8295%）来自ID/格式；Fixed RAG不需要输出Evidence引用，因此最终Prompt移除ID但结果Schema继续保存。相同样本、Top-K、模型revision和贪心解码复跑后Context/Input/Total Token从1,267/1,343/1,347降至661/737/741，生成均为4 Token，答案与Gold覆盖均保持不变。该结论只证明此样本上的格式成本下降，不代表总体效果。
- 完成M4.3 Fixed RAG严格结果恢复与JSONL：从不可信Payload逐层重建Config、ObservedSentence、ObservedDocument、SearchObservation和FixedRAGResult，拒绝未知版本/方法/配置、字段缺失或多余、Query漂移、排名错位、伪造Evidence ID、答案规范化和Token冗余字段不一致。多结果写入要求样本ID唯一且配置相同，使用同目录临时文件、`flush`、`fsync`和`os.replace`原子替换；读取流式返回并携带准确文件行号。
- 完成M4.3 Fixed RAG批量评估核心：生成输入只允许`sample_id/question/documents`，同一Generator按固定顺序复用，每道HotpotQA题为自己的候选池单独建立BM25索引并执行一次原问题Top-K检索。生成完成后才按`sample_id`严格连接`FixedRAGGold`，同时计算Answer EM/F1/P/R、Document Recall、Evidence Coverage、全Gold覆盖率、搜索次数及Retrieved/Input/Generated/Total Token；批次汇总不保存具体Gold内容或原始预测。结果、输入、Gold的ID/顺序/语料一致性和配置一致性均有前置校验。
- 完成M4.3 Fixed RAG前10条配置与批量入口：固定Raw/Split/Corpus Manifest、Debug前10条、原问题BM25 Top-5、Qwen revision、`fixed_rag_qa_v1`、贪心生成64 Token和独立输出目录。入口先验证配置、Manifest关系、Parquet/Corpus大小与SHA256，只读取`id/question`和无标签Context，按Split ID恢复顺序并完成每题BM25；同一Generator完成全部预测后才读取`answer/supporting_facts`，再保存严格预测JSONL、Answer/Retrieval指标和含代码/数据/Git/运行时哈希的汇总。
- 完成M4.3 Fixed RAG前10条真实开发诊断：首次选择物理GPU 1后遇到其他进程抢占，模型加载OOM且确认未创建输出；改用空闲物理GPU 3后离线完成10条。10/10预测有效，Answer EM/F1为0.40/0.49，Mean Document Recall/Evidence Coverage为0.80/0.75，全部Gold文档/证据覆盖率均为0.60；固定10次搜索，Retrieved/Input/Generated/Total Token为6,373/7,152/43/7,195，无样本达到生成上限。
- 完成M4.3前10条与Direct配对审计：两者都正确1条、仅Fixed正确3条、仅Direct正确0条、两者都错6条。Fixed比Direct多6,496 Total Token，约为Direct的10.29倍；4条检索不完整样本全部错误，6条完整覆盖样本中仍有2条官方EM错误。审计分别保留无收益固定搜索、二跳证据纠错、Under-search、完整证据下Reader失败和截断Gold等案例，不把小样本开发数字用于简历。
- 完成M4.3完整200条配置与预检：新增独立`fixed_rag_debug_200_v1`配置，只把固定样本数扩为200并使用独立输出目录，不复制算法脚本。预检增强为对全部所选样本逐题建立BM25并执行原问题Top-5，避免后续样本的损坏索引文本直到GPU运行中途才暴露；真实200条预检确认候选文档数3～10、实际返回3～5、200/200次检索均完成，Gold未加载且输出目录未创建。
- 完成M4.3完整200条Fixed RAG真实开发诊断：物理GPU 3映射为单张逻辑`cuda:0`，同一Qwen实例完成200条逐题BM25 Top-5和答案生成。200/200预测有效，Answer EM/F1/P/R为0.58/0.655965/0.656480/0.679917；Mean Document Recall/Evidence Coverage为0.8775/0.874167，153条完整覆盖全部Gold Evidence；Retrieved/Input/Generated/Total Token为142,552/158,662/1,035/159,697，无样本达到生成上限。
- 完成M4.3 200条严格核验和Direct配对统计：严格回读200条预测/指标并核对顺序、配置、派生汇总、Gold后连接、运行设备与输出哈希；`run.log`仅在整批成功后从临时目录移入实验目录。配对得到both-correct/fixed-only/direct-only/both-wrong为37/79/5/79；Fixed比Direct多145,224 Token，约为Direct的11.03倍。153条完整Evidence覆盖样本Fixed EM为0.692810，47条不完整样本为0.212766；另审计5条Direct正确但Fixed错误的反例，证明检索并非单调改善。
- 完成M4.4 Fixed 2-Step v1协议和第二次Query子步骤：第一次固定用原问题检索，模型只读取Question与第一次Observation，并且只能输出严格Search JSON；复用通用Action Parser后再施加阶段约束，合法Answer单独记为`answer_not_allowed`，非法JSON保留底层细粒度错误。重复原问题的第二次Query不被静默修复，后续仍执行并统计Duplicate Query；两次Observation按搜索顺序保存，最终上下文按稳定`doc_id`去重且不跨Query混排BM25分数。成本口径覆盖两次Retriever调用、Query生成和最终Answer生成的所有实际Token读取。新增7项测试，服务器全量176项测试通过；该子步骤当时尚未实现Observation合并、最终Answer和完整单样本运行。
- 完成M4.4 Observation合并子步骤：没有把两次结果伪造成一次`SearchObservation`，而是新增带`search_number`来源的唯一文档上下文视图；按Search 1排名顺序后接Search 2排名顺序，使用稳定`doc_id`去重，重复文档保留第一次出现的对象、原始rank和score，并单独保存重复ID用于诊断。相同Observation重复输入和空结果都有明确定义，原始两次Observation及真实搜索成本不受合并影响。新增5项测试后服务器全量181项测试通过；该子步骤当时尚未渲染最终Answer Prompt或执行第二次真实检索。
- 完成M4.4最终Answer Prompt子步骤：合并Context按`[Search n, Document rank]`展示首次来源、原始排名、标题和句子原文；User消息包含原问题及两个真实Query，但不显示`doc_id`、`evidence_id`、BM25分数、重复诊断或Gold字段。最终Reader直接复用Fixed RAG的System指令，确保两种Baseline回答要求一致，差异主要来自额外Query生成与检索上下文；空检索使用稳定占位文本，输入和渲染保持确定。新增4项测试后服务器全量185项测试通过；尚未连接Retriever、两次Generator调用和结果Schema。
- 完成M4.4单样本成功路径：新增固定Top-K、Query/Answer生成上限、模型revision和双Prompt版本配置；严格按原问题检索→第一次Context计数→生成并解析第二次Search→第二次检索→合并Context并计数→生成非空答案执行，同一Retriever与Generator实例复用且函数不接收Gold。成功结果保存两次原始Observation、第二次Query原文/可信Action、合并视图、原始/规范化答案和分阶段Token，派生两次实际搜索、原始/唯一/重复文档、重复Query、Retrieved/Input/Generated/Total Token；Retrieved Context是两次完整输入的子项，不重复加入Total。新增3项测试后服务器全量188项测试通过；非法Query与空答案目前明确拒绝成功结果，尚未成为批量可统计失败。
- 完成M4.4统一单样本错误路径：成功专用结果升级为`Fixed2StepResult`，稳定区分第二次Query解析错误、Query阶段提前Answer和最终空答案。前两者在第一次搜索与Query生成后停止，实际Search Calls为1且Answer阶段Token为0；空答案保留两次搜索、两次生成、合并Context和全部实际成本。底层Action Parser错误详情继续保存，未生成的字段必须为`None`/0，成功与各失败状态由结果对象交叉验证；Retriever、Generator返回类型等基础设施异常不转成模型错误。新增4项测试后服务器全量192项测试通过，单样本工程核心完成但尚不可持久化。
- 完成M4.4版本化Payload子步骤：`Fixed2StepResult.to_payload()`输出schema版本、方法、样本/问题、两次原始Observation、第二次Query原文/Action/底层解析错误、预测、总体错误、配置，以及实际搜索/重复Query/原始与唯一文档/分阶段Token等可重算诊断。合并Context只保存`search_number + doc_id + rank`引用和重复ID，不重复复制句子；成功、Query失败和空答案均可由标准`json.dumps(..., allow_nan=False)`编码，Payload不含Gold或Supporting Facts。既有定向23项和全量192项测试扩展后仍全部通过；当前只保证可信对象向Payload转换，尚未从不可信Payload恢复。
- 完成M4.4严格Payload恢复子步骤：新增独立恢复入口，将磁盘/网络Payload视为不可信输入，逐层要求精确字段和类型，再重建Config、Sentence、Document、两次Observation、SearchAction、Parser错误及统一结果对象。合并Context只从两次Observation重新计算；最终以规范Payload完整对比Search Calls、合并引用、重复Query/文档诊断和全部Token汇总，未知版本/方法/字段、伪造Evidence ID、动作与原文不一致、宽松布尔整数及篡改冗余值均被拒绝。成功、Query失败和空答案三种结果无损往返；新增4项定向测试后服务器全量196项测试通过。JSONL文件I/O仍未实现。
- 完成M4.4原子JSONL文件层：一行保存一条不含Gold的完整Fixed 2-Step结果，写入时检查结果类型、非空输入、样本ID唯一和整批配置一致；同目录临时文件全部序列化并`flush/fsync`后才以`os.replace`替换目标，中途迭代异常、重复ID、混合配置和非法元素均保留旧完整文件并清理临时文件。读取使用Iterator逐行严格解码，拒绝空行、损坏JSON、重复字段、NaN/Infinity、无效Payload、重复ID和混合配置，错误包含准确文件与行号。新增4项文件测试后定向8项、服务器全量200项测试通过；尚未运行真实模型。
- 完成M4.4单样本无GPU预检：新增固定Debug入口，核对Corpus/Raw/Split Manifest哈希、语料大小/哈希、无Answer/Gold声明、Debug归属、Train Parquet与Question；随后用原问题真实执行BM25 Top-5，构造不可变第一次Observation并渲染第二次Query的System/User消息。服务器在`CUDA_VISIBLE_DEVICES=`下固定选择第一条样本，10篇候选中返回5篇，首篇为`Johnny Galecki`，输出`gold_loaded_before_generation=False`、`output_written=False`和PASS；脚本编译、无副作用导入及全量200项测试通过。真实Qwen尚未运行。
- 完成M4.4单样本真实Qwen闭环与Prompt修复：物理GPU 0映射为逻辑`cuda:0`，固定revision Qwen只加载一次并供两次生成复用。Query Prompt v1和仅增加抽象转义提醒的v2都把题目中的标题引号复制成未转义JSON，严格Parser正确记为`invalid_json`并在实际1次搜索后停止；两份失败预测分别原子保存且严格回读。v3改为要求无引号普通检索关键词并给出有效JSON正例后，模型生成合法`Johnny Galecki roles`，完成第二次检索、合并上下文和答案`Johnny Galecki`。结果在读取Gold前已原子落盘、严格回读，三版结果均无Gold/Supporting Facts结构字段；v3单样本Answer EM/F1、Document Recall、Evidence Coverage均为1，Search Calls为2，总Token为1,846。该样本第一次检索已经覆盖全部Gold，第二次检索5篇中4篇重复且只新增1篇无关文档，是潜在Over-search开发案例，不可外推为总体结论。
- 完成M4.4无Gold批量生成核心：新增只含`sample_id/question/documents`的严格生成输入，每题建立独立BM25候选池并复用同一个Generator，按固定顺序调用已验收的单样本核心。批次对象保留全部成功和预期模型失败，并从逐样本事实派生有效/错误数、稳定错误码、实际Search Calls、第二次搜索完成数、重复Query、原始/唯一/重复文档和Query/Answer分阶段Token；Summary不包含Gold、原始模型输出或预测文本。3条Fake样本覆盖成功、第二Query非法和最终空答案，总搜索数按实际行为得到5而非固定6；新增4项测试，服务器全量204项测试通过。Gold后连接仍未实现。
- 完成M4.4严格Gold后连接与批量评价：新增独立Gold和逐样本指标对象，评价入口只在完整`Fixed2StepBatchGeneration`产生后接收Gold，并要求结果/输入顺序完全一致、Gold ID集合不多不少、Question一致，以及两次Observation中的文档确实来自生成时同一候选池且标题/句子/Evidence ID未变化。成功、Query失败和空答案全部保留在指标分母；无有效答案按空预测计0分，但实际已经发生的一次或两次检索照常计算合并Document Recall/Evidence Coverage。批次Summary在原预测侧成本/错误汇总上增加Answer与Retrieval均值，不复制Gold、原始输出或预测文本。新增4项测试后定向8项、服务器全量208项测试通过。
- 完成M4.4前10条Debug配置和无GPU预检入口：固定Debug前10条、每题BM25 Top-5、第一次原问题/第二次模型生成Query、两次固定搜索、Qwen revision、Query Prompt v3、Answer Prompt v1、两阶段各64个生成Token、贪心解码和独立输出目录。入口复用已验收的Manifest/Parquet/Corpus无Gold数据校验，按Split ID而非文件顺序准备输入，并对所选每一题实际执行第一次BM25、构造Observation和Query Prompt；`--validate-only`分支不调用Qwen模型加载，第二次搜索也必须等待真实Query。3项临时真实文件集成测试覆盖全样本遍历、后续样本损坏、采样和Prompt版本错误；服务器真实10条预检确认候选均为10篇、每题Top-5、10个Query Prompt，且隐藏GPU、未读Gold、未加载模型、未创建输出目录。服务器全量211项测试通过。
- 完成M4.4统一真实运行入口的无GPU验收：脚本一次创建Generator并调用无Gold批量核心，最后一条预测结束后才首次读取Gold并严格评价；逐样本指标额外保存有效性、稳定错误码、实际Search Calls、重复Query/文档和总Token，但不复制Gold、Prompt或原始输出。输出采用目录级事务：在最终目录同一父目录的隐藏临时目录中原子写入预测、指标和Summary，预测还需严格回读一致，全部成功后才以`os.replace`一次发布整个目录；目标已存在时在模型加载前拒绝覆盖，Summary故障会清理临时目录且不留下伪完整目标。Fake Generator两条样本精确验证3次模型调用后才读Gold，一条成功、一条Query解析失败，Search Calls=3、总Token=83；新增3项测试后定向6项、服务器全量214项通过。该子步骤当时尚未运行真实GPU。
- 完成M4.4真实前10条开发诊断与配对审计：运行前确认物理GPU 0、1、3空闲且GPU 2有他人进程，本次只暴露物理GPU 0并映射为逻辑`cuda:0`。10/10条预测有效且都完成第二次搜索，Answer EM/F1为0.30/0.39，Mean Document Recall/Evidence Coverage为0.90/0.866667，20次搜索返回100个文档位置、去重后66篇、重复34篇，总Token为18,956。严格磁盘回读、固定ID顺序、重新连接Gold计算、Summary派生字段、文件大小/SHA256、运行时GPU记录和无Gold标签字段检查全部通过。相同10条Fixed RAG为EM/F1 0.40/0.49、10次搜索、7,195 Token；第二次搜索把完整Gold Evidence覆盖从6条提高到8条，却少答对1条，形成Over-search、Query漂移、检索增益未转化和Reader退化案例。该结果为dirty工作区开发诊断，不可用于简历。
- 完成M4.4完整200条配置和无GPU预检：新增独立`fixed_2step_debug_200_v1`配置，只把前10条配置的`run_name`、`sample_count`和`output_dir`扩展到完整200条，模型revision、双Prompt版本、BM25 Top-5、两次搜索和双生成上限保持不变，继续复用统一运行脚本。服务器隐藏GPU后按固定Split顺序遍历200题，候选文档数3～10、第一次检索返回3～5篇，200次BM25和200个Query Prompt均成功；固定首尾ID、数据/语料哈希与配置SHA256均核对通过，Gold未加载、模型未加载，预检前后目标输出目录均不存在。
- 完成M4.4完整200条真实开发诊断、严格核验和三Baseline分析：运行前确认物理GPU 0、1、3空闲且GPU 2有他人进程，本次仅暴露物理GPU 0。200/200条有效且全部完成两次搜索，Answer EM/F1为0.635/0.708683，Mean Document Recall/Evidence Coverage为0.9625/0.96，400次搜索、总Token 430,124。严格回读200条预测/指标，重新连接Gold计算、固定顺序、配置、Summary、文件大小/SHA256、Gold时序、GPU记录和无标签泄漏检查全部通过。相对Fixed RAG，Fixed 2-Step纠正23条、破坏12条，净增加11条EM正确；33条Evidence Coverage提高，但新增32条完整覆盖中仅16条最终正确。两轮1,994个返回文档位置中有635个重复，Query阶段自身消耗204,894 Token。开发报告明确将该结果视为高成本固定策略点，不作为简历指标；M4.4工程验收完成。
- 完成M4.5 ReAct v1公平配置和单样本结果包装：新增`ReActConfig`固定Qwen revision、Prompt版本、BM25 Top-K、最大Search Calls、最大Steps和每步生成上限，并要求`max_steps`至少比搜索预算多一步，保证用完预算后仍有Answer机会。`run_react`只负责创建干净Episode/BM25/Trajectory并复用统一`run_agent_loop`，没有复制Parser、Environment、Prompt或循环。`ReActResult`从真实Trajectory派生答案、引用、Action/Search数量、Parser/Environment/Runner失败码、重复Query/文档和Token成本；超预算Search不计入实际Retriever调用。Fake Generator覆盖立即Answer、Search后Answer、重复Search、非法JSON和超预算Search，5项定向测试和服务器隐藏GPU全量219项测试通过。本步未加载真实模型、读取Gold或写实验结果。
- 完成M4.5 ReAct版本化Payload：`ReActResult.to_payload()`保存schema/method、固定配置、完整Trajectory、逐步Token事实、最终答案/规范化答案/引用、Runner与Environment终止、稳定失败码，以及Action/Search/重复Query/重复文档和总Token冗余诊断，不接收或复制Gold。结果对象额外要求每个Generation原始文本与对应Trajectory Step完全一致，避免Action轨迹和Token记录错位。立即Answer、Search后Answer、非法JSON、超预算Search均通过标准JSON编码与无Gold字段检查；故意篡改Generation文本时正确拒绝。定向6项和服务器隐藏GPU全量220项测试通过；该子步骤完成时尚未实现不可信Payload恢复或文件I/O。
- 完成M4.5 ReAct严格对象恢复：新增`react_result_from_payload`，先执行顶层与嵌套字段、标准类型、schema/method和配置检查，再复用M3恢复器重建Trajectory，根据逐步Token记录重建GenerationResult，最后组合AgentLoopResult与ReActResult。额外检查Observation中每个Evidence ID必须与文档ID、句子ID一致，并以恢复对象重新生成的规范Payload与原输入完整比较，拒绝答案规范化、终止原因、Search/重复文档及Token冗余值篡改。成功Answer、Invalid Action和超预算三种结果无损往返；5项定向测试与服务器隐藏GPU完整225项测试通过。本步没有实现JSONL文件读写、调用GPU或产生效果指标。
- 完成M4.5 ReAct原子JSONL文件层：一行保存一条不含Gold的完整ReAct结果；写入要求非空、元素类型正确、样本ID唯一和整批配置一致，先在目标同目录临时文件完成全部序列化、`flush/fsync`，再以`os.replace`发布。读取采用Iterator逐行严格解码和对象恢复，拒绝空行、损坏JSON、重复字段、NaN/Infinity、重复样本和混合配置，并报告准确文件与行号。模拟Rollout中途失败时旧文件保持不变且临时文件被清理；新增5项文件测试后ReAct定向10项、服务器隐藏GPU完整230项测试通过。本步未做批量生成或真实模型运行。
- 完成M4.5 ReAct无Gold批量生成核心：新增只含`sample_id/question/documents`的严格输入和同配置批次对象，同一个Generator按固定顺序复用，每题通过`run_react`创建独立BM25、Episode和Trajectory。批次保留有效答案与Invalid Action等预期失败，并从逐样本事实派生有效/错误数、稳定失败码、动态Action/Search、重复Query/文档和Token成本；Summary不包含Gold、问题、Action原文或预测答案。三条Fake样本分别使用1/2/1次生成，验证动态调用、跨题检索隔离和非法JSON保留；新增5项测试，服务器隐藏GPU完整235项测试通过。本步未读取Gold、计算效果指标或调用真实模型。
- 完成M4.5 ReAct严格Gold后连接与批量评价：新增独立`ReActGold`、逐样本指标和批量评价对象，只有完整`ReActBatchGeneration`产生后才能接入Gold；严格核对结果/输入顺序、样本ID集合、Question、Observation与原生成语料内容，并拒绝输入中不存在的Gold Evidence。所有有效与失败轨迹都进入Answer分母；各轮实际检索文档合并后计算Document Recall/Evidence Coverage，最终引用的稳定Evidence ID映射回`(title, sent_id)`后单独计算Evidence EM/P/R/F1。Fake三样本分别覆盖“答案对但未搜索/引用”“搜索、答案、引用全对”“Invalid Action全零”，批量Answer EM/F1为2/3、Retrieval Recall/Coverage为1/3、Evidence F1为1/3。新增5项评价测试后定向10项、服务器隐藏GPU完整240项测试通过；这些只是Fake验收值，不是模型效果结果。
- 完成M4.5 ReAct前10条配置与无GPU预检：固定Debug前10条、Qwen revision、`react_agent_v1`、BM25 Top-5、动态模型Query、最多3次Search、最多4个Action、每步128生成Token、贪心解码和独立输出目录。准备阶段复用已验收的Manifest/Parquet/无Gold Corpus校验，按Split ID而非文件顺序构造输入；预检为全部样本建立BM25索引并渲染0次搜索的初始Prompt，但不调用Retriever。3项临时真实文件集成测试覆盖全样本遍历、第二题损坏和配置错误，服务器隐藏GPU完整243项测试通过。真实10条预检确认每题10篇候选、10个索引和10个初始Prompt，首尾ID与数据/配置哈希固定，`retriever_called/gold_loaded/model_loaded/output_written`均为False，预检前后目标目录不存在。
- 完成M4.5 ReAct统一事务式运行入口的Fake验收：目标目录存在时在Generator工厂调用前拒绝；整批只创建一个Generator，动态Rollout全部结束后才首次读取Gold。预测、Answer/Retrieval/Evidence逐样本指标和可追溯Summary先在同父目录隐藏临时目录中原子写入，预测必须严格回读一致，三份文件成功后才以目录级`os.replace`发布；Summary写入故障会清理全部临时内容。两条Fake样本按Search→Answer/Invalid JSON产生3次生成后才Gold，保留1条有效和1条失败，Answer/Retrieval/Evidence均值0.5、实际1次Search、83 Token；新增3项测试后定向6项、服务器隐藏GPU完整246项测试通过。真实前10条预检复跑仍无模型、Gold、Retriever调用或输出。
- 完成M4.5真实前10条开发诊断与严格审计：物理GPU 0映射为逻辑`cuda:0`，10条中7条有效回答、3条因预算耗尽后仍请求Search而终止；Answer EM/F1为0.20/0.34，平均Search Calls为2.6，总Token为75,262。10次重复Query和70个重复文档位置表明Prompt ReAct并不会自然形成低成本策略；8/10条完整召回Gold Evidence但仅2条EM正确、Citation Evidence EM为0，进一步区分了Retriever覆盖、Reader作答、证据引用和停止决策。严格回读、Gold后重算、文件哈希、运行时GPU与标签隔离检查全部通过，逐轨迹审计已归档；该结果为dirty工作区开发诊断，不用于简历。
- 完成M4.5完整200条配置和无GPU预检：新增`react_debug_200_v1`配置，与前10条配置归一化比较后仅`run_name`、`sample_count=200`和独立`output_dir`不同，模型/revision、Prompt、BM25 Top-5、3次Search预算、4步上限和单步128生成Token均保持一致。服务器隐藏全部GPU后按固定Split顺序遍历200题，候选文档数3～10，完成200个BM25索引和200个无Evidence初始Prompt；首尾ID、配置与数据/语料哈希全部固定，`retriever_called/gold_loaded/model_loaded/output_written`均为False，预检前后目标输出目录均不存在。
- 完成M4.5真实200条开发诊断、严格核验和四Baseline分析：物理GPU 3映射为逻辑`cuda:0`，156/200条有效，39条超预算Search、4条非法JSON、1条未知Evidence；Answer EM/F1为0.285/0.404673，Mean Document Recall/Evidence Coverage为0.935/0.936667，Citation Evidence EM/F1为0.06/0.393833。共518次Search、129次重复Query、1,357个重复文档位置和1,501,050 Token。174条完整覆盖Gold Evidence但仅55条Answer EM正确；44条失败中33条已经完整覆盖。全部预测严格恢复、Gold后独立重算、文件哈希、标签隔离与前10条确定性复现均通过。相对Fixed RAG，ReAct只纠正6条却破坏65条且成本更高；当前Prompt ReAct不在开发集Accuracy-Cost前沿。M4开发诊断链路至此闭合，但运行仍为dirty状态。
- 完成M4阶段提交边界审计与发布：确认43个文件均属于M4实现、测试、配置、报告和状态文档，不包含数据集、模型、Checkpoint或`outputs/`实验产物；私钥/Token模式扫描和暂存区空白检查通过。提交`0097a96`（`feat: complete M4 retrieval baselines`）已推送至GitHub `main`，推送后本地HEAD、`origin/main`和GitHub远端分支一致。
- 完成服务器M4干净Commit对齐与运行验收：使用完整Git bundle导入`984cbf9`，确认服务器旧提交`c94ef55`是其祖先后，只执行带备份分支和stash的fast-forward；未使用`git reset --hard`。备份分支为`backup/pre-m4-align-20260828-c94ef55`，stash对象为`3dcc53d`。对齐后服务器`main`、`origin/main`均为`984cbf9`且工作区干净；`data/raw/`、`data/processed/`、`outputs/`的文件数、大小及五份关键Summary哈希保持不变。隐藏GPU运行246项测试全部通过，并依次完成Direct、Fixed RAG、Fixed 2-Step、ReAct四个完整200条配置预检。
- 完成M2 Retriever干净Commit非覆盖式重跑：新增与原算法配置仅运行名/输出目录不同的`bm25_debug_original_question_clean_v1`，在服务器干净提交`591d420`、隐藏GPU条件下运行固定200条。K=1～5的Document Recall、Evidence Coverage和全Gold覆盖率均与早期运行一致，Top-5为0.8775/0.874167/0.765；47条Miss、全候选Upper Bound 1.0和Oracle标题Query Top-1/3/5成功率0.8725/0.97/0.995均复现。排除耗时后的确定性摘要仍为`525e8e19edc154642acccad254c1c8cf1c97c488f9ff85fe94972ee50b27e9b0`，严格审计通过且旧输出哈希未变。
- 完成Direct干净重跑配置与无GPU预检：新增`direct_debug_200_clean_v1`，与原200条配置归一化比较后只有`run_name`和`output_dir`不同，固定Qwen模型/revision、`direct_qa_v1`、64生成Token、贪心解码和200个样本均未改变。服务器干净提交`673fe94`预检通过，固定首尾ID、两个Train文件、Raw/Split Manifest哈希和配置SHA256均已记录；预检前后新输出目录均不存在。真实GPU生成尚未开始。
- 完成Direct干净Commit非覆盖式重跑与严格审计：按最新GPU规则选择当时空闲显存最大的物理GPU 2，并通过`CUDA_VISIBLE_DEVICES=2`映射为逻辑`cuda:0`；模型加载前仍有约22.5 GiB空闲。200/200条有效、0错误，Answer EM/F1/P/R为0.21/0.268131/0.278714/0.275417，Input/Generated/Total Token为13,507/966/14,473，1条达到生成上限。严格对象回读、Gold重算、Summary派生、配置/数据/代码/Commit/GPU记录、文件哈希和旧输出保护全部通过；新旧预测SHA256完全一致。
- 完成Fixed RAG干净配置、无GPU预检、非覆盖式重跑与严格审计：新增`fixed_rag_debug_200_clean_v1`，归一化后与原配置仅运行名/输出目录不同；服务器干净提交`a56e4b5`的200题BM25预检和真实运行均通过。物理GPU 1映射为逻辑`cuda:0`，200/200条有效、0错误，Answer EM/F1/P/R为0.58/0.655965/0.656480/0.679917，Document Recall/Evidence Coverage为0.8775/0.874167，153条完整覆盖全部Gold Evidence；200次Search，Retrieved/Input/Generated/Total Token为142,552/158,662/1,035/159,697。严格对象回读、原问题Query/一次Search约束、Gold重算、Summary派生、配置/数据/代码/Commit/GPU记录、文件哈希和旧输出保护全部通过；新旧预测与指标文件均逐字一致。
- 完成Fixed 2-Step干净配置、无GPU预检、非覆盖式重跑与严格审计：新增`fixed_2step_debug_200_clean_v1`，归一化后与原配置仅运行名/输出目录不同；服务器干净提交`ee815db`的200题第一次BM25/第二Query Prompt预检和真实运行均通过。物理GPU 1映射为逻辑`cuda:0`，200/200条有效且全部完成第二次Search，Answer EM/F1/P/R为0.635/0.708683/0.717563/0.724417，Document Recall/Evidence Coverage为0.9625/0.96，185条完整覆盖全部Gold Evidence；400次Search、635个重复文档位置，Query/Answer阶段Token分别为204,894/225,230，总Token 430,124。严格对象回读、两阶段Query/Search约束、Gold重算、Summary派生、配置/数据/代码/Commit/GPU记录、跨Baseline配对、文件哈希和旧输出保护全部通过；新旧预测与指标文件均逐字一致。
- 完成ReAct干净配置、无GPU预检、非覆盖式重跑与严格审计：新增`react_debug_200_clean_v1`，归一化后与原配置仅运行名/输出目录不同；服务器干净提交`664a25b`的200题BM25索引/初始Prompt预检和动态Rollout均通过。物理GPU 0映射为逻辑`cuda:0`，156/200条有效，错误为39条`search_budget_exceeded`、4条`invalid_json`和1条`unknown_evidence`；Answer EM/F1为0.285/0.404673，Retrieval Evidence Coverage为0.936667，Citation Evidence EM/F1为0.06/0.393833。共718个Action、518次Search、129次重复Query、1,357个重复文档位置和1,501,050 Token。严格Trajectory/Generation回读、Action/Search上限、Gold重算、Summary派生、行为/错误、配置/数据/代码/Commit/GPU记录、四Baseline配对、文件哈希和旧输出保护全部通过；新旧预测与指标文件均逐字一致。
- 完成M5.1 SFT轨迹与监督样本Schema设计：磁盘只保存带来源的完整合法Trajectory，训练时按每个决策位置确定性展开“Trajectory前缀→下一Action”；输入复用现有Prompt Renderer，目标复用Action Serializer，只对Assistant Action与EOS计算Loss。Gold仅允许离线构造/过滤及最终标签使用，隐藏Gold标题不得直接注入Query；当前200条Debug不进入正式训练，Train/Internal Validation/项目Test边界固定，2K超长样本先过滤而不静默截断。本步只形成设计文档，未创建代码、数据、依赖或Checkpoint。
- 完成M5.2首条真实Train启发式轨迹审计：样本`5ab381b155429969a97a816b`确认不属于Debug/Internal Validation/项目Test；初始Prompt不含隐藏桥接实体`Morehead, Kentucky`或答案`US 60`。使用原问题第一次检索后，Zilpo Road句子暴露Morehead和U.S. Highway 60；第二Query`Morehead Kentucky US 60 Midland Trail`的所有关键信息均可追溯到Question或已见Observation，并把缺失Gold段落排到Top-1。最终Answer引用两个已见Evidence ID，Answer、Retrieval和Citation Evidence指标均为1；Agent只用2/3次搜索即停止，三步Trajectory严格回放通过。本步没有加载Qwen、写SFT数据或产生训练结果。
- 实现Canonical SFT包装Schema：`SFTSource`只允许Train/Internal Validation并固定builder、data revision和prompt version；`CanonicalSFTTrajectory`交叉核对来源/轨迹样本ID，只接受若干`SEARCHED`后以唯一`ANSWERED`结束的规范动作轨迹，并用来源与完整轨迹的规范JSON SHA256生成内容寻址ID。磁盘Payload恢复会拒绝未知字段、未知版本、不允许的Split和被篡改内容；零搜索直接Answer仍合法，避免Schema强迫模型Over-search。本步没有读取Gold、生成批量数据或运行模型。
- 实现Canonical Trajectory到Decision Example的确定性展开：含N个Action的轨迹严格产生N个样本，第N个样本只把前N-1步构造成合法活动Trajectory，杜绝未来Action/Observation泄漏；消息复用`render_agent_messages`，目标复用`serialize_action`，来源与Split继承父轨迹。零搜索Answer生成一个初始状态样本，返回的消息为新派生对象且不会反向修改事实轨迹。本步没有调用Tokenizer、生成Loss Mask、读取Gold或写SFT数据文件。
- 实现真实Chat Template下的SFT Tokenization和Assistant-only Loss Mask：分别渲染带Assistant生成前缀的System/User Token与包含目标Action的完整Token，通过严格前缀差分定位Assistant区域；只让Action和唯一EOS参与Loss，System/User、Assistant起始标记及EOS后的模板换行均置为`-100`。当前固定Qwen模板不含`{% generation %}`，Transformers返回的内置Assistant Mask全0，因此不能直接采用；模板前缀不一致、EOS缺失/重复、BatchEncoding误用和超过2K均明确失败，禁止静默截断。
- 完成首条真实Train Comparison启发式轨迹审计：按项目Train的固定SHA256顺序选择样本`5aba5bfc5542994dbf0198f1`，确认不属于Debug、Internal Validation或项目Test。原问题BM25在Top-1只覆盖Roberta Vinci，在Top-3已同时覆盖Roberta Vinci和Jeļena Ostapenko的职业事实；因此轨迹只执行一次Search便引用两条已见Evidence回答`tennis player`，没有机械执行第二次Search。Answer、Retrieval和Citation Evidence指标全部为1，Canonical回放通过，两个Decision Example经真实Qwen Tokenizer得到318和1,193个总Token，均低于2K。本步没有加载模型权重、使用GPU、写SFT JSONL或产生训练效果指标。
- 完成启发式失败边界扫描：新增只读脚本按项目Train固定SHA256顺序分别审计前100条Bridge和Comparison，使用原问题BM25 Top-5后再连接Gold评价。Comparison中32条证据不完整，Bridge中77条证据已经完整，直接证明题型不能绑定固定搜索次数。两个Comparison不足案例中，来自Question的`John Cameron Mitchell American actor`可把合并Evidence Coverage补到1.0；`James Cameron nationality`受同名实体干扰后仍为0.5，因此后者必须拒绝，不能注入Gold中的职业/国籍修补Query。本步只读原始Train Parquet，没有使用GPU、模型权重或生成训练文件。
- 实现`heuristic_gold_v1`一次Search充分分支：构造器复用规范Action Serializer、现有BM25/Environment/Trajectory和Canonical SFT包装，第一次Query严格等于原Question；检索完成后才把Gold `(title, sent_id)` 映射为已见Evidence ID。全部可见时生成`Search→Answer`；不完整时不生成Answer，返回稳定拒绝原因、活动部分轨迹和缺失Gold坐标。Gold顺序/重复不改变引用与轨迹ID，隐藏Gold变化不改变第一次Search或Observation。
- 实现第二Query候选及来源证明：只对一次原问题Search后缺失的唯一Gold标题寻找完整字面形式，按Question、Observation标题、Observation句子的顺序选择首次可见位置；候选Query严格等于该可见文本切片，并保存source kind、`start/end`、轨迹步骤、文档排名/标题及句子Evidence ID。仅出现部分别名或完全不可见的隐藏标题不做猜测，进入`ungrounded_missing_titles`；本步不调用第二次Retriever。
- 实现第二次Search与两跳Canonical闭环：构造结果始终携带同一SFTSource；恰好一个有来源候选时复用现有Environment真实执行第二次Search，合并全部Observation的Evidence映射并重新做Gold后连接。全部覆盖才生成Answer和Canonical轨迹；无候选、多候选或两次后仍缺证据分别返回稳定拒绝原因。v1搜索预算固定为2，失败的第二次Search仍保留在活动Trajectory中并计入真实成本。
- 实现Canonical SFT统一质量过滤：对构造成功轨迹独立重算Answer EM/F1与Citation Evidence EM/F1，要求Answer和Evidence均精确匹配Gold；首个Search必须等于原问题，后续Query必须可逐字定位到Question或此前Observation且不得重复。每个Decision Example继续复用真实Chat Template生成Assistant-only Labels；超过2K返回结构化`example_too_long`，模板前缀/EOS等协议错误不会被误吞为数据拒绝。真实Bridge样本证明Top-K=5会产生2,993 Token超长样本，而Top-K=3最长1,819 Token并通过；该单例支持v1先采用Top-K=3，但仍需批量统计验证。
- 实现启发式SFT纯批量汇总层：每题显式接收来源、Question、Gold标签和独立候选文档，按固定顺序执行一次Search构造、必要时第二次Search、再执行质量过滤。轻量Outcome区分`accepted/build_rejected/quality_rejected`，保留实际Search Calls、完整Decision Example数和已完成Token长度；批次摘要给出接受率、构造/质量拒绝原因、一次/两次Search接受数，以及已接受样本Token长度的min/mean/P50/P90/max。构造拒绝不伪装成质量失败，模板协议错误也不会被批处理吞掉；本步没有读取真实Train或写JSONL。
- 实现并扩展固定Train前缀只读预检入口：校验Raw/Split Manifest及Parquet大小和SHA256，使用M1固定哈希规则重建85,247条项目Train顺序，排除Debug、Internal Validation和项目Test后读取首N条；固定Qwen2.5-3B-Instruct revision、`react_agent_v1`、Top-K=3和2K上限，只加载真实Tokenizer并调用既有批量汇总。前200条接受143条，其中99条一次Search、44条两次Search，共展开330个Decision Example；31条构造拒绝、26条因超长质量拒绝。运行耗时11.19秒、峰值RSS约2.49GiB，预检前后`outputs/`文件数均为53，没有写轨迹或训练样本。
- 完成固定Train前200条Top-K/长度诊断并冻结SFT v1候选参数：2K下Top-K=2/3/4分别接受145/143/125条，构造拒绝50/31/21条，超长拒绝5/26/54条；K=2明显增加证据不足和两次Search，K=4明显增加上下文长度。Top-K=3放宽到4K后169条可构造轨迹全部通过，一次/两次Search为100/69条，共407个Decision Example，Token P90/max为1,910/3,021。2K几乎不影响一次Search轨迹，却过滤25/69条两次Search轨迹，因此采用Top-K=3与4K以避免训练行为偏置；正式LoRA前仍需GPU显存Smoke Test。
- 实现Canonical SFT轨迹JSONL文件层：同一文件只允许一个Train或Internal Validation Split，并同时拒绝重复`trajectory_id`与重复`sample_id`；写入在目标目录临时文件中完成全部类型、Split、唯一性和序列化检查，`fsync`后才以`os.replace`原子发布，空输入或中途失败不会覆盖旧文件。读取逐行拒绝空行、损坏/非标准JSON、重复字段、被篡改Payload、重复轨迹/样本和Split错配，并携带准确路径与行号。
- 扩展启发式SFT批量结果：新增`HeuristicSFTBatchResult`同时保存已接受`CanonicalSFTTrajectory`与原轻量Summary，并要求轨迹样本ID严格等于accepted Outcome ID且顺序一致；构造/质量拒绝不会进入可落盘轨迹。原`summarize_heuristic_sft_batch`保留兼容接口但统一委托新入口，真实前200条结果仍为169条轨迹、407个Decision Example。SFT v1 Top-K=3与4K提取为共享常量，批量API和预检CLI默认值不再与项目文档漂移。
- 实现受控Train JSONL生成入口：默认命令继续只读；只有显式`--output-path`才进入写入模式，路径必须是仓库`data/processed/`内已有父目录中的`.jsonl`文件。入口在读取真实数据和加载Tokenizer前拒绝已有目标；accepted轨迹先原子写入同目录staging文件，再以Train Split严格回读并核对数量、顺序、内容ID和Summary，最后通过不覆盖目标的硬链接原子发布。并发出现同名目标、回读不一致或其他异常均不发布且清理staging；只读/输出模式省略样本数时分别默认10/200。
- 在服务器生成首个固定Train前200条真实SFT Smoke Test JSONL：Top-K=3、最大长度4K，200条候选中接受169条Canonical Trajectory，可展开407个Decision Example；100条轨迹搜索1次、69条搜索2次。独立审计确认169行、169个唯一轨迹ID和样本ID、全部来源为Train/`heuristic_gold_v1`/固定数据revision/`react_agent_v1`，逐行内容等于Canonical Serializer结果；文件大小1,553,467字节，SHA256为`67dccf269c212bb4f25bddbd9cc98f259f48503cd750229f39dd53660e3f297e`。这是训练前数据验收，不是SFT效果或Checkpoint。
- 实现并生成首个SFT数据Manifest：Manifest模式只接受`data/processed/`内现有JSONL和`data/manifests/`内新JSON路径，要求完整40位生成提交；重新验证Raw/Split Manifest与Parquet、重构固定Train前缀，并要求现有169条轨迹与重构结果逐条相等、每行等于Canonical Serializer且以换行结尾后才无覆盖发布。真实Manifest记录200条候选、169条轨迹、407个Decision Example、31条构造拒绝、Tokenizer-only模型用途、数据生成提交`e56ec8e70d16c9a39295aeef3555ab6ba81609e5`及所有来源/产物哈希；文件SHA256为`cdde1bf579ec1c38e5e91974b4ab556520bdaf5749b01ebf5e9fda7830dc06d4`。
- 实现Canonical JSONL到Token训练样本的惰性加载层：严格Reader一次读取一条轨迹，再按动作顺序展开Decision Example并复用Assistant-only Tokenizer；返回对象直接暴露`input_ids/attention_mask/labels`，同时保存1-based JSONL行号、轨迹ID、样本ID、动作位置和总动作数。加载器不保留完整Trajectory，`to_model_features`返回独立列表供后续Collator使用；Split、最大长度和参数错误严格失败，Tokenization错误补充精确行号/样本/步骤且保留原异常。真实169条轨迹在CPU与固定Qwen Tokenizer下流式产生407项，顺序、唯一性、Loss Mask和Manifest长度统计全部通过。
- 实现不依赖Trainer的SFT动态Padding Collator：固定右侧补齐，只补到当前Batch最大长度；`input_ids`使用Tokenizer的`pad_token_id`，`attention_mask`补0，`labels`补`-100`。固定Qwen Tokenizer实查为`padding_side=right`、`pad_token_id=151643`和`eos_token_id=151645`，PAD与受监督EOS保持严格区分；输入必须是未Padding且三字段等长的模型特征，空Batch、非法Pad ID、错位字段和预Padding样本均提前拒绝。
- 完成真实SFT小Batch连接：新增只读Smoke入口，从可追溯Manifest读取JSONL路径、SHA256、固定Qwen revision和4K上限，随后复用流式加载器与Collator。服务器现有数据前4个Decision Example长度为318/1,037/310/1,571，动态组成`[4, 1571]`张量；右侧Padding数量为1,253/534/1,261/0，逐样本监督Token数26/68/22/11保持不变。运行隐藏全部GPU且未加载模型权重。
- 完成单卡BF16 LoRA 4K一步训练闭环：新增PEFT 0.20.0依赖、版本化Smoke配置和训练入口；配置使用rank 16、alpha 32、dropout 0.05，并显式覆盖Qwen每层Attention的Q/K/V/O与MLP的gate/up/down七类线性层。最长真实3,021 Token样本以无监督右Padding压力补到4,096，在物理GPU 0上完成前向、有限Loss、反向、梯度裁剪和一次AdamW更新；基础权重全部冻结，未保存Checkpoint。
- 完成固定小子集多步LoRA过拟合与Adapter恢复：新增独立梯度累积核心，用8个真实Decision Example的`loss/8`反向形成一次平均梯度更新，人工Toy模型先验算数学行为。真实Qwen在物理GPU 0执行5次Optimizer更新、共40个微批次，固定子集Eval Loss从0.53636924降至0.01111605；LoRA Adapter事务式保存后释放原模型，重新加载基础模型与Adapter得到完全相同Loss，绝对误差0。输出包含逐步JSONL、resolved config、Summary及约114.25 MiB Safetensors Adapter；这是工程过拟合产物，不是正式Checkpoint。
- 将原Train专用启发式SFT入口扩展为Train/Internal Validation通用入口：CLI新增`--split train|validation`；两类数据继续只从HotpotQA官方Train中既定项目Split取样，官方Validation仍完整保留为Project Test。Canonical来源字段、staging回读与Manifest重构均按声明Split严格校验，旧Train API和Manifest字段保持兼容。服务器14项定向测试全部通过。
- 完成正式规模前的双Split只读预检：固定Top-K=3、4K长度下，Train前3,000条候选接受2,483条（82.7667%）、得到5,903个Decision Example；Internal Validation前500条接受411条（82.2%）、得到977个Decision Example。两边接受率、搜索分布和Token长度接近，质量过滤均未因4K超长拒绝；主要构造拒绝原因为无法在Question/已见Observation中找到唯一且有来源的第二Query。本步未写JSONL、Manifest或报告，也未使用GPU。
- 清理仅含 `.gitkeep` 的占位结构：删除 `configs/`、`outputs/`、`reports/` 以及尚未实现的 Agent/Retriever/Training 等源码子目录；保留当前 M1 使用的 `data/`、`scripts/`、`src/budgetrag/datasets/` 和近期测试目录，且不再追踪空目录。
- 修正 `.gitignore` 中过宽的 `datasets/` 规则为根目录限定的 `/datasets/`，避免误忽略未来的 `src/budgetrag/datasets/` Python 模块。
- 修正服务器同步脚本的排除规则，使其只排除仓库根目录的大型数据/输出目录，不再误排除 `src/budgetrag/datasets/`；本地归档内容检查和服务器同步后结构检查均通过。

## 3. 尚未完成事项

- 当前Debug结果不能直接作为官方Test或最终简历指标；
- SFT仍有关系判断、Query漂移、引用不完整及少量协议错误；已如实记录，不要求M5消除所有错误。M6/M7继续优化，M8再做最终统一评估；
- B5 Answer-only、B6 Answer+Evidence和B7 Answer+Evidence-Cost GRPO；
- B0～B7统一held-out评估、Search Cost Sweep、Accuracy-Cost Curve、Reward消融、约20～30条失败分析、最小CLI和最终简历结果；
- B8多预算训练或FullWiki泛化检查只在第一版完成后按价值选择，不属于当前未完成主线。

## 4. 已确定的技术决策

| 项目 | 当前决定 |
| --- | --- |
| 数据集 | 第一版使用 HotpotQA Distractor 完成训练和held-out评估；必须明确每题候选池边界；FullWiki仅为B7稳定后的可选泛化检查 |
| Retriever | 第一版 BM25；Dense/Hybrid 后置 |
| 检索粒度 | Distractor 第一版按 Context 段落检索，Observation 保留编号句子，Agent 按句子引用 Evidence |
| Distractor 检索范围 | 每道题自带的3～10个 Context 组成独立候选池；这是开发环境，不等同于 FullWiki 全局检索 |
| BM25 Tokenizer | Query 与 Document 共用 Unicode 字母/数字提取和 `casefold()`；标点/连字符作为边界，第一版不做停用词、词干或语义扩展 |
| Distractor BM25 | 纯Python单题内存索引，默认 `k1=1.5`、`b=0.75`；正值IDF、TF饱和、长度归一化、Query Token去重、并列按 `doc_id` 排序；若开展FullWiki扩展再换可扩展实现 |
| Retriever指标 | Document Recall@K按唯一Gold标题；Evidence Coverage@K按精确Gold `(title, sent_id)`；同时记录是否覆盖全部Gold，重复项不重复计数 |
| M3初始Top-K | 暂定3：Gold标题定向Query Top-3成功率0.97，优先控制Observation Token；Top-K=5作为更高召回对照，最终值由Agent/Baseline实测决定 |
| 稳定 ID | `doc_id` 使用版本化的标题+原始句子 SHA256 摘要前20位；`evidence_id=<doc_id>:sent:<sent_id>`；固定期望值测试保护兼容性 |
| 防答案泄漏 | Retriever JSONL 只保存 `sample_id` 和 Documents；question、answer、Supporting Facts 继续由评估层从原始数据读取 |
| 主模型 | Qwen2.5-3B-Instruct |
| 动作空间 | 只保留 `search` 和 `answer` |
| 动作格式 | 严格 JSON，使用稳定 Evidence ID |
| Action职责边界 | Parser检查JSON和字段结构；Environment检查预算、Evidence是否真实且已被观察等运行时语义；空Evidence是合法但可被低Reward评价的行为 |
| Parser失败策略 | 预期内模型格式错误返回`ActionParseResult.error`而不让异常逃逸；严格拒绝Markdown包裹、多余字段、重复JSON键和非标准常量，并保留稳定错误码用于轨迹与Invalid Action统计 |
| Episode State | 使用不可变状态快照；Search Budget只限制搜索次数，余额归零后仍允许Answer，继续Search才记为超预算；可信终态中的引用Evidence必须来自本Episode已见集合 |
| Search Observation | BM25嵌套字典逐字段复制成不可变对象；内部保留排名、分数和稳定`doc_id`用于诊断与追踪，Prompt只暴露标题、句子Evidence ID和原文，不携带索引文本或Gold标签 |
| Search状态转移 | 底层`apply_search`只处理已通过Parser和预算检查的合法路径；检索与Observation全部成功后用`dataclasses.replace`创建新State，失败不会部分修改旧State；预期Agent违规由上层Loop转换成终止结果 |
| Answer状态转移 | Answer不消耗Search Budget；空引用合法，重复引用稳定去重，未见Evidence是Environment语义错误；只有验证成功才创建含最终答案与引用的`ANSWERED`终态 |
| 统一Step结果 | `AgentStepResult`保存原始文本、Outcome、可信Action、可选Observation、新State及可选错误；结果对象自身检查字段一致性，模型预期错误转换成终态，已终止State或错误Python类型仍作为程序错误尽早暴露 |
| Trajectory Schema | 使用版本号1和不可变Step序列；初始State加每步`state_after`可重建状态链，Search Observation保留Evidence ID与原文，集合排序后再写JSON；同一轨迹必须产生相同JSON字符串 |
| Trajectory反序列化 | 磁盘Payload视为不可信输入，必须逐层重建领域对象并重新执行约束；拒绝未知字段和未知Schema版本，冗余字段用于一致性校验而不是作为第二份事实来源 |
| Trajectory JSONL | 一行一条版本化轨迹；同目录临时文件写完并`fsync`后使用`os.replace`原子替换；读取使用Iterator并对错误附带文件和行号，不允许空行或宽松JSON |
| Canonical SFT包装 | 复用M3 Trajectory作为唯一行为事实；来源层保存sample ID、Train/Validation Split、builder/data/prompt版本，并生成全量SHA256内容ID；只接受规范Serializer产生且最终ANSWERED的正向轨迹。基础Schema不读取Gold或判断答案质量，后续过滤器负责Answer/Evidence与Query泄漏检查 |
| SFT Decision Example | 完整Canonical Trajectory仍是唯一事实来源；第N个临时样本只含前N-1步的Trajectory前缀，并分别复用推理Prompt Renderer和Action Serializer派生System/User输入及Assistant目标。所有步骤继承父轨迹来源与Split，不把派生Prompt重复落盘 |
| SFT Tokenization/Loss Mask | 对同一Decision Example分别生成Assistant开始前缀和含目标的完整Chat Template Token，以严格前缀差分定位目标；只监督Action及后缀内唯一EOS，其余Labels为`-100`。当前Qwen模板内置Assistant Mask不可用；超过配置上限的样本直接拒绝并统计，不静默截断。SFT v1上限已由2K预检提升为4K |
| `heuristic_gold_v1` | 先用原问题Search；离线Gold后连接判断可见Evidence，充分则立即Answer。证据不足时第二Query的实体/关系必须来自Question或已见Observation；第二次检索补齐Gold后才能Answer。无法构造无泄漏Query、两次后仍不完整、动作/引用/配置长度检查失败均拒绝，不用隐藏Gold修补；v1最多两次Search |
| 启发式构造结果 | 成功和拒绝都保留真实执行的Trajectory。成功结果必须包含同一Canonical SFT Trajectory；原问题检索证据不足时保持活动的一步轨迹，并显式保存`incomplete_evidence_after_original_query`及缺失Gold坐标，供第二Query分支和批量统计复用 |
| 第二Query候选 | v1只接受缺失Gold标题的完整字面形式，并且Query必须逐字等于Question或已见Observation中的可定位字符切片；保存来源类型、字符区间、步骤和可选Evidence ID。完整标题未出现时标记ungrounded，不用别名推断或隐藏Gold补全。来源合法与检索成功分开验收 |
| 第二次Search | 只在恰好一个grounded候选时执行；无候选/多候选不猜测。第二次Search后合并两次Observation，再按完整Gold坐标验收；覆盖完整才Answer，否则以`incomplete_evidence_after_second_query`拒绝并保留两次Search。`heuristic_gold_v1`固定总搜索预算2 |
| SFT质量过滤 | 构造成功不等于允许训练；入库前独立要求Answer EM=1、Citation Evidence EM=1、首Query等于原问题、后续Query有可见来源且不重复，并用固定Qwen Chat Template检查Assistant监督和SFT v1的4K上限。只有预期的超长样本转为结构化拒绝，模板/API协议错误必须让流程失败 |
| SFT v1 Retriever Top-K | 固定Train前200条2K对照中，K=2/3/4的构造拒绝为50/31/21条、超长拒绝为5/26/54条；K=2证据不足且两搜比例过高，K=4长度压力明显。K=3在覆盖、长度和一搜/两搜行为之间更平衡，因此SFT v1固定Top-K=3 |
| SFT批量构造结果 | 批量层只组合已有单条构造器和质量过滤器，不复制规则；结果同时返回按输入顺序排列的已接受Canonical轨迹与同源轻量Summary。构造/质量拒绝只进入Outcome；结果对象强制accepted ID与轨迹ID一一对应。统计兼容接口委托同一构造入口，不执行第二遍BM25或过滤 |
| SFT Train只读预检 | 项目Train顺序由官方Train ID按M1固定SHA256规则重建，并逐Split核对Manifest数量与ID哈希；数据文件先核对大小和SHA256。只加载固定Qwen Tokenizer并打印内存摘要，不写JSONL。前200条K=3/4K接受169条、拒绝31条，最长3,021 Token；当前候选配置需在正式LoRA前通过24GB GPU显存Smoke Test |
| SFT Trajectory JSONL | 一行保存一条完整`CanonicalSFTTrajectory`，不重复落盘派生Decision Example；单文件Split固定，轨迹ID与样本ID均唯一。写入使用同目录临时文件、`fsync`和原子替换，失败保留旧文件；读取重新执行Canonical Schema并检查严格JSON、行号、唯一性和期望Split |
| SFT Train生成入口 | 默认保持只读；显式输出只能位于`data/processed/`且使用`.jsonl`。先构造并验收staging，再以不覆盖硬链接发布最终目标；已有文件、并发同名文件或回读不一致都不会被覆盖/发布。返回来源Manifest哈希、固定模型/Prompt参数、Summary、轨迹数和文件SHA256 |
| 首个SFT Smoke数据 | 固定项目Train顺序前200条候选、Top-K=3、4K，接受169条完整轨迹并可展开407个Decision Example；原始JSONL留在服务器`data/processed/`且受Git忽略，可提交Manifest保存来源、配置、生成提交、统计和文件哈希。该小批数据只用于数据加载与LoRA工程Smoke Test，不代表正式SFT规模或效果 |
| SFT数据Manifest | 不手工抄写不可验证的统计；Manifest入口用声明参数重新构造候选轨迹，要求现有JSONL与重构结果逐条、逐字节协议一致，再以staging回读和硬链接无覆盖发布。Manifest本身纳入Git，训练数据本体继续受Git忽略 |
| SFT流式数据加载 | 训练单元是一项Decision Example而非整条Trajectory；加载顺序固定为JSONL轨迹顺序内的Action顺序。一次只保留当前轨迹及当前Token样本，输出未Padding的Token与Assistant-only Labels，并保留行号/样本/轨迹/步骤元数据。Split和4K上限由调用方显式声明，不静默截断或跳过错误样本 |
| Agent Prompt | 固定英文System消息声明严格Search/Answer JSON协议；User消息由活动Trajectory确定性生成，只含Question、预算、历史Query和真实可见Evidence；不可引用`doc_id`不进入Prompt，句子显式标记`evidence_id=`并要求完整复制；不暴露Gold标签，终止轨迹不再渲染下一步 |
| Qwen生成接口 | 固定Qwen2.5-3B-Instruct revision，BF16单设备离线加载；同一模型实例供多步复用，贪心生成且不修补原始输出；返回输入/生成Token计数，物理卡在进程启动时选择，类内只使用逻辑设备 |
| 多步Agent Runner | 只接受干净初始Trajectory；每步执行Prompt→Generate→M3 Step→Append，Environment终止后不再生成；独立`max_steps`只作为Runner保护性截停并与Environment终止分开记录，Token按每轮完整Prompt与新增输出累计 |
| Direct LLM Baseline | 生成路径只接收Question，固定`direct_qa_v1`要求输出最短答案；不使用Retriever、Context或Gold；只去除输出两端空白并复用HotpotQA答案标准化，不从解释中猜答案；逐样本记录固定配置、原始/规范化预测、Token和可追踪错误 |
| Direct结果JSONL | 一行一条不含Gold的版本化预测；严格重建并交叉检查答案、规范化文本和Token冗余字段，文件内样本ID唯一且配置一致；同目录临时写入、`fsync`后原子替换，失败保留旧文件；读取流式返回并报告准确错误行号 |
| Direct批量评估 | 生成输入只含`sample_id/question`，同一Generator按固定顺序复用；生成后Gold映射必须与结果ID集合完全一致，禁止按不受检验的位置静默错配；空输出按空预测得0分，统一汇总有效/错误数、Answer EM/F1/P/R和Token总量/均值 |
| Direct Debug运行 | 第一版固定读取Split Manifest前N个ID而非Parquet行顺序；真实预测、逐样本指标和汇总分文件保存，Gold文本不复制到三类输出；输出记录Git/Data/Code/Runtime与文件哈希，dirty工作区结果只算开发诊断 |
| Direct失败审计 | 只记录由Question、Prediction、Gold和Supporting Facts直接支持的行为诊断；Direct单独失败不能区分知识缺失与推理失败，需与相同样本Fixed RAG配对；官方指标不因主观别名判断而修改 |
| 实验预检 | 昂贵GPU运行前先完成纯CPU/磁盘检查：验证配置、Manifest关联、原始Parquet大小/哈希、固定样本顺序和数据完整性；预检不创建输出目录、不加载模型，真实运行复用同一准备函数避免两套逻辑漂移 |
| Direct生成上限 | 不对达到`max_new_tokens`的输出做启发式截取或答案修补；以`generated_token_count == config.max_new_tokens`派生`reached_generation_limit`，逐样本指标和批次Summary均记录，达到上限不自动算错误或确定截断，超过上限视为生成接口不一致 |
| Fixed RAG单样本 | Query固定为原问题并只检索一次；生成核心不接收Gold，模型只看Top-K `SearchObservation`；Prompt只显示排名、标题和原句，稳定ID/分数仅存结果Schema；Retrieved Context由同一Qwen Tokenizer关闭特殊Token后计数，是完整输入Token的子集 |
| Fixed 2-Step第二次Query | 第一次固定使用原问题；模型只能从Question和第一次Observation生成严格Search JSON，不能提前Answer且不使用Gold；Prompt v3要求符合BM25分词特点的无引号普通关键词并给出合法JSON正例；重复或非法Query不修复，仍按实际成本/错误单独诊断 |
| Fixed 2-Step合并与成本 | 两次Observation原样保留；最终上下文按搜索顺序用`doc_id`去重，不混排不同Query的BM25分数；统计实际Retriever调用，以及Query生成和Answer生成的全部输入/输出Token，重复读取第一次Context也计入成本 |
| Fixed 2-Step结果恢复 | 不可信Payload必须精确匹配schema并重建领域对象；合并Context由两次Observation重算，Search Calls、文档诊断和Token汇总只作可核验冗余值，规范Payload不一致即拒绝 |
| Fixed 2-Step结果JSONL | 一行一条不含Gold的版本化结果；写入检查ID唯一与配置一致并使用同目录临时文件、`fsync`、原子替换，读取逐行严格恢复并报告文件与行号 |
| Fixed 2-Step批量生成 | 输入只含`sample_id/question/documents`；每题独立建立BM25并复用同一Generator，按固定顺序调用单样本核心；预测侧只汇总实际搜索、错误、重复行为、文档和分阶段Token，不读取Gold或计算正确率 |
| Fixed 2-Step批量评价 | 整批预测完成后才按严格样本ID连接Gold；错误样本不从分母剔除，空预测Answer得0分，但按实际已发生的一次或两次检索计算累计Document Recall/Evidence Coverage；同时核对输入顺序、Question和Observation语料一致性 |
| Fixed 2-Step Debug预检 | 前10条配置固定两阶段Prompt/Token上限和两次搜索协议；CPU预检按Split顺序遍历全部样本的Manifest、语料、第一次BM25与Query Prompt，不加载模型、不读Gold、不创建输出；第二次搜索必须等待真实模型产生合法Query |
| Fixed 2-Step实验输出 | 全部预测后才接Gold；预测、逐样本指标和Summary先写同父目录隐藏临时目录，预测严格回读一致且三文件全部成功后才发布最终目录；已有目标不覆盖，任何中途失败不留下伪完整实验目录 |
| ReAct v1公平配置 | BM25 Top-5、最多3次Search、最多4个Action、每步最多128个生成Token；`max_steps`必须至少比Search预算多一步，保证最极端合法轨迹仍能Answer；固定Qwen模型/revision和`react_agent_v1` Prompt版本 |
| ReAct执行复用 | 单样本入口只创建Episode、BM25和Trajectory，动态Search/Answer完全复用M3/M4.1 Parser、Environment、Prompt与Runner；成本和失败从真实轨迹派生，不按配置预填 |
| ReAct结果Payload | 保存完整Trajectory与每步Token原始事实，并附加答案、终止、Search/重复行为和总Token等可重算字段；Generation文本必须与Trajectory Step一致；预测侧不得含Gold或Supporting Facts |
| ReAct结果恢复 | 磁盘或网络Payload一律视为不可信输入；先严格恢复Trajectory和逐步Generation，再构造Loop/Result，并用规范Payload全量回比验证所有派生字段；Evidence ID还必须与所属文档和句子位置一致 |
| ReAct结果JSONL | 一行一条不含Gold的完整动态轨迹；写入检查非空、类型、ID唯一与配置一致，使用同目录临时文件、`fsync`和原子替换；读取逐行严格恢复并报告文件与行号，拒绝重复JSON键和非标准常量 |
| ReAct批量生成 | 输入只含`sample_id/question/documents`；整批复用同一Generator，每题调用`run_react`创建独立BM25与状态；成功和预期模型失败全部保留，预测侧只汇总动态Action/Search、错误、重复行为、文档和Token，不接触Gold |
| ReAct批量评价 | 完整无Gold生成后才连接Gold；严格核对ID/顺序/Question/语料和Gold Evidence归属，失败轨迹不移出分母；Answer、实际检索覆盖和最终引用Evidence分别评价，Summary只保存指标值而不复制Gold内容 |
| ReAct Debug预检 | 前10条固定Top-K、动态预算、Prompt和生成上限；CPU预检遍历全部无Gold输入并构造BM25索引与初始Prompt，但不替Agent执行搜索，不读Gold、不加载模型、不创建输出 |
| ReAct实验输出 | 最后一条动态Rollout结束后才接Gold；预测、三层逐样本指标和Summary先写同父目录隐藏临时目录，预测严格回读且全部成功后才发布最终目录；已有目标不覆盖，故障不留下伪完整实验 |
| Fixed RAG结果JSONL | 一行一条不含Gold的完整检索/预测结果；严格重建嵌套Observation并核对Question/Query、rank、Evidence ID、答案和Token，文件内ID唯一且配置一致；同目录临时写入并原子替换，损坏行报告准确位置 |
| SFT | 主线使用BF16 LoRA；单卡4K一步训练峰值分配显存约14.6 GiB已通过，4-bit QLoRA仅在后续实测OOM时降级 |
| SFT LoRA v1候选 | PEFT 0.20.0；Qwen Attention与MLP七类线性层；rank 16、alpha 32、dropout 0.05、无bias；Micro Batch 1、Gradient Accumulation 8、BF16、SDPA和Gradient Checkpointing。一步4K压力与固定小子集5步过拟合均通过，正式配置仍需Internal Validation确认 |
| SFT梯度累积 | 每项微批次Loss先除以8再反向，累积8项后才裁剪梯度并执行一次Optimizer更新；Toy模型解析测试和真实8项×5步运行均通过 |
| 工程Adapter边界 | `outputs/training/sft_lora_overfit_v1/`只用于固定8项过拟合、保存和恢复验收；Git状态为dirty且没有Internal Validation，不能视为正式SFT Checkpoint或简历结果 |
| 第一版完成线 | B0～B7：Direct、Fixed RAG、Fixed 2-Step、ReAct、SFT、Answer-only、Answer+Evidence、Answer+Evidence-Cost；随后完成统一held-out评估与第一版交付 |
| RL | B5先用Answer-only验证闭环；B6和B7尽量从同一个SFT Checkpoint分别训练，依次比较Answer、Evidence与Search Cost；B8为条件性扩展 |
| 基础 Reward | Answer + Evidence - Search Cost - Invalid Action |
| 上下文长度 | Agent/Baseline开发从2K起步；SFT v1根据固定Train前200条诊断采用4K，超过上限过滤而不截断；正式LoRA前做24GB GPU显存Smoke Test |
| 初始搜索配置 | Top-K 3～5，Max Search Calls 3～4；最终值由实验决定 |
| GPU 使用策略 | 运行前检查空闲显存、利用率和已有进程；在可容纳任务并留有安全余量的卡中优先选择空闲显存最大者，接近时选利用率较低者；允许剩余显存充足时共享，但不终止或抢占他人任务；用`CUDA_VISIBLE_DEVICES`记录物理/逻辑映射；GRPO可从Policy/rollout双卡分工起步 |
| 核心展示 | B0～B7主表、Search Cost Sweep、Accuracy-Cost Curve、Reward Ablation、约20～30条代表性Failure Analysis；B8 Budget Sweep为可选扩展 |
| 项目定位 | 研究型工程复现与扩展，不声称首次提出成本感知搜索 |
| 协作方式 | 学习与交付并重；核心或高学习价值任务让用户参与编写，机械或低学习价值任务由 Codex 直接完成，完成后统一讲解和测试 |
| 代码注释 | 项目自写代码默认使用中文注释/Docstring；不做无意义逐行翻译，但关键函数、数据结构、流程、设计原因和易错边界应尽量讲清，便于后续快速复习；逻辑修改时同步维护注释 |
| 服务器同步 | 已默认授权；需要远程运行或验证时由 Codex 检查路径和 Git 状态后直接同步并报告 |
| GitHub 同步 | 仅在阶段性节点由 Codex 提醒；必须等待用户明确同意后才能提交发布并 push |
| 大文件传输 | 下载前评估服务器速度；明显较慢时提供固定链接、清单、校验和目标目录，由用户本地下载并手动上传 |
| 数据划分 | SHA256 命名空间排序；200 Debug、85,247 Train、5,000内部 Validation、7,405官方 Validation 作为项目 Test；四组互斥且固定 |
| Answer 指标 | 对齐 HotpotQA 官方评测脚本；统一标准化后计算 Exact Match 与 Token-level Precision/Recall/F1，并保留 `yes/no/noanswer` 特殊规则 |
| Evidence 指标 | 证据表示为精确 `(title, sent_id)` 集合；按 HotpotQA 官方集合规则计算 EM/Precision/Recall/F1，重复引用先去重 |

## 5. 当前环境和资源

- 当前工作区：`D:\Codex\BudgetRAG-RL`；
- 当前交互环境：Windows PowerShell；
- GitHub：`git@github.com:FLY-GAO/BudgetRAG-RL.git`；2026-08-30已发布完整M5训练与行为验收版本，代码发布锚点为`8b2fda5`，含源码、配置、测试及阶段文档；数据、模型权重和运行输出仍不纳入Git；
- 目标服务器：`node01`，项目路径 `/home/GaoLF/projects/budgetrag-rl`，Ubuntu 22.04.5 LTS；
- 本轮服务器仍采用文件同步，Git HEAD/追踪分支没有跟随本地新增的两个SFT提交；Summary的`source_git_commit`引用本地训练代码快照，不代表服务器当时工作树干净。恢复代码通过`finalizer_code_sha256`与本地实际文件反向核对；服务器无关改动（如`scripts/check_environment.py`）不在本轮定向同步范围内。
- 服务器 GPU：可见4张NVIDIA GeForce RTX 4090（每张24564 MiB），驱动595.71.05；不设最多两张或必须完全空闲的限制。每次运行前检查空闲显存、利用率和已有进程，在满足任务峰值与安全余量的卡中优先选择空闲显存最大者；允许显存充足时共享使用，但不得终止、抢占或干预他人任务；
- 服务器 CPU/内存/磁盘：双路 AMD EPYC 7763，共 256 逻辑 CPU；内存 503 GiB；项目所在文件系统约 5.8 TiB，总可用约 2.0 TiB（检查时）；
- 服务器 Python/Conda：已创建 `/home/GaoLF/.conda/envs/budgetrag-rl`，其中 Python 3.11.15、pip 26.1.2、`torch 2.11.0+cu128`、`numpy 2.4.6`、`transformers 5.14.1`、`tokenizers 0.22.2`、`safetensors 0.8.0`、`accelerate 1.14.0`、`peft 0.20.0`、`huggingface-hub 1.28.0`、`datasets 5.0.1` 和 `pyarrow 25.0.1`。非登录 Shell 仍可能解析到系统 Python，执行项目命令前必须显式激活环境或使用 `conda run -n budgetrag-rl`；
- 服务器工具：Git 2.34.1、`tmux` 和 `screen` 可用；未发现 Slurm 命令；
- 服务器网络：GitHub HTTPS 能返回状态，但完整请求在 10 秒检查窗口内超时；服务器直连 GitHub 的 SSH fetch 未正常返回，当前可通过本地 Git bundle 完成安全同步；
- 本机可见 GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 582.05；不作为正式训练资源；
- GPU 选择方式：卡号不固定，通过 `nvidia-smi` 动态选择并用 `CUDA_VISIBLE_DEVICES` 显式映射；不得抢占已有任务，多卡运行需记录物理/逻辑卡号与实际 GPU 数量；
- 本地 Windows 工作站的 Conda 24.5.0 可用，但本地没有名为本项目的 Conda 环境；当前 PowerShell 中 `python`/`py` 命令不可直接使用，正式验证继续在服务器环境运行；
- `remote-ssh-servers/` 中的远程 SSH 辅助脚本已验证可用于状态检查、环境检查和项目同步；
- 数据目录忽略规则已调整：未来 `data/manifests/` 中的真实 Manifest 可追踪，原始数据、处理数据和运行输出仍被忽略；空目录不再用 `.gitkeep` 纳入 Git；
- 模型缓存：`/home/GaoLF/.cache/huggingface/hub`；Qwen2.5-3B-Instruct 固定 revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 已完整缓存，快照约 5.8 GiB；

## 6. 当前阻塞项

M2 Retriever与M4四个Baseline的干净重跑、严格审计均已完成，当前没有代码、配置、数据或GPU阻塞。后续共享GPU运行仍存在显存竞争和性能波动风险：启动前必须按最新规则重新检查，若空闲显存不足、余量过小或发生OOM/异常波动，应改选其他卡或等待，不得终止、抢占或干预他人任务。

## 7. 下一项最小任务

**新会话开始M6：设计并验收Answer-only GRPO的最小Reward与rollout接口。**

先完整阅读本节、PROJECT的M6门槛及M5阶段报告，再检查现有训练/生成代码。向用户讲清SFT“模仿动作”与GRPO“比较同题多条轨迹奖励”的区别；明确使用已有Answer EM/F1中的哪一种标量、失败轨迹如何计分、Group Size=4时相对优势如何处理零方差。先用可手算例子及少量真实Train问题验收，再接训练更新。不得默认为当前贪心`QwenGenerator`已支持GRPO采样；需要明确实现采样/策略概率等差异。Test保持隔离，Evidence和Cost奖励留给M7。

## 8. 接下来三到五项任务

1. 确定Answer-only标量Reward、失败计分和组内相对优势，完成手算测试；
2. 从正式SFT Adapter构建同题多轨迹采样rollout，保存Action/Observation、概率相关信息及Reward；
3. 完成最小GRPO优化步骤，验证Loss有限、梯度与参数确实更新、无持续NaN/OOM；
4. 固定约200～500个Train Prompts进行小规模B5实验，并在Internal Validation比较SFT与B5行为；
5. M6阶段验收与总结后，再在新会话进入M7 Evidence/Cost复合奖励。

## 9. 最近一次测试或实验结果

- M5自由生成验收完成：固定Internal Validation前500题，Top-K=3/搜索预算3/最多4动作/贪心256 Token/seed42。SFT相较ReAct的Answer EM为0.682/0.388、F1为0.759558/0.479834、Evidence F1为0.741959/0.408832、环境动作合法率99.7598%/95.8211%、正常Answer497/429、平均搜索1.498/2.398。实际Search749/1199，Total Token1,284,541/2,319,547；Generated Token59,823/50,126（SFT生成更多，不能说全部Token下降）。此为验证前缀阶段结果，不是Test或成本奖励效果。
- 未筛掉Builder拒绝的89题：SFT在可构造411题和拒绝89题上Answer F1分别为0.816656/0.495880，ReAct为0.520152/0.293649。两边完整500题逐样本指标、汇总和输出哈希复核通过，训练/评价ID交集0。20条SFT定向失败/不足案例已核查；不是随机错误率统计，也不替代M8最终Failure Analysis。
- 本轮6项新增关键测试后服务器隐藏GPU完整回归335/335、`pip check`通过；10题单卡与三卡分片预测逐条相同。500题四个进程的源码快照SHA256相同：`304879fb7f24fd964a9f81d932799e0a2260dda42fe622391cada1a85d7ab59b`。SFT合并Summary SHA256=`47575a79de287a0debb8802ebafa21086d5b1fefd36295a83a3c683feacc7637`，ReAct Summary SHA256=`c132bc6f697993d135613721cd114df4d59e1cc25285164d71db4e4eb45ff15a`；本地取回49个结果文件哈希通过。运行时源码为dirty且尚未推GitHub，精确快照已归档；后续发布不改变实验当时的来源记录。
- 首轮正式SFT完成并审计：Train/Validation JSONL分别为2,483/411条轨迹（5,903/977个决策样本），SHA256为`3a7a895ee8e050c0c3a7327c9a8e65dc8ef92c601a71f33299dfe5c806437bd7` / `49422cd3717a02b00c7a6e886c3121671d1c3cd42e5a2276c3d9d8b3de61f943`。训练代码快照`1481fcd7f5610afe1d7d991bbc3dfdc0f7357aca`，3卡DDP（物理0/1/3）、Micro Batch 1、Gradient Accumulation 8、全局有效Batch 24、seed 42、LoRA rank16/alpha32/dropout0.05、学习率2e-4配合3% warmup与cosine。1 Epoch/246更新，Trainer总Train Loss 0.0439759035，训练流程含前后验证耗时931.0468秒。Validation Loss 0.3703860939→0.0307862330，下降91.6881%；此数字是启发式轨迹Gold前缀上的监督Loss变化，不是问答准确率提升。
- 重载故障已定位并修正，未重跑训练：初版独立检查遗漏BF16 autocast；随后单卡逐样本Loss平均又与Trainer的跨卡监督Token归一化不一致。恢复原三卡Trainer评价方式且保持FP32 LoRA后，全977项重载Loss为0.03078623302280903，与训练日志完全一致，绝对误差0，严格门槛保持1e-6。保存978条跨卡Batch贡献（977条真实样本+1条显式标记的对齐重复），独立重算与文件哈希审计通过；不得将该贡献字段误读为各样本独立平均Loss。
- 正式产物已从staging发布到`outputs/training/sft_lora_train_v1/`：Adapter权重119,801,528字节，SHA256 `8ec8d8494c89a55a6bff7ff900553e4e22585f4ca85b8f87e17e2cd339e6824f`；10个结果文件哈希通过独立核验，staging不存在，三张任务GPU恢复空闲。训练期各卡峰值显存因初版归档失败未持久化，无法恢复，Summary如实标记缺失；重载评估显存不是训练峰值，不能替代。恢复代码以Summary中的`finalizer_code_sha256`追溯。
- 训练恢复验收时定向测试6/6、服务器隐藏GPU完整回归329/329、`pip check`通过；覆盖配置边界、样本副本、严格Loss容差、autocast以及重载Trainer评价口径。当时本地有两个未推送训练快照，恢复修复和文档尚待提交；当前发布状态见本文件开头的版本交接。
- 双Split入口在服务器隐藏GPU条件下通过14/14项定向测试和完整回归323/323，`pip check`无损坏依赖；新增测试确认Internal Validation固定前缀、`SFTSource.split=validation`、Validation JSONL严格回读和Manifest的`project_validation_prefix`来源。真实只读预检中，Train 3,000条接受2,483条、拒绝517条，接受轨迹含1次/2次Search各1,546/937条，共5,903个Decision Example；Token min/mean/P50/P90/max为296/958.0112/966/1,879/4,074。Internal Validation 500条接受411条、拒绝89条，1次/2次Search各256/155条，共977个Decision Example；Token min/mean/P50/P90/max为296/951.5107/962/1,813/3,511。两边质量拒绝均为0；本步未写训练数据、Manifest或报告，未使用GPU。
- 固定8项真实Decision Example多步LoRA过拟合在物理GPU 0完成：序列长度310～2,826，监督Token 11～97；5次Optimizer更新各累积8个微批次，共40次前向/反向。Mean Train Loss依次为0.53636924、0.24252210、0.06687077、0.03323204、0.02722838；固定子集Eval Loss由0.53636924降至0.01111605。保存约119,801,528字节的`adapter_model.safetensors`后释放模型，再加载基础模型+Adapter得到0.01111605，恢复绝对误差0，输出`lora_overfit_training=PASS`和`adapter_reload=PASS`。峰值allocated/reserved显存12.222/14.896 GiB；5行日志、配置、Summary、Adapter文件哈希和无staging残留独立审计通过，GPU 0运行后恢复空闲。Summary明确记录Git提交`cd712ea`且`dirty=true`，结果不是正式Checkpoint或泛化指标。
- 梯度累积核心新增3项定向测试：Toy模型用Loss 4/16验证平均Loss 10、平均梯度-6和一次SGD更新到0.6；固定Loss评价会恢复模型原训练模式；空批次和无监督批次严格失败。服务器隐藏GPU定向`3/3`、完整回归`321/321`通过。
- 单卡BF16 LoRA 4K一步Smoke在运行前重新检查四卡，物理GPU 0/1/3均空闲约24,079 MiB，GPU 2有他人任务，最终选择物理GPU 0并映射为逻辑`cuda:0`。最长真实样本3,021 Token、69个监督Token，以无监督Padding压力补到4,096；Qwen 3,115,872,256总参数中29,933,568个LoRA参数可训练，占0.960680%。Loss为0.46410868，梯度裁剪前范数5.04788542，252个参数张量有非零梯度，AdamW确认修改`layers.0.self_attn.q_proj.lora_B`。峰值allocated/reserved显存14.595/15.768 GiB，初始空闲23.133 GiB；输出`lora_sft_smoke_test=PASS`。Editable项目元数据更新后服务器隐藏GPU完整回归`318/318`和`pip check`均通过，运行结束GPU 0显存恢复为空闲状态。这是一步训练工程验收，不是SFT效果，未保存Checkpoint。
- PEFT依赖与LoRA无GPU预检通过：PyPI/官方文档核对当前PEFT为0.20.0，服务器dry-run确认不会改变现有PyTorch/Transformers/Accelerate；安装后`pip check`无损坏依赖。配置/数据Manifest/JSONL SHA256、固定模型revision、真实Qwen Tokenizer、最长样本、4K压力Padding和LoRA参数均通过，输出`lora_sft_preflight=PASS`；预检未加载模型或使用GPU。
- 真实SFT Batch Smoke Test在服务器隐藏全部GPU并开启Hugging Face离线模式完成：数据JSONL SHA256与Manifest一致，固定`Qwen2Tokenizer`从前两条Canonical轨迹依次展开4个Decision Example，样本/步骤为两个`1/2`。原长度318/1,037/310/1,571动态补为`[4, 1571]`，右侧Padding 1,253/534/1,261/0；监督Token数26/68/22/11及所有原始Token前缀保持不变，输出`sft_real_batch_smoke_test=PASS`。脚本编译通过，服务器完整回归`318/318`通过，`pip check`无损坏依赖；没有加载模型权重、使用GPU、写输出或产生训练指标。
- SFT动态Padding Collator新增4项定向测试：两个长度3/5的Fake样本组成`[2, 5]`张量，短样本只在右侧补Qwen PAD/0/`-100`，原Token位置和逐样本监督Token数保持不变；空Batch、非法Pad ID、字段错位和已Padding输入均严格失败。服务器隐藏GPU定向`4/4`、完整回归`318/318`通过，`pip check`无损坏依赖。固定revision真实Tokenizer只读确认`padding_side=right`、`pad_token_id=151643`、`eos_token_id=151645`；本步未读取真实SFT JSONL、加载模型权重、使用GPU或产生训练指标。
- SFT流式加载层新增4项定向测试：两条轨迹按“文件行→动作位置”稳定展开为4项；迭代器创建时不调用Tokenizer，首次`next()`才处理一项；Assistant-only Labels与模型字段正确且返回副本不污染事实对象；Split错接、非法参数和超长样本精确失败。服务器隐藏GPU全量回归`314/314`通过，`pip check`无损坏依赖。真实Qwen Tokenizer在5.46秒、峰值875,128KiB下把169条轨迹流式展开为407项，步骤1/2/3分别为169/169/69项；Token长度min/mean/max为300/974.1007/3,021，与Manifest完全一致，监督Token长度min/mean/max为10/49.6241/182。全部Example ID唯一，行/步骤连续，Mask与Labels不变量通过；没有加载模型权重、使用GPU、写输出或产生训练效果。
- SFT Manifest入口新增4项定向测试：只有重构轨迹逐条等于现有JSONL时才发布Manifest；候选前缀不一致不留产物；已有Manifest在数据/Tokenizer工作前拒绝覆盖；数据/Manifest路径和完整Git SHA边界严格检查。服务器隐藏GPU全量回归`310/310`通过，`pip check`无损坏依赖，CLI新参数检查通过。真实Manifest生成重新处理200条候选并再次得到169条轨迹/407个Decision Example，耗时11.28秒、峰值RSS 2,264,036KiB；独立审计核对JSONL、Raw/Split Manifest哈希、统计、完整生成提交和末尾换行，Manifest为2,329字节，SHA256为`cdde1bf579ec1c38e5e91974b4ab556520bdaf5749b01ebf5e9fda7830dc06d4`，无staging残留。该结果是数据追溯验收，不是模型效果。
- 服务器在提交`e56ec8e`上隐藏GPU运行受控生成入口，使用固定Train前200条候选、Top-K=3和4K产生`data/processed/sft/heuristic_gold_v1/train_first200_top3_4k.jsonl`。200条中接受169条，构造拒绝31条、质量拒绝0条；100条为一次Search、69条为两次Search，分别展开2或3个动作监督，共407个Decision Example，Token最大3,021。生成耗时12.05秒、峰值RSS 2,314,376KiB。独立读取流程再次验证169行、Train Split、169个唯一轨迹/样本ID、固定builder/data revision/prompt version、Canonical逐行一致性和搜索分布；文件大小1,553,467字节，SHA256为`67dccf269c212bb4f25bddbd9cc98f259f48503cd750229f39dd53660e3f297e`，目录无staging残留，服务器`git status --short`为空。该结果仅证明数据生产链路通过，不是模型训练效果。
- 受控Train JSONL入口新增4项定向测试并与原4项预检测试合计8项：两条临时真实Parquet输入成功构造、staging严格回读并发布两个Canonical对象，文件SHA256与返回值一致；已有目标在数据/Tokenizer工作前失败且旧内容不变；模拟staging回读不一致后最终目标不存在且无临时残留；`data/processed/`外路径在任何数据工作前被拒绝。服务器隐藏GPU全量回归`306/306`通过，`pip check`无损坏依赖，CLI帮助检查通过；测试只写自动清理的临时目录，尚未生成服务器真实SFT文件。
- 启发式批量结果新增2项定向测试并调整1项质量拒绝测试：混合输入只返回两个accepted Canonical轨迹且保持原顺序，第三条构造拒绝只存在于Summary；手工制造轨迹/Summary ID错配会立即失败；质量超长时轨迹元组为空。批量和预检共10项定向测试通过，服务器隐藏GPU全量回归`302/302`通过，`pip check`无损坏依赖。随后省略Top-K/长度CLI参数运行真实前200条，代码默认值正确为3/4096，结果仍为169条accepted、407个Decision Example和最长3,021 Token；未写JSONL或使用GPU。
- Canonical SFT JSONL新增6项定向测试：同Split多轨迹稳定逐字往返；迭代中断和空输入均保留旧文件并清理临时文件；写入与读取都拒绝重复轨迹ID、同样本不同轨迹和混合Split；`expected_split`可阻止Train/Validation路径错接；空行、损坏JSON、重复字段、NaN和内容ID篡改均报告准确行号。服务器隐藏GPU全量回归`300/300`通过，`pip check`无损坏依赖；测试只使用自动清理的临时文件，没有生成真实训练数据。
- 固定Train前200条Top-K/长度诊断全部只读完成：2K下K=2/3/4分别接受145/143/125条，构造拒绝50/31/21条，超长拒绝5/26/54条；已接受轨迹中的两次Search分别为74/44/8条，显示K越小越容易因首轮证据不足而被迫二搜，K越大则更容易超长。K=3在4K下169条可构造轨迹全部通过，一次/两次Search为100/69条，407个Decision Example的Token min/mean/P50/P90/max为300/974.1007/945/1,910/3,021。与2K相比，4K恢复1条一次Search和25条两次Search轨迹，避免过滤偏向简单行为；准确4096上限与8192诊断结果一致。所有运行隐藏GPU，前后输出文件数均为53，没有写JSONL或产生训练结果。
- 固定Train前200条只读预检在服务器CPU环境使用真实`Qwen2Tokenizer`完成：143/200接受，接受率0.715；其中99条一次Search、44条两次Search，严格展开为`99×2+44×3=330`个Decision Example。31条构造拒绝包括23条`no_grounded_second_query`、7条`incomplete_evidence_after_second_query`和1条`multiple_grounded_second_queries`；26条因`example_too_long`质量拒绝。已接受样本Token长度min/mean/P50/P90/max为300/868.8576/881/1616/2017；该分布不包含超长拒绝，不能据此证明2K足够。运行耗时11.19秒、峰值RSS 2,612,548KiB，前后输出文件数均为53，`read_only_preflight=PASS`。未加载模型权重、使用GPU、写JSONL或产生训练效果指标。
- 固定Train前10条只读预检在服务器CPU环境使用真实`Qwen2Tokenizer`重复得到相同结果：7/10接受（5条一次Search、2条两次Search），2条构造拒绝（`incomplete_evidence_after_second_query`与`no_grounded_second_query`各1条），1条因`example_too_long`质量拒绝；16个已接受Decision Example长度min/mean/P50/P90/max为310/886.5625/875/1584/2017。首尾ID为`5aba5bfc5542994dbf0198f1`和`5abfaf865542990832d3a19e`，预检前后输出文件数均为53。新增4项入口/完整性测试，服务器隐藏GPU全量回归`294/294`通过，`pip check`无损坏依赖。这只是10条工程预检，不代表完整Train接受率、SFT效果或最终参数。
- 启发式SFT批量汇总新增4项定向测试：混合批次同时覆盖一次Search接受、两次Search接受和无来源构造拒绝，摘要得到2/3接受、1次与2次Search各1条、5个Decision Example；超长样本被单独计为质量拒绝且不污染已接受Token分布；Tokenizer模板协议错误继续抛出；空批次、重复ID和非法Top-K均前置失败。服务器隐藏GPU完整回归`290/290`通过，`pip check`无损坏依赖。本步只使用人工文档和Fake Tokenizer，没有产生真实Train接受率或训练数据。
- Canonical质量过滤新增7项定向测试：合法两跳轨迹通过；Answer/Evidence不匹配、首Query非原问题、后续Query无来源或重复、样本超长均返回稳定拒绝原因；Chat Template前缀错误仍直接抛出而不会被伪装成脏数据。与Tokenization合计12项定向测试通过，服务器隐藏GPU完整回归`286/286`通过，`pip check`无损坏依赖。
- 固定revision真实`Qwen2Tokenizer`连接检查使用Train Bridge样本`5ab381b155429969a97a816b`：Top-K=5时前两个Decision Example为326和1,713 Token，第三个达到2,993 Token并以`example_too_long`拒绝；Answer/Evidence仍均为1且第二Query定位到第一步Observation。改为Top-K=3后，三个Decision Example总长为326、1,103和1,819，全部低于2K并通过统一质量过滤。该结果没有加载模型权重或使用GPU，只是单例工程检查，不代表批量接受率或训练效果。
- 第二次Search新增5项定向测试：唯一grounded候选补齐证据后形成`SEARCHED→SEARCHED→ANSWERED`；两次后仍缺证据保留2次Search并拒绝；无候选和多候选均不执行第二次检索；阶段间Gold错配及非2次预算被拒绝。构造器共15项定向测试通过，服务器隐藏GPU完整回归`279/279`通过，`pip check`无损坏依赖。
- 真实Train两类结局通过：Bridge样本`5ab381b155429969a97a816b`依次使用原问题与`Morehead, Kentucky`，2次Search后回答`US 60`，Canonical严格往返且展开3个Decision Example；Comparison样本`5ab298f6554299194fa9342a`使用原问题与`James Cameron`后仍缺`(James Cameron, 0)`，以`incomplete_evidence_after_second_query`拒绝，保留2次Search、剩余预算0且不生成Answer。输出`real_second_search_builder=PASS`，没有使用GPU或写训练数据。
- 第二Query候选新增5项定向测试：Question完整实体产生精确span；Bridge实体可从已见Observation句子产生并追溯Evidence ID；完全隐藏标题进入ungrounded；部分别名不会被误当完整标题；已接受结果不能再次派生候选。`heuristic_builder`共10项定向测试通过，服务器隐藏GPU完整回归`274/274`通过，`pip check`无损坏依赖。
- 真实Train边界样本验证通过：Comparison样本`5ab298f6554299194fa9342a`从Question字符切片得到`James Cameron`；Bridge样本`5ab381b155429969a97a816b`从Zilpo Road的已见句子得到`Morehead, Kentucky`，来源为step 1、Evidence ID `hpqa:v1:baac9e4ecdf00d147272:sent:1`。两者span均严格往返，输出`real_second_query_candidate_derivation=PASS`；本步没有执行第二次BM25、使用GPU或写训练数据。
- `heuristic_gold_v1`一次Search分支新增5项定向测试：证据充分时构造`SEARCHED→ANSWERED`并包装Canonical轨迹；只引用可见Gold句子；Gold乱序/重复得到稳定引用；Top-K不足时返回活动部分轨迹、缺失坐标和稳定拒绝原因；替换隐藏Gold不会改变第一次Search/Observation；错误builder和非法Gold坐标被拒绝。服务器隐藏GPU运行完整回归`269/269`通过，`pip check`无损坏依赖。
- 真实Train Comparison样本`5aba5bfc5542994dbf0198f1`通过新构造器：第一次Query严格等于原问题，执行`SEARCHED→ANSWERED`，Search Calls为1、剩余v1预算1，答案`tennis player`引用2条已见Evidence；Canonical Payload严格往返一致并展开2个Decision Example，第一个Search目标不含Gold Answer，输出`one_search_real_sample_builder=PASS`。本步没有使用GPU、加载模型权重、写SFT JSONL或产生训练效果指标。
- 新增只读`scripts/audit_heuristic_boundaries.py`并在服务器Conda环境隐藏GPU运行：重建85,247条项目Train固定顺序，审计前100条Bridge与前100条Comparison；Comparison原问题Top-5证据不足32条，Bridge原问题Top-5证据充分77条，输出`heuristic_boundary_audit=PASS`。随后对两个不足Comparison使用完全来自Question的聚焦Query：`John Cameron Mitchell American actor`使合并Document Recall/Evidence Coverage达到1.0；`James Cameron nationality`仍为0.5，输出`comparison_second_query_probe=PASS`。脚本通过`py_compile`，完整回归`264/264`通过，`pip check`无损坏依赖；这是规则诊断，不是正式数据统计、训练效果或简历指标。
- 真实Comparison连接验收在服务器项目Conda环境、隐藏全部GPU条件下通过：固定Train样本`5aba5bfc5542994dbf0198f1`的原问题BM25 Top-1/2只覆盖一半Gold文档与证据，Top-3开始全部覆盖；现有Parser/Environment执行`SEARCHED→ANSWERED`，Search Calls为1、剩余预算2，Answer EM/F1、Document Recall、Retrieval Evidence Coverage、Citation Evidence EM/F1全部为1。Canonical Payload严格往返相同；展开的两个Decision Example分别为291/26/318和1,124/68/1,193个Prompt/监督/总Token，输出`comparison_heuristic_trajectory=PASS`。结果已合并进现有`reports/sft/heuristic_gold_v1_real_sample_audit.md`，没有为单条样本新增报告、写训练数据或加载模型权重。
- 固定revision真实`Qwen2Tokenizer`检查发现：Transformers 5的`apply_chat_template`默认返回`BatchEncoding`，不能用`len()`计Token；显式返回Token ID后，生成前缀是完整对话的严格前缀。当前Qwen模板不含`{% generation %}`，内置`assistant_masks`为全0。使用前缀差分实现后，一条包含一次已见Observation的Answer决策得到339个全Mask Prompt Token、42个受监督Action+EOS Token和1个EOS后全Mask换行Token，总长382；监督文本严格等于规范Answer JSON加`<|im_end|>`，输出`real_qwen_sft_tokenization=PASS`。5个定向测试及全量`264/264`测试通过，`pip check`无损坏依赖；未加载模型权重或使用GPU。
- Decision Example展开在服务器项目Conda环境完成6个定向测试：两次Search加Answer严格展开为3个前缀长度`0/1/2`的样本，第二步输入看不到第二次Search，第三步才看到两次Observation；目标文本、来源/Split、确定性ID、零搜索Answer和错误位置边界均符合预期。全量`259/259`测试通过，`pip check`输出`No broken requirements found.`；本步纯CPU运行，没有生成效果指标或独立报告。
- Canonical SFT包装Schema在服务器项目Conda环境完成7个定向测试和全量回归：合法Search→Answer、零搜索Answer、确定性内容ID、严格Payload往返、篡改检测、Split/字段边界、样本ID错配、活动/失败/非规范JSON轨迹均符合预期；全量`253/253`测试通过，`pip check`输出`No broken requirements found.`。本步纯CPU运行，没有生成实验指标或新报告。
- M5.2真实样例在服务器隐藏GPU条件下通过：固定Train样本`5ab381b155429969a97a816b`不属于Debug或Internal Validation；现有BM25/Parser/Environment依次执行`SEARCHED→SEARCHED→ANSWERED`，第二Query中的Morehead/US 60/Midland Trail均通过Prompt可见性断言。最终Answer EM/F1、Document Recall、Retrieval Evidence Coverage、Citation Evidence EM/F1全部为1，Search Calls为2、剩余预算1；16,174字节Trajectory Payload严格恢复后与原对象相同，输出`heuristic_real_sample_audit=PASS`。报告位于`reports/sft/heuristic_gold_v1_real_sample_audit.md`；这是单条人工验收，不是批量SFT数据或效果指标。
- M5.1设计检查完成：SFT v1复用M3 `Trajectory`、M4 `render_agent_messages`和`serialize_action`，没有创建平行Action/Prompt协议；明确一条`Search→Search→Answer`轨迹展开为三个Decision Example，System/User Token全部Mask为`-100`，只监督目标Action和EOS。合成两跳示例验证第二跳实体必须先出现在可见Observation中；完整设计位于`reports/sft/sft_trajectory_schema_v1.md`。本步没有运行模型、生成真实SFT样本或产生训练指标。
- M4总体验收完成：统一汇总四个干净Baseline的Answer、Retrieval/Citation Evidence、Search Calls、Token、有效率、行为错误和逐样本配对。当前Accuracy-Cost非支配点为Direct、Fixed RAG和Fixed 2-Step；ReAct同时被Fixed RAG和Fixed 2-Step支配，但其44条行为失败均被Parser/Environment按设计捕获并保留在200条分母中，因此结论为“Agent工程链路PASS、Prompt Policy行为不合格、允许进入M5针对性SFT”。报告位于`reports/tables/m4_debug_baseline_acceptance_v1.md`；结果仍只限固定Debug集。
- ReAct干净重跑在服务器提交`664a25b`、物理GPU 0/逻辑`cuda:0`完成并通过严格审计：156/200条有效，错误为39条`search_budget_exceeded`、4条`invalid_json`和1条`unknown_evidence`；Answer EM/F1/P/R为0.285/0.404673/0.381149/0.555333，Document Recall/Evidence Coverage为0.935/0.936667，174条完整覆盖Gold Evidence，Citation Evidence EM/F1为0.06/0.393833。共718个Action、518次Search、129次重复Query、1,357个重复文档位置，Input/Generated/Total Token为1,480,384/20,666/1,501,050。`predictions.jsonl`、`answer_retrieval_evidence_metrics.jsonl`、`summary.json`和`run.log` SHA256为`78677adeb27972b7071ea363ec57265f773dd0f06510b62398e679c1c2d79c93`、`23d1634f22829c9d97c35ee0428b785ed76fdad8e46480f7d93e1cc9ecb982c1`、`0f9beab2dc7df2d60fa22eeab142d16a7671217612f3415bf2e94a12792dcdee`和`cac69b0f9d1f1f3cbf6d6f43747507714c3ee58da30ead4adeb925cfb121d352`；新旧预测/指标逐字一致。相对Direct、Fixed RAG、Fixed 2-Step的EM配对分别为15/27/42/116、51/65/6/78和52/75/5/68。
- ReAct干净重跑审计后在服务器提交`664a25b`隐藏全部GPU运行完整`unittest`共246项，全部通过，用时0.502秒；测试只使用自动清理的临时目录，仓库仍保持干净。
- Fixed 2-Step干净重跑在服务器提交`ee815db`、物理GPU 1/逻辑`cuda:0`完成并通过严格审计：200条预测全部有效，第一次Query均为原问题、200条第二Query均存在且每题完成两次Search；Gold重算得到EM/F1/P/R 0.635/0.708683/0.717563/0.724417，Document Recall/Evidence Coverage 0.9625/0.96，185条完整覆盖Gold Evidence。Query生成Input/Generated为201,575/3,319，Answer生成Input/Generated为224,255/975，总Token 430,124；1,994个检索文档位置合并为1,359篇唯一文档，重复635个位置。`predictions.jsonl`、`answer_retrieval_metrics.jsonl`、`summary.json`和`run.log` SHA256为`b9a6d77dad0c46f1f5a9b9da330b14cca308ec5d74f4686d2b5fb5c3438206a0`、`c6468d7121ad426d050cf64b0f03aa139d5ffb38accb2aa68c13252c499aea42`、`d9f8ca4d703f92dee0bd4cc4b1da3f6e9a21f3e23fc6aa40ad3bcfb9a7222ddf`和`ff2271ff946ff70837a9c9fbefb8a591d84b5b7b5cfb3cec6cdb9678e3e8c58a`；新旧预测/指标文件完全相同。相对Fixed RAG配对为104/12/23/61，净增加11条EM正确但多消耗270,427 Token。
- Fixed 2-Step审计后在服务器提交`ee815db`隐藏全部GPU运行完整`unittest`共246项，全部通过，用时0.463秒；测试只使用自动清理的临时目录，仓库仍保持干净。
- Fixed RAG干净重跑在服务器提交`a56e4b5`、物理GPU 1/逻辑`cuda:0`完成并通过严格审计：200条预测严格恢复且全部有效，所有Query均等于原问题且每题固定一次Search；Gold重算得到EM/F1/P/R 0.58/0.655965/0.656480/0.679917，Document Recall/Evidence Coverage 0.8775/0.874167，153条完整覆盖Gold Evidence，Retrieved/Input/Generated/Total Token 142,552/158,662/1,035/159,697，无样本达到64 Token上限。`predictions.jsonl`、`answer_retrieval_metrics.jsonl`、`summary.json`和`run.log` SHA256为`bc746b4b16b525474bec620787016eaf435c2c413e177f6dd4c393f27dbcd56b`、`b9a9383cc73dd287925cf32a69a00a402c6be95b8839af72294b9a8d2821859c`、`d0edea5c04a424db181f98f2d62488fd2343c59d174dd7543356debae829c838`和`bedbbe065336ef9d1c17dadf285a283f0622b4b6586bc9dba38c2df47af77bcc`；Git记录`dirty=false`，新旧预测与指标文件均完全相同。
- Fixed RAG审计后在服务器提交`a56e4b5`隐藏全部GPU运行完整`unittest`共246项，全部通过，用时0.458秒；测试产生的输出仅位于自动清理的临时目录，仓库仍保持干净。
- Direct干净重跑在服务器提交`673fe94`、物理GPU 2/逻辑`cuda:0`完成并通过严格审计：200条预测严格恢复且全部有效，Gold重算得到EM/F1/P/R 0.21/0.268131/0.278714/0.275417，Input/Generated/Total Token 13,507/966/14,473，1条达到64 Token上限。`predictions.jsonl`、`answer_metrics.jsonl`、`summary.json`和`run.log` SHA256为`5d8349e183b5a1ff7704abddd962e05b82271348f6ed65cbb5db368b5f93772d`、`2deb597db7bf1b0fa1602456da5df39e5bfda44bd4db3f9e5c53a831d3c48a65`、`8165b8e95926efef1d9d2f83d042fb9fd8e655cef11f1dabb3708d66635006ff`和`e19f4a65f819820adc8d53f5efc4da5ad9dff73c0a7c0d312c713b7a87937579`；Git记录`dirty=false`，旧Summary哈希未变，新旧预测文件完全相同。
- M2 Retriever已在服务器干净提交`591d420`完成非覆盖式重跑并通过严格审计：200条逐样本结果、47条Top-5 Miss、Summary自记录哈希、Commit和`dirty=false`均一致；K=1～5全部质量指标、Oracle统计和确定性摘要与早期运行完全相同。新`per_sample.jsonl`、`misses_at_5.jsonl`和`summary.json` SHA256分别为`c6abe6508f156e55639a46e31ddca6fc8882d7c4f2777d081dfb75317174d7c3`、`18e1e7ec20dfff3713d6a0db5ba871f30a37f4f4604b9828b125468444becbd2`和`7a18bfdbd5cd3a205b1d535bb4f7b2526a9e267962d42f00999b010ed28f2c99`。Search延迟P50/P90为0.041515/0.077686毫秒，仅作本机诊断。
- 服务器已从`c94ef55`安全fast-forward到`984cbf9`：对齐前建立备份分支并stash全部未提交源码，对齐后`main`与服务器`origin/main`一致且工作区干净。受保护资产核对仍为`data/raw` 12个文件、`data/processed` 1个文件、`outputs` 34个文件；五份Retriever/Baseline Summary SHA256与对齐前完全一致。
- 在服务器`984cbf9`隐藏全部GPU运行完整`unittest`共246项，全部通过，用时0.429秒。随后四个200条配置预检全部通过：Direct固定读取200条样本；Fixed RAG完成200次BM25预览；Fixed 2-Step完成200次首轮BM25及200个Query Prompt；ReAct完成200个BM25索引及200个初始Prompt。四者首尾样本ID、模型revision、Raw/Split/Corpus哈希均与既有固定值一致，预检未加载模型，Fixed 2-Step/ReAct明确未读Gold或写输出。
- ReAct 200条报告、README和进度文档同步服务器后，服务器确认实验`summary.json`仍存在且输出未被同步覆盖；隐藏全部GPU执行完整`unittest`共246项，全部通过，用时0.473秒。
- ReAct完整200条在物理GPU 3、进程内逻辑`cuda:0`运行成功：156条有效、44条错误，Answer EM/F1为0.285/0.404673，Document Recall/Evidence Coverage为0.935/0.936667，Citation Evidence EM/F1为0.06/0.393833；518次Search、718个Action、129次重复Query、1,357个重复文档位置，Input/Generated/Total Token为1,480,384/20,666/1,501,050。错误分布为39条`search_budget_exceeded`、4条`invalid_json`和1条`unknown_evidence`，不是程序崩溃。预测/指标/Summary/run.log SHA256分别为`78677adeb27972b7071ea363ec57265f773dd0f06510b62398e679c1c2d79c93`、`23d1634f22829c9d97c35ee0428b785ed76fdad8e46480f7d93e1cc9ecb982c1`、`a86c6689692fdf3465b26727fa000bcaa816e583b8c0710d54d765a0b9fb2af6`和`e9c00cbcb31e6f92c6cc1ceb49de9fe47d88a578e054c0d420f0b8815a7bf057`。
- ReAct 200条严格审计通过：全部领域对象回读、固定ID顺序、Gold后重算、逐样本指标、文件大小/哈希、运行时GPU和预测无Gold标签字段均一致；完整运行前10行与独立前10条预测/指标的SHA256分别完全相同。配对结果为Direct vs ReAct的both/direct-only/react-only/neither=15/27/42/116，Fixed RAG vs ReAct为51/65/6/78，Fixed 2-Step vs ReAct为52/75/5/68。174条完整Evidence覆盖中119条仍Answer错误，44条失败中33条已完整覆盖；完整报告位于`reports/tables/react_debug_200_v1_development.md`。本次仍为dirty开发诊断。
- 新增`configs/evaluation/react_debug_200_v1.json`，与前10条配置的算法字段一致性检查通过，文件SHA256为`c72b8be64aa16d5cdd3cabcfca00d39b54b532555e4021e9801260500aea9423`。服务器隐藏GPU预检固定读取200/200条Debug样本，首尾ID为`5a712aae5542994082a3e610`/`5ae7ead355429952e35ea9e1`，每题候选3～10篇，200个BM25索引与初始Prompt全部构建成功；Raw/Split/Corpus Manifest与Corpus哈希和前10条保持一致，输出`react_debug_preflight=PASS`，预检前后目标输出目录均不存在。本轮没有加载模型、调用Retriever、读取Gold或产生新效果指标。
- 本次ReAct审计报告和进度文档同步服务器后，本地/服务器三份文件SHA256完全一致；服务器隐藏全部GPU执行完整`unittest`共246项，全部通过，用时0.414秒。同步为增量操作，已有ReAct实验输出仍存在且未被覆盖或删除。
- ReAct真实前10条开发诊断在物理GPU 0运行完成，进程只见1张逻辑`cuda:0`；10条中7条产生有效Answer，3条在第4步仍请求Search并被Environment以`search_budget_exceeded`终止，实际Retriever调用没有超过每题3次。Answer EM/F1为0.20/0.34，Document Recall/Evidence Coverage为0.90/0.866667，Citation Evidence EM/F1为0/0.263333；共36个Action、26次Search、10次重复Query、130个检索文档位置（60个唯一、70个重复），Input/Generated/Total Token为74,271/991/75,262。
- ReAct输出严格审计通过：10条预测领域对象回读、固定ID顺序、重新加载Gold计算的全部Summary统计、逐样本指标记录、预测/指标文件大小与SHA256，以及预测中无Gold/Supporting Facts标签字段均核对一致。预测/指标/Summary/run.log SHA256分别为`864e9c0732e6b56bfa413a7ba9ce1f763bdf1143684b293392e3dcab9282b875`、`90e5b7b364c81590731f5f514303cc049e15ed56d747230e4df74d8c4e8a35dc`、`e481bcc9c10170e597a93927420f6e8f3de9eb79d41b851efad3d355cbc2bb4e`和`5ecf62a62ac403985da04df599b597c656c90f023ad4b3f38943f6e96d5ceab4`。审计报告位于`reports/failure_cases/react_debug_first10_v1_audit.md`；结果对应dirty工作区，只是开发诊断。
- ReAct事务入口新增3项Fake集成测试：两条样本按Search→Answer和Invalid JSON动态产生3次`generate`，事件严格为`generate/generate/generate/gold`，证明Gold在最后Rollout后才读取；输出严格回读为1条有效、1条`invalid_json`，Answer EM/F1、Document Recall/Retrieval Evidence Coverage、Citation Evidence F1均为0.5，实际Search Calls=1、总Token=83。Summary写入故障时最终目录与隐藏临时目录均不存在，预建目标在Generator加载前拒绝。定向6项通过（0.388秒），服务器隐藏GPU完整246项通过（0.513秒）；真实10条预检随后复跑仍通过且目标输出不存在。
- ReAct真实前10条无GPU预检通过：固定首尾ID为`5a712aae5542994082a3e610`/`5a74c03055429974ef308c54`，Debug Split共200条，所选10题各有10篇候选；完成10个BM25索引构建和10个初始Prompt，首条消息角色为system/user且不含Retrieved Evidence。配置SHA256为`ec39601ba38b13b0f42d67f68cd90df2121f5b211b405b9aeb4d6f11a110b9be`，Raw/Split/Corpus Manifest与Corpus SHA256分别为`00a64d51313e0d5221d823c4b4640f3ad269d536fd58aaf88d1ef3c09894c8cd`、`eaf4174ca0e10475236f31520a80fe720da8faced333c294b7d961bd41147229`、`43667ec348d6c5f793419cef062739eeb0b55e561fa04e189d6e4e0352d7cef2`和`2ed592cb5212bbf0b2d0fd68ceded8eb9f4d6d4945ac6591492f6b010a55bbc1`；`retriever_called=False`、Gold/模型/输出均未加载或创建，预检前后目标目录不存在。
- ReAct预检新增3项临时真实文件集成测试：Parquet文件顺序与Split顺序相反时仍按固定ID得到sample-001/002；两题均建立BM25和初始Prompt，破坏Corpus首行但Split第二题的全部`index_text`后正确失败；采样、未知Prompt和未给Answer保留步数的预算配置均在数据工作前拒绝。定向3项通过（0.293秒），服务器隐藏GPU完整243项测试通过（0.463秒）；本步没有真实模型效果指标。
- ReAct严格Gold后连接新增5项评价测试：答案正确但未搜索/引用的样本得到Answer=1、Retrieval/Evidence=0；搜索后正确回答并正确引用的样本三层均为1；`invalid_json`样本不被剔除且三层均为0，因此三条Fake批次的Mean Answer EM/F1=2/3、Mean Document Recall/Retrieval Evidence Coverage=1/3、Mean Citation Evidence F1=1/3。ID顺序、Question、Gold集合/类型、Gold Evidence归属和Observation语料变化均严格拒绝；Summary只增加质量均值，不复制Gold。服务器隐藏GPU定向10项通过（0.005秒），完整240项`unittest`最终复测通过（0.385秒）；没有真实模型效果指标。
- ReAct无Gold批量核心新增5项测试：三条样本分别直接Answer、Search后Answer和输出非法JSON，共用同一Fake Generator但动态产生1/2/1次调用；第二题搜索后的Prompt只含Paris文档，不含第一/三题文档，证明BM25、Episode和Trajectory按题隔离；批次保留2条有效和1条`invalid_json`，从事实重算4个Action、1次Search、1篇文档、输入/生成/总Token 100/10/110。Summary不含Gold、问题、Query、Action原文或答案，非法输入在调用Generator前拒绝。服务器隐藏GPU定向5项通过（0.002秒），完整235项`unittest`通过（0.383秒）；未产生效果指标。
- ReAct原子JSONL文件层新增5项测试：成功和Invalid Action结果原子写入后可流式无损恢复；模拟第二条Rollout抛错时旧目标内容不变且临时文件完全清理；空行、损坏JSON、重复键和NaN准确报告第2行；写入和读取都拒绝重复ID与混合配置；空输入和错误元素不覆盖旧文件。服务器隐藏GPUReAct定向10项通过（0.016秒），完整230项`unittest`通过（0.514秒）；本步未调用GPU或产生新效果指标。
- ReAct严格对象恢复新增5项测试：成功Answer、Invalid Action和超预算结果均完成对象→Payload→对象无损往返；未知schema/method/字段、宽松布尔Token、错误Evidence ID、缺失Token步骤、未知终止原因，以及篡改Token总数、Search Calls和规范化答案均被拒绝。服务器隐藏GPU定向5项通过（0.007秒），完整225项`unittest`通过（0.461秒）；本步未实现JSONL文件I/O、未调用GPU，也没有新增效果指标。
- ReAct版本化Payload在既有动态路径上完成覆盖：立即Answer、Search后Answer、非法JSON和超预算Search均可由标准`json.dumps(..., allow_nan=False)`编码，Payload保存完整Trajectory、逐步Token和可重算汇总且不含`gold`/`supporting_facts`标签字段；新增Generation/Trajectory原始文本错位拒绝测试。ReAct定向6项通过（0.003秒），服务器隐藏GPU完整220项测试通过（0.398秒）；本步没有不可信JSON读取、文件I/O、真实模型或效果指标。
- ReAct v1单样本包装新增5项Fake测试：立即Answer得到0次Search/1次生成；Search后Answer验证第二步Prompt看到首轮Query/Evidence并累计真实Token；重复Search统计1次重复Query和1个重复文档；非法文本稳定记为`invalid_json`且0次Search；预算为1时第二次Search请求记`search_budget_exceeded`但实际Search仍为1。定向5项全部通过（0.002秒），服务器隐藏GPU完整219项测试通过（0.530秒）；本步没有真实模型、Gold、结果文件或效果指标。
- Fixed 2-Step完整200条在物理GPU 0、单张逻辑`cuda:0`完成：200/200有效、无错误，EM/F1/P/R为0.635/0.708683/0.717563/0.724417，Mean Document Recall/Evidence Coverage为0.9625/0.96，185条完整覆盖Gold Evidence。400次搜索返回1,994个文档位置，逐题合并后累计1,359篇唯一文档、635个重复位置；Query/Answer阶段分别消耗204,894/225,230 Token，总Token为430,124。严格回读和独立重算通过，预测/指标/Summary SHA256分别为`b9a6d77dad0c46f1f5a9b9da330b14cca308ec5d74f4686d2b5fb5c3438206a0`、`c6468d7121ad426d050cf64b0f03aa139d5ffb38accb2aa68c13252c499aea42`和`589f3c97e863bbba32dcb716961d0ecde39515149457e52b84725b951fe754d4`。相对Fixed RAG配对为both-correct/fixed-only/fixed2-only/both-wrong=104/12/23/61；本次结果来自dirty工作区，仅用于开发诊断。报告同步后服务器隐藏GPU完整214项单元测试通过，用时0.462秒。
- Fixed 2-Step完整200条配置与前10条配置的算法字段归一化比较通过，只有运行名、样本数和输出目录不同。服务器隐藏GPU预检遍历固定200条Debug样本，首尾ID为`5a712aae5542994082a3e610`/`5ae7ead355429952e35ea9e1`，每题候选3～10篇、第一次BM25返回3～5篇，200次首轮检索和200个Query Prompt全部完成；配置SHA256为`f4496ddb40b770714f53030255ad147a3c0637be45422307aafc5670231fcb82`，`gold_loaded_before_generation=False`、`model_loaded=False`、`output_written=False`，预检前后真实输出目录均不存在。本轮没有使用GPU或产生新的效果指标。
- Fixed 2-Step真实前10条在物理GPU 0、单张逻辑`cuda:0`完成：10/10有效、无错误，EM/F1/P/R为0.30/0.39/0.40/0.383333，Mean Document Recall/Evidence Coverage为0.90/0.866667，8条完整覆盖全部Gold文档和证据。20次搜索返回100个文档位置，得到66篇唯一文档、34篇重复文档，Query/Answer两阶段输入Token为9,271/9,469，生成Token为175/41，总Token为18,956。严格回读与独立重算通过，预测/指标/Summary SHA256分别为`e06543396bc2919ef47f20fdb2f5ad3be4482c0607510942ebe4293d4cacf95e`、`ce7a7ed057736d5745c756e662e3ab144196688df55352a0caa3070aa79f3d72`和`56cadd45c700f3169bca33e9b6692b88bb4917d01c880ee5aec3fcefb423e915`。相同10条Direct/Fixed RAG为EM 0.10/0.40、F1 0.23/0.49、Total Token 699/7,195；本次结果来自dirty工作区，仅用于开发诊断。审计文档同步后，服务器在隐藏GPU条件下完整214项单元测试再次通过，用时0.461秒。
- Fixed 2-Step统一运行入口新增3项测试：Fake Generator两条样本产生`generate→generate→generate→gold`事件，证明最后一次模型调用结束后才读取Gold；成功与Query解析错误结果均严格落盘回读，批次Answer EM/F1为0.5、检索Recall/Coverage为1、实际Search Calls为3、总Token为83。模拟Summary写入失败时最终输出目录和隐藏临时目录均不存在；预建目标目录在Generator工厂调用前被拒绝。定向6项通过（最终复测0.457秒），服务器全量214项通过（0.537秒）；全量后仅做了不改变逻辑的未使用导入/临时目录哨兵清理并再次通过定向6项。真实前10条预检复跑通过且输出目录仍不存在，本轮没有GPU效果指标。
- Fixed 2-Step Debug预检新增3项集成测试：临时真实Parquet/Manifest/Corpus验证按固定Split顺序准备两条无Gold输入、逐题第一次BM25和Query Prompt；故意只破坏文件顺序第一条但Split顺序第二条的全部`index_text`后，预检正确失败，证明不是只看首题；`do_sample=true`和未知Query Prompt在数据工作前被拒绝。定向3项通过（0.280秒），服务器全量211项通过（0.511秒）。
- 服务器真实前10条无GPU预检通过：固定首尾ID为`5a712aae5542994082a3e610`/`5a74c03055429974ef308c54`，10题各有10篇候选并各返回Top-5，完成10次第一次搜索预览和10个Query Prompt；第一条标题为`Johnny Galecki`、`Rings (2017 film)`、`Sheldon Cooper`、`Young Sheldon`、`Kevin Sussman`。配置SHA256为`226f0ee7ef5efbdc3e8d2ee66b2dfc536c41a5ce479fd904e70efe93c29b8154`，运行声明并实查`gold_loaded=False`、`model_loaded=False`、`output_written=False`，目标输出目录不存在。本轮没有效果指标。
- Fixed 2-Step Gold后连接新增4项测试：覆盖成功、Query解析失败和空答案均保留在分母，失败样本只按实际Observation评价检索覆盖；3条样本Answer EM/F1均值为1/3，Document Recall/Evidence Coverage均值为5/6，总Search Calls仍为5。另覆盖效果与成本合并Summary无Gold/原始输出/预测文本，以及结果顺序、Gold集合/类型、生成Question和候选语料错接拒绝。首次定向测试暴露新评价类插入旧生成类中间的Python类边界错误，修正后定向8项全部通过（0.005秒），服务器全量208项通过（0.514秒）；本轮未加载模型或GPU，也没有产生真实Baseline指标。
- Fixed 2-Step无Gold批量核心新增4项测试：覆盖固定顺序、跨题候选池隔离、单Generator复用、成功/Query解析失败/空答案混合批次、实际Search Calls与分阶段Token求和、稳定零值错误类别、Summary不含原始输出/预测文本，以及空输入/重复ID/非法类型/重复文档拒绝。服务器定向4项全部通过（0.003秒），全量204项`unittest`通过（0.524秒）；本轮未加载真实模型、使用GPU、读取Gold或产生效果指标。
- 早期M0/M1阶段只完成环境、Qwen生成和HotpotQA流式样本Smoke；此后已完成M4 Baseline与M5 SFT，当前状态以上方摘要为准；
- 本轮执行了仓库结构、Git 差异、服务器环境和三端同步检查；
- 八份文档覆盖检查已通过修订：项目定义、主线决策和当前状态一致，执行门槛与验收信息已补入 `PROJECT.md`；
- 已验证四份早期设计文档删除后均不存在，仓库根目录其他文件仍存在；
- 早期目录骨架和忽略规则曾通过存在性检查；M1清理当时尚未创建Retriever、Agent或训练代码，后续M2～M4已按需创建Retriever、Environment、Agent、Trajectory和Baseline模块，训练模块仍未开始；
- 占位清理检查通过：仓库内 `.gitkeep` 数量为 0，计划删除的目录均在删除前确认只含占位文件；`src/budgetrag/datasets/` 不再被全局 `datasets/` 规则误忽略；
- 服务器同步脚本的根目录锚定排除规则检查通过：根目录 `datasets/` 被排除，而未来源码目录 `src/budgetrag/datasets/` 可正常进入同步归档；重新同步后的服务器结构检查输出 `post_cleanup_structure_check=PASS`；
- M0 实现提交 `7cee0e0` 已成功推送至 GitHub `main`；推送后本地 `main` 与 `origin/main` 核对一致，服务器项目文件也已通过受保护的增量同步更新；
- M1.1 起步、目录精简和同步规则修复提交 `d78e71f` 已成功推送至 GitHub `main`；
- M0.1 只读检查结果：4 张 4090、驱动、系统资源、Python、Git 和基础工具均可识别；
- `budgetrag-rl` 环境复核通过：Python 3.11.15，解释器位于 `/home/GaoLF/.conda/envs/budgetrag-rl/bin/python`，pip 26.1.2；
- PyTorch CUDA 12.8 官方 wheel 索引访问检查返回 HTTP 200，项目磁盘检查时约有 2.0 TiB 可用；
- PyTorch 安装与独立复核通过：`torch 2.11.0+cu128`、CUDA Runtime 12.8、`cuda_available=True`；通过 `CUDA_VISIBLE_DEVICES=0` 只暴露一张 RTX 4090，GPU Tensor 运算结果为 14.0；
- PyTorch 初次验证时的缺少 NumPy 警告已定位并在后续安装 NumPy 后解决；`python -m pip check` 始终未发现损坏依赖；
- NumPy 安装与独立复核通过：`numpy 2.4.6`，`torch.from_numpy()` 共享内存测试返回 `shared_memory_ok=True`，再次执行 `pip check` 无损坏依赖；
- `pyproject.toml` 通过 Python 3.11 标准库 `tomllib` 解析；项目名、Python 约束、依赖列表和 `src` 包路径断言通过；
- 服务器执行 `pip install -e . --no-deps --no-build-isolation` 成功构建并安装 editable wheel；`budgetrag.__file__` 与仓库 `src/budgetrag/__init__.py` 的解析路径完全一致；
- editable install 后 `importlib.metadata.version("budgetrag-rl")` 返回 0.1.0，`pip check` 返回 `No broken requirements found`；
- `scripts/check_environment.py` 语法、单一 `main()` 和入口保护检查通过；服务器直接运行输出 Python 3.11.15、NumPy 2.4.6、PyTorch 2.11.0+cu128 和 CUDA Runtime 12.8；作为模块加载时无输出；
- 环境脚本 GPU 可见性测试通过：默认视图输出 4 张 RTX 4090；设置 `CUDA_VISIBLE_DEVICES=0` 后输出 `visible_gpu_count=1` 和逻辑 `gpu_0`；
- 环境脚本最终验收通过：单卡运行输出 `gpu_tensor_result=14.0` 和 `environment_check=PASS`；隐藏全部 GPU 时抛出清晰 `RuntimeError` 并返回状态码 1；作为模块加载仍无输出；
- 最小 Hugging Face 推理依赖安装后 `pip check` 返回 `No broken requirements found`；版本与 `pyproject.toml` 固定值一致；
- `AutoConfig.for_model("qwen2")` 返回 `Qwen2Config` 且 `model_type=qwen2`；Transformers 自动模型/分词器 API、Accelerate 的 `infer_auto_device_map` 和 Safetensors 的 `safe_open` 均可正常导入；
- 安装依赖后再次在 `CUDA_VISIBLE_DEVICES=0` 下运行环境脚本，单张 RTX 4090 上仍得到 `gpu_tensor_result=14.0` 和 `environment_check=PASS`；本轮未下载模型，也未运行任何文本生成；
- 模型访问检查：服务器直连官方域名连接超时；镜像的模型 `config.json` 在约 2.1 秒内返回 HTTP 200，模型元数据确认仓库公开、非 gated、固定 revision 含 12 个文件，总大小约 5.76 GiB；
- 固定 revision 下载完成后，快照路径包含 12 个可解析文件、0 个断链、0 个 `.incomplete` 文件，实际逻辑大小约 5.8 GiB；Safetensors Index 引用的 2 个权重分片均存在；
- 设置 `HF_HUB_OFFLINE=1` 后，`AutoConfig.from_pretrained(..., local_files_only=True)` 和 `AutoTokenizer.from_pretrained(..., local_files_only=True)` 成功；返回 `model_type=qwen2`、36 层、`Qwen2Tokenizer` 和词表大小 151665。尚未加载权重到 GPU，也未生成文本；
- `scripts/smoke_test_qwen.py` 的 Python 编译和无副作用导入检查通过；完全离线运行生成 Qwen Chat Template，输入张量形状为 `(1, 33)`、Token 数为 33，并输出 `tokenizer_smoke_test=PASS`；
- 加入模型加载后脚本再次通过 Python 编译和完全离线运行；实际返回 `Qwen2ForCausalLM`、`torch.bfloat16`、`cuda:0`、参数量 3.09B，并输出 `model_load_smoke_test=PASS`；尚未调用 `generate()`；
- 本次运行前物理 GPU 0 已使用约 14326 MiB、剩余约 9758 MiB，模型仍成功加载；该卡存在其他占用，后续训练和较大实验前必须重新选择并确认可用卡，不能把本次卡号视为长期分配结果；
- 完整生成测试前检查了全部 GPU，并显式选择当时约有 24079 MiB 空闲、利用率 0% 的物理 GPU 0；该选择不是脚本自动完成，也不代表长期分配。
- 完全离线的 Qwen 生成 Smoke Test 通过：33 个输入 Token 经贪心解码生成 2 个新 Token，去除特殊结束标记后得到 `response='5'`；进程内峰值显存为 5.76 GiB，并输出 `generation_smoke_test=PASS`。这是环境验收，不是 HotpotQA 或项目效果指标；
- 隐藏全部 GPU 后，Qwen Smoke Test 抛出清晰的 `CUDA is required for this smoke test.` 并以状态码 1 退出，CUDA 缺失失败路径通过；
- Hugging Face Datasets 安装 dry-run 与正式安装通过；安装将 `fsspec 2026.7.0` 调整为满足约束的 `2026.6.0`，最终 `pip check` 返回 `No broken requirements found`；
- HotpotQA 元数据检查通过：仓库公开、非 gated，固定 revision 为 `1908d6afbbead072334abe2965f91bd2709910ab`，Distractor 的两个 Train Parquet 和一个 Validation Parquet 总计约 342.60 MiB；
- 固定 revision 的 Validation 流式读取通过，返回 `IterableDataset`；首条样本包含 `id/question/answer/type/level/supporting_facts/context`，问题类型为 `comparison`、难度为 `hard`，10 篇 Context 中 2 篇支持文档的句子共同推出答案 `yes`；
- `scripts/inspect_hotpotqa.py` 通过 Python 编译和无副作用导入检查；服务器实际运行再次得到固定样本 `5a8b57f25542995d1e6f1371`、10篇 Context、2条 Supporting Facts，并输出 `hotpotqa_inspection=PASS`；
- Supporting Fact 配对的人工样例测试通过；真实样本检查输出2篇 `SUPPORT`、8篇 `DISTRACTOR` 和两条 `GOLD sent_id=0` 证据，最终输出 `hotpotqa_inspection=PASS`；
- 固定 revision 文件清单确认：两个 Train 分片分别为165,624,177和166,162,479字节，Validation 为27,452,575字节，总计359,239,231字节（约342.60 MiB）；8 MiB 测速为3.55 MiB/s。
- 三个 Parquet 的 Hub LFS SHA256 与服务器实际文件逐一一致；PyArrow 可读取全部文件元数据，Train 两个分片分别45,224和45,223行，Validation 为7,405行，总计97,852行，顶层字段为 `id/question/answer/type/level/supporting_facts/context`；
- Manifest JSON 解析和全量反向验证通过：3个相对路径唯一且文件存在，逐文件大小、SHA256、Parquet 行数、Split 行数与全局3文件/97,852行/359,239,231字节合计全部一致，输出 `manifest_verification=PASS`；
- 固定划分候选分析通过：官方 Train 90,447个 ID、官方 Validation 7,405个 ID 均无重复且交集为0；候选 Debug/Train/Validation/Test 数量为200/85,247/5,000/7,405，四组无交集。Debug 含157条 bridge、43条 comparison，以及50条 easy、122条 medium、28条 hard；官方 Validation 7,405条全部为 hard；
- `tests/test_splits.py` 的4项标准库单元测试全部通过；额外 Smoke Test 返回1/2/1/2条 Debug/Train/Validation/Test，并输出 `split_smoke_test=PASS`。当前只完成纯划分逻辑，尚未写出真实 Split Manifest；
- 真实 Split Manifest 连续生成两次的 SHA256 均为 `eaf4174ca0e10475236f31520a80fe720da8faced333c294b7d961bd41147229`；生成结果为200/85,247/5,000/7,405条 Debug/Train/Validation/Test，重新从 Parquet 推导后数量、显式 ID、ID 摘要、来源 Manifest 摘要和四组无交集检查全部通过，输出 `real_split_manifest_verification=PASS`；
- 中文注释规范落地后，相关 Python 文件编译和4项划分单元测试仍通过；重新生成的 Split Manifest SHA256 保持 `eaf4174ca0e10475236f31520a80fe720da8faced333c294b7d961bd41147229`，输出 `comment_localization_regression=PASS`；
- Answer 标准化/EM 的4项测试与原有4项划分测试共8项全部通过；Smoke Test 验证 `The Eiffel Tower.` 与 `eiffel tower`、`YES!` 与 `yes` 均匹配，而 `Ed Wood` 与 `Edward Wood` 不匹配，输出 `answer_em_smoke_test=PASS`；
- Answer F1 新增5项边界测试后，全部13项项目测试通过；完全匹配得到1.0，`eiffel tower paris` 对 `eiffel tower` 得到 Precision=2/3、Recall=1、F1=0.8，重复 Token 样例得到2/3，`yes indeed` 对 `yes` 按类别规则得到0，输出 `answer_f1_smoke_test=PASS`；
- Evidence 指标新增7项测试后，全部20项项目测试通过；真实样例的完整两条证据得到 EM/P/R/F1=1，漏一条得到 P=1、R=0.5、F1=2/3，额外引用 Distractor 得到 P=2/3、R=1、F1=0.8，输出 `evidence_metrics_smoke_test=PASS`；
- M2.1 新增5项语料记录测试后，全部25项项目测试通过；测试覆盖稳定且固定的 `doc_id`、内容变化、句子 Evidence ID、JSON 序列化、索引文本和非法输入，Python 语法编译检查通过；
- M2.2 单题聚合新增3项测试后，全部28项项目测试通过；测试覆盖原始顺序、`doc_id` 唯一性、错位 Context 列和重复标题，Python 语法编译检查继续通过；
- Debug 语料连续生成两次均得到 SHA256 `2ed592cb5212bbf0b2d0fd68ceded8eb9f4d6d4945ac6591492f6b010a55bbc1`，文件大小2,981,408字节；200条记录顺序、字段隔离、Manifest大小/哈希和490/490 Gold Evidence 映射全部通过，输出 `debug_corpus_verification=PASS`；
- M2.3 Tokenizer 新增5项测试后，全部33项项目测试通过；覆盖大小写/标点、撇号/连字符/下划线、Unicode字母和数字、无词文本及非法类型，Python语法编译检查通过；
- M2.3 BM25新增7项评分/搜索测试后，全部40项项目测试通过；覆盖稀有词、TF饱和、长度归一化、Query重复词、确定性并列排序、Top-K边界和非法参数。
- 人工Query `Ed Wood American` 的真实Smoke Test中，8-Token人物段落得分1.703839，24-Token电影干扰段落得分1.166375，Scott Derrickson段落得分0.162843；排序符合预期并输出 `bm25_search_smoke_test=PASS`。这是三文档功能检查，不是数据集级Retriever指标。
- M2.4新增6项Retriever指标测试后，全部46项项目测试通过；覆盖全部召回、文档/句子比例差异、纯干扰结果、严格句号、重复输入和空Gold错误。
- 人工多跳Smoke Test得到Top-1 Recall/Coverage=0.5/0.5，Top-2加入电影干扰后仍为0.5/0.5，Top-3覆盖两篇Gold文档后为1/1，并输出 `retrieval_metrics_smoke_test=PASS`；这不是200条数据集结果。
- M2.5固定200条开发诊断中，原问题K=1～5的平均Document Recall依次为0.4/0.66/0.78/0.84/0.8775，平均Evidence Coverage为0.397583/0.657417/0.780417/0.839583/0.874167，全Gold Evidence成功率为0/0.41/0.595/0.705/0.765。
- 最终一次开发诊断的Search延迟P50/P90为0.038325/0.058333毫秒；候选池极小且计时会随运行波动，只能作为本机开发诊断，不能外推到FullWiki或生产延迟。
- 47条Top-5 Miss中，45条只漏1篇Gold文档、2条漏2篇；漏检Gold文档排在第6～10名的次数分别为14/13/7/5/10。400次Gold标题定向Query的rank分布为Top-1 349条、Top-2 30条、Top-3 9条、Top-4 3条、Top-5 7条、Top-7和Top-9各1条。
- 最终逐样本结果SHA256为`cc8d5e7a91f36db1323eb9fbd5843db5c898d3cded0ab54030736e940c9eb164`，Top-5 Miss文件SHA256为`0688299ab39656ee7a0f1d20322070ae78848c7a49b507c31fee5915dc668b59`；输出验证为200/47条且Manifest/代码/配置来源检查通过。
- M3.1新增9项Action测试后，服务器完整测试由46项增至55项并全部通过；覆盖不可变动作、Query/Answer清理、空Evidence、未知Evidence职责边界、非法内部字段以及Search/Answer确定性JSON序列化，Python编译检查通过。
- M3.2新增12项Parser测试后，服务器完整测试由55项增至67项并全部通过；覆盖合法Search/Answer、空/未知Evidence职责边界、非法JSON与Markdown包裹、重复字段、顶层类型、未知动作、缺失/多余字段、非法类型和空字段。首次服务器编译暴露一处测试JSON字符串换行未闭合，修正测试数据后Python编译和全量测试通过。
- M3.3 Episode State新增8项测试后，服务器完整测试由67项增至75项并全部通过；覆盖初始/零预算状态、最后一次搜索后等待Answer、不可变快照、合法终答、未见/重复引用、非法预算计数、历史/步骤不一致和非Answer终态约束。
- M3.3 Search Observation新增5项测试后，服务器完整测试由75项增至80项并全部通过；覆盖真实BM25结果转换、可见Evidence汇总、与原始嵌套字典隔离、不可变性、排名/文档唯一性、句子顺序和非有限分数边界。
- M3.3合法Search状态转移新增5项测试后，服务器完整测试由80项增至85项并全部通过；覆盖真实BM25→Observation→新State、旧状态不变、多次Query历史、跨Observation Evidence合并去重、最后一次预算后等待Answer、零预算和终止后拒绝Search。
- M3.3合法Answer状态转移新增4项测试后，服务器完整测试由85项增至89项并全部通过；覆盖零预算/空Evidence直接回答、引用按首次出现顺序去重、已见Evidence与搜索计数保持、未知Evidence专门错误、失败不修改旧State和终止后拒绝Answer。代码检查还发现并修正一项Search测试被误放入Answer测试类的问题。
- M3.3统一Step入口新增6项测试后，服务器完整测试由89项增至95项并全部通过；真实人工JSON完成Search→Observation→Answer两步闭环，同时覆盖零预算直接Answer、非法JSON、未知Evidence、超预算Search和终止后错误调用；三类Agent错误均转成稳定结果而未中断测试进程。
- M3.4 Trajectory Schema新增5项测试后，服务器完整测试由95项增至100项并全部通过；覆盖完整Search/Answer轨迹、Evidence ID到原始句子追溯、稳定JSON、JSON数据往返、不可变追加、跨Episode步骤、终止后追加和非法元数据。
- M3.4严格Payload反序列化新增5项测试后，服务器完整测试由100项增至105项并全部通过；覆盖完整对象往返、未知版本、额外字段、原始文本与Action不一致、步骤/最终State篡改及重复Evidence ID，Python编译检查同时通过。
- M3.4 JSONL原子读写新增5项测试后，服务器完整测试由105项增至110项并全部通过；覆盖成功/错误终态多轨迹往返、中途迭代失败时保留旧文件并清理临时文件、非Trajectory输入、空行、损坏/重复字段JSON、未知Schema版本和准确错误行号，Python编译检查同时通过。
- M4.1 Agent Prompt新增5项测试后，服务器完整测试由110项增至115项并全部通过；覆盖初始/搜索后消息、严格动作协议、预算与历史、可见Evidence字段、确定性、零预算回答规则和终止后拒绝继续渲染，Python编译检查同时通过。
- 固定revision Qwen2.5 Tokenizer离线验收通过：真实HotpotQA样本的初始Agent消息为256个Token，执行一次Top-1 Search并加入三条可见句子后为465个Token。首次统计误用`len(BatchEncoding)`得到键数量2，经检查返回类型和`input_ids`后修正；本轮未加载模型权重到GPU，也未生成Action。
- M4.1 Qwen生成接口新增3项测试后，服务器完整测试由115项增至118项并全部通过；假Tokenizer/模型验证Chat Template、只切新增Token、特殊Token解码、Token成本、确定性生成参数、消息/长度错误，以及固定revision、BF16和单逻辑设备加载参数，Python编译检查同时通过。
- 真实Qwen单Action Smoke Test通过：物理GPU 0映射为逻辑`cuda:0`，固定模型加载约3.799秒，256个输入Token生成16个新Token，原始输出为合法Search Action `{"action":"search","query":"Scott Derrickson nationality Ed Wood nationality"}`；生成约0.958秒，进程内峰值显存约5.785 GiB。该结果只证明生成接口和动作格式可用，不是数据集级Baseline指标。
- M4.1单步闭环脚本编译和CLI检查通过；服务器缺少未声明的`pytest`依赖，因此按项目现有入口运行`unittest`，118项测试全部通过。
- 真实模型单步闭环通过：物理GPU 0当时空闲约21.7 GiB并映射为逻辑`cuda:0`；固定Debug样本问题为`Who is the actor in "Rings", "Roseanne", and "The Big Bang Theory"?`，264个输入Token生成22个新Token，模型原样输出合法Search Action `{"action":"search","query":"an actor in Rings, Roseanne, and The Big Bang Theory"}`。M3执行后BM25 Top-1返回`Johnny Galecki`及3条可见句子，搜索次数由0变1、剩余预算由3变2、Trajectory追加1步且保持活动状态。该结果只证明单步集成链路可用，不是答案准确率或Baseline指标。
- M4.1多步Runner新增5项测试：Fake Generator完成Search→Observation→Answer并验证第二轮Prompt确实含首轮Query、Evidence ID和句子原文；同时覆盖非法Action立即终止、零预算继续Search、`max_steps`保护性截停、非初始Trajectory和非法配置。新增测试与全量123项`unittest`全部通过，Python编译检查通过；本轮未调用GPU或真实模型。
- M4.1真实多步脚本编译、CLI和全量123项测试通过。物理GPU 0当时空闲约22.1 GiB；同一固定样本第1步264个输入Token生成22个Token并检索`Johnny Galecki`的3条句子，第2步563个输入Token生成37个Token，答案文本为`Johnny Galecki`，但Evidence数组错误使用文档ID`hpqa:v1:ad86c12601abd6413fbb`而非句子ID，M3返回`unknown_evidence`并以`INVALID_ACTION`终止。全轨迹2步、1次Search、剩余预算2，累计输入827、生成59、总计886 Token；这是链路成功但行为失败的真实开发样例，不是正确Answer Baseline结果。
- Prompt歧义修复后，Prompt/Runner定向10项测试和全量123项测试全部通过。相同模型revision、贪心解码、样本、Retriever与预算的真实复测中，第1步294个输入Token生成22个Token并检索同一`Johnny Galecki`文档；第2步581个输入Token生成67个Token，输出答案`Johnny Galecki`并引用已见的`:sent:1`和`:sent:2`，M3以`ANSWERED`正常终止。累计输入875、生成89、总计964 Token，比修复前增加78 Token；当前只验证引用合法性，尚未对该答案和证据计算HotpotQA EM/F1。
- M4.2 Direct LLM新增5项Fake Generator测试并全部通过：覆盖Question-only消息边界、原始输出保留与仅两端去空白、HotpotQA标准化复用、空输出错误、配置/Token/Payload及非法输入；Python编译和全量128项`unittest`通过。本轮未调用GPU或真实模型，当前没有Direct效果指标。
- M4.2真实Direct Smoke Test脚本编译、CLI和全量128项测试通过。物理GPU 0当时空闲约22.1 GiB；固定Debug第一条Question-only输入使用`direct_qa_v1`，63个输入Token生成4个Token，原始/预测答案均为`Johnny Galecki`，总Token 67。生成结束后连接Gold`Johnny Galecki`，单样本Answer EM=1、F1/Precision/Recall=1.0。该真实结果仅证明单条链路正确，不能外推为Direct平均准确率，也不能与Agent单条结果形成总体优劣结论。
- M4.2 Direct JSONL新增6项测试并全部通过：覆盖成功/空输出混合往返、中途迭代失败保留旧文件并清理临时文件、空行/损坏JSON/重复键准确行号、Token冗余字段篡改、重复`sample_id`、混合配置、空输入和错误类型；Python编译和全量134项`unittest`通过。本轮未调用GPU或生成新效果指标。
- M4.2 Direct批量核心新增5项Fake Generator测试并全部通过：覆盖同一Generator固定顺序复用、Question逐条隔离、成功/空输出混合、Gold按ID严格连接、EM/F1和Token聚合、无Gold汇总Payload，以及空/重复/错误输入和缺失/多余/空Gold；Python编译和全量139项`unittest`通过。本轮未调用GPU或生成新效果指标。
- M4.2真实Debug批量入口新增2项无GPU端到端测试：临时Parquet故意打乱行顺序后仍按Split Manifest固定顺序输出，同一Generator工厂只调用一次，Gold文本不进入预测/指标/汇总，并在模型加载前拒绝与实际贪心实现不符的采样配置；Python编译、CLI和全量141项`unittest`通过。
- 真实前10条Direct开发诊断在物理GPU 2上完全离线运行，进程只见1张逻辑`cuda:0`；10条均为有效非空输出，Answer EM=0.10、F1=0.23、Precision=0.25、Recall=0.216667，输入/生成/总Token为649/50/699，平均每题69.9。预测和指标文件各10行，严格JSONL回读、样本顺序、输出哈希及当前脚本哈希全部验证通过；预测SHA256为`6bb425dfff4e83d89164351d5e83bb84be3cc384b819759cd98263f5b46b0c1e`，指标SHA256为`2fd124c79abb1b61b952ab24669464de27967387067895e7228c73adf476d7f0`。该运行Git Commit为`c94ef55`但dirty，只是小样本开发诊断。
- 前10条人工快速核对首先发现1条指标解释边界：模型输出`Doug Liman`，Gold为`Douglas Eric "Doug`，得到EM=0、F1=0.4；该发现及其余9条随后均已纳入完整行为审计，后续Failure Analysis仍须区分真正事实错误与别名/标注形式不一致。
- 前10条完整行为审计已写入`reports/failure_cases/direct_debug_first10_v1_audit.md`：1条官方指标严格正确，1条语义正确但Gold文本形式异常，其余8条为明确最终答案错误；失败按候选筛选、人物属性、目标作品、同名实体、文档标题、节目人物交集、共演关系和专辑归属分类。工程检查全部满足并给出扩展200条的`Conditional GO`；由于只有10条且Git dirty，发布与简历使用仍为`NO-GO`。
- M4.2预检重构新增1项测试并把实验入口测试增至3项、全量测试增至142项且全部通过；测试确认预检恢复固定ID顺序、校验Parquet来源且不创建输出目录，原有Fake Generator批量运行和错误配置前置拒绝行为保持不变。
- 隐藏全部GPU执行真实`direct_debug_200_v1`预检通过：确认Debug样本数200，首尾ID为`5a712aae5542994082a3e610`/`5ae7ead355429952e35ea9e1`，Train文件数2，模型/revision/Prompt/max_new_tokens为固定值；配置、Raw Manifest和Split Manifest SHA256分别为`3e348cd4e2dfb4b7296a4a7ea19a1b014aa85ecd78631b563a6d62001a834784`、`00a64d51313e0d5221d823c4b4640f3ad269d536fd58aaf88d1ef3c09894c8cd`和`eaf4174ca0e10475236f31520a80fe720da8faced333c294b7d961bd41147229`。预检前后输出目录均不存在，本轮未加载Qwen或产生200条效果指标。
- 完整200条Direct开发诊断在物理GPU 3上运行通过：200条预测和指标严格回读、固定顺序、输出哈希、配置哈希及6个代码文件哈希全部一致；42条EM正确，23条部分F1，135条F1为0。生成Token min/P50/P90/max为2/4/7/64，总Token为51/68/89/148；仅样本`5ae2703e554299495565da71`达到64 Token上限并输出不完整解释文本，Gold为`Christmas Dove`，EM/F1为0。
- 200条分组诊断：bridge 157条，EM/F1为0.114650/0.171929；comparison 43条，为0.558140/0.619380。16条yes/no类答案EM/F1均为0.625，184条文本答案为0.173913/0.237099；comparison中的27条文本答案仍有EM/F1 0.518519/0.616049，因此题型差异不能完全由yes/no解释。easy/medium/hard的EM分别为0.18/0.237705/0.142857，固定开发集不均衡，不能据此声称难度表现单调。
- 200条输出SHA256：predictions=`5d8349e183b5a1ff7704abddd962e05b82271348f6ed65cbb5db368b5f93772d`，answer_metrics=`5d87b07e2e390f036dbd595bae971ce0bc83ad54d1f566f5754359f32df9133e`，summary=`a1ca98a322bfa016fb04511a196104ae10c1d09f77bdeea4e9043939a7933088`，run.log=`c1e44b3d19d5f5e74500984990b8c175d29dc9c62ccff7781a85ddc62bf13c55`。运行Commit为`c94ef55`但dirty，数字不得用于简历。
- Direct生成上限诊断新增2项测试并扩展既有实验测试：覆盖达到上限但答案仍正确、超过上限拒绝、批次计数、逐样本布尔字段及Summary字段；Direct相关21项和全量144项`unittest`全部通过。新代码隐藏GPU只读回放旧200条JSONL，得到`reached_generation_limit_count=1`，EM=0.21、F1=0.268130952381，与原开发诊断一致，输出文件未被改写。
- Fixed RAG单样本核心和Retrieved Context Token累计6项测试，Qwen生成接口增加1项Token计数测试：覆盖原问题固定且仅检索一次、Top-K信息边界、Gold/Supporting Facts/BM25分数不可见、Payload、空输出、0篇文档记0、同一Tokenizer关闭特殊Token、成本不重复相加，以及非法计数类型/范围与生成Token越界。Qwen/Fixed RAG定向10项及全量151项`unittest`全部通过，Python编译检查通过。固定revision真实`Qwen2Tokenizer`离线检查返回`list[int]`，人工Context关闭特殊Token后为12个Token，`real_tokenizer_count=PASS`；本轮未加载模型权重或产生Fixed RAG效果指标。
- `scripts/smoke_test_fixed_rag.py`编译、CLI、隐藏GPU预检和全量151项测试通过。预检固定样本`5a712aae5542994082a3e610`有10篇候选，Top-5为`Johnny Galecki`、`Rings (2017 film)`、`Sheldon Cooper`、`Young Sheldon`、`Kevin Sussman`，且`gold_loaded_before_generation=False`。
- 当前最终Fixed RAG Prompt在物理GPU 3（逻辑`cuda:0`）真实运行通过：一次原问题检索返回5篇/17句，2条Gold Evidence全部覆盖；Context/Input/Generated/Total Token为661/737/4/741，未达到生成上限。模型与Gold均为`Johnny Galecki`，Answer EM/F1/Precision/Recall均为1，且`gold_loaded_only_after_generation=True`。同一条Direct此前也是正确答案且总Token为67，因此这条配对样本显示固定检索没有带来答案增益却增加674 Total Token；不能外推总体Accuracy-Cost结论。
- Fixed RAG JSONL新增6项测试并全部通过：覆盖成功/空输出混合往返、中途迭代失败保护旧文件并清理临时文件、空行/损坏JSON/重复键/NaN准确行号、Total/Query/rank/Evidence ID/规范化答案篡改、重复样本、混合配置、空输入和错误类型。Python编译、定向6项及全量157项`unittest`通过；本轮隐藏GPU，未运行模型或产生新效果指标。
- Fixed RAG批量核心新增7项测试：覆盖逐题独立BM25索引、单Generator复用和固定顺序、Gold后连接、答案/检索/搜索/Token汇总、部分Gold证据覆盖、空输出、生成上限、语料错接、ID/顺序/Gold类型及Evidence边界。服务器定向7项和全量164项`unittest`全部通过；本轮未加载GPU模型、未写实验输出，也未产生新的效果指标。
- Fixed RAG Debug入口新增4项无GPU集成测试：使用临时Parquet、Manifest和无标签Corpus验证单Generator/逐题索引、固定Split顺序、跨题Context隔离、全部生成后才读取Gold、预测/指标/Summary无Gold答案复制、Corpus篡改和采样配置在模型加载前失败。定向4项及全量168项测试全部通过。
- 服务器真实前10条无GPU预检通过：固定首尾ID为`5a712aae5542994082a3e610`/`5a74c03055429974ef308c54`，10题各有10篇候选，第一条Top-5标题与单样本验收一致；Raw/Split/Corpus Manifest和Corpus SHA256均匹配，`gold_loaded_before_generation=False`，预检后输出目录仍不存在。本轮没有加载模型或产生效果指标。
- Fixed RAG前10条真实运行在物理GPU 3、单张逻辑`cuda:0`完成；严格回读10条预测与10条指标，样本顺序、配置、派生汇总和输出大小/哈希全部一致，`gold_loaded_only_after_generation=True`。预测/指标/Summary SHA256分别为`349af9ff19dbb7c1b5f55c376d90baa9a6ddc183ec5e4a78cd72b37904c61f77`、`401c74b77d800a41a3a826a74750a8585ac473a3b921d71bacd1219255de1d46`和`2f5f65c8bdeb5b51f78490e0e8e210b373fd05facf7e1cd2d70d9c569143706b`。该运行Commit为`c94ef55`且dirty，仅用于开发诊断。
- Fixed RAG预检新增1项“遍历全部样本”测试，入口定向5项和全量169项测试均通过。服务器隐藏GPU的真实200条预检固定首尾ID为`5a712aae5542994082a3e610`/`5ae7ead355429952e35ea9e1`，完成200次BM25预览；配置SHA256为`63c98fe640ac0d90f6b9a2fa9020af4fa44d8868a12e844bbcce41df0df42cb1`，Raw/Split/Corpus哈希全部匹配，`gold_loaded_before_generation=False`且目标输出目录前后均不存在。
- Fixed RAG完整200条在物理GPU 3真实运行并严格核验通过：预测/指标/Summary/run.log SHA256分别为`bc746b4b16b525474bec620787016eaf435c2c413e177f6dd4c393f27dbcd56b`、`b9a9383cc73dd287925cf32a69a00a402c6be95b8839af72294b9a8d2821859c`、`ab0ac80882fa9cf709efcb7d39506c7d1ef7b36d6456a34c007a420888509b7c`和`3f12331ac9973cfbf19652a0e2e4f58fc9d3b591ac901cefb2fe6a28a9af350d`。运行Commit为`c94ef55`且dirty，只用于开发诊断。
- Fixed 2-Step第二次Query协议新增7项测试：覆盖Prompt信息边界、原问题第一次检索约束、合法Search、重复Query不修补、底层Parser错误保留、Answer阶段违规和结果对象状态一致性；服务器隐藏GPU全量176项`unittest`均通过，用时0.460秒。此次测试未加载模型、未使用GPU、未产生Baseline效果指标。
- Fixed 2-Step Observation合并新增5项测试：覆盖两次结果无重复时的Search/Rank稳定顺序、跨搜索重复文档first-seen保留、相同Observation重复输入、两次空结果，以及非法输入；定向12项和服务器隐藏GPU全量181项`unittest`均通过，用时0.434秒。本轮没有加载模型、使用GPU或产生实验指标。
- Fixed 2-Step最终Answer Prompt新增4项测试：覆盖搜索来源/原排名渲染、重复文档只出现一次、与Fixed RAG共用Reader指令、两个Query可见、内部ID/分数/Gold不可见、空Context占位、确定性和输入边界；定向16项及服务器隐藏GPU全量185项`unittest`均通过，用时0.408秒。本轮未加载模型、使用GPU或生成Baseline效果指标。
- Fixed 2-Step成功路径新增3项测试：事件日志精确验证两次检索/两次生成及两次Context计数顺序，检查两个Prompt的信息演进、分阶段与总Token、配置Payload、答案标准化，以及重复Query/重复文档诊断；另验证非法配置和Context Token超过对应完整输入时拒绝结果。定向19项及服务器隐藏GPU全量188项`unittest`均通过，用时0.449秒。本轮没有加载真实模型、使用GPU或生成效果指标。
- Fixed 2-Step错误路径新增4项测试：非法JSON保留底层`invalid_json`并在1次搜索后停止，Query阶段合法Answer记专门错误且不提前成功，空最终答案保留2次搜索与全部148个测试Token，Retriever异常继续上抛；定向23项及服务器隐藏GPU全量192项`unittest`均通过，用时0.408秒。本轮未加载真实模型、使用GPU或产生效果指标。
- Fixed 2-Step版本化Payload在既有成功、非法Query和空答案测试中完成覆盖：核对两次检索/合并引用/Parser错误/总体错误/分阶段与总Token字段，标准JSON编码通过，序列化文本不含`gold`或`supporting_facts`；服务器定向23项和隐藏GPU全量192项测试通过，用时0.409秒。本轮未执行文件写入、真实模型或GPU。
- Fixed 2-Step严格Payload恢复新增4项测试：成功、Query失败和空答案结果均完成对象→Payload→对象无损往返；错误schema/方法/未知字段、伪造Evidence ID、动作与原始输出不一致、布尔Token数，以及篡改Search Calls、合并引用、文档诊断和Token总数均被拒绝。服务器定向4项和全量196项`unittest`通过，全量用时0.461秒；本轮未执行JSONL文件I/O、真实模型或GPU。
- Fixed 2-Step JSONL新增4项文件测试：成功、Query失败和空答案三条混合结果可原子写入并流式无损回读；模拟第二条前生成失败、空输入、非法元素、重复ID和混合配置均不会覆盖旧文件且无临时文件残留；空行、损坏JSON、重复字段、NaN及无效Payload均报告准确第2行。服务器定向8项全部通过（0.011秒），全量200项`unittest`通过（0.506秒）；本轮未加载模型、使用GPU或产生效果指标。
- Fixed 2-Step单样本无GPU预检在服务器固定第一条Debug样本`5a712aae5542994082a3e610`通过：问题为`Who is the actor in "Rings", "Roseanne", and "The Big Bang Theory"?`，候选文档10篇，原问题BM25 Top-5依次为`Johnny Galecki`、`Rings (2017 film)`、`Sheldon Cooper`、`Young Sheldon`、`Kevin Sussman`，第二次Query Prompt角色为`system/user`。运行明确隐藏GPU、未加载模型、未读Gold、未写输出；脚本编译和无副作用导入通过，服务器全量200项测试通过（0.464秒）。
- Fixed 2-Step首次真实Qwen运行在物理GPU 0完成：Query Prompt v1输出含未转义标题引号的非法JSON，严格记为`second_query_action_parse_error/invalid_json`，实际Search Calls=1、Total Token=881；v2加入抽象转义说明后仍生成相同非法结构，Search Calls=1、Total Token=948。两次均正确停止而未生成答案，预测严格落盘回读，Answer EM/F1为0但首次检索Document Recall/Evidence Coverage均为1。
- Query Prompt v3的真实复测同样在物理GPU 0完成：生成合法第二Query `Johnny Galecki roles`，第二次Top-5与第一次重复4篇，合并后6篇唯一文档；最终答案`Johnny Galecki`，Answer EM/F1和Document Recall/Evidence Coverage均为1，Search Calls=2，分阶段Context/Query Input/Query Generated/Answer Input/Answer Generated为661/947/13/882/4，总Token=1,846。预测JSONL为9,841字节，SHA256=`1092e7f23fc0a9bcc28ac0b3547e6aaf2ca0fe3d97c868f9225a6961cc0ea75e`，严格回读一致且递归字段检查无Gold/Supporting Facts键。该结果来自dirty工作区单样本开发Smoke Test，不是正式指标。
- 缓存核对显示用户级 Datasets 目录原有约 4.3 GiB 其他 JSON 缓存；本次 HotpotQA Hub 缓存仅约 36 KiB 元数据，未下载约 342.60 MiB 的完整 Distractor Parquet；
- `AGENTS.md`、`PROJECT.md`、`PROGRESS.md` 和 `README.md` 的学习型协作原则已完成一致性检查；
- 当前已有指标单测、200题Debug Retriever/Baseline诊断、正式SFT监督Loss/重载结果及500题Internal Validation自由生成SFT/ReAct对照；尚无GRPO或官方Test结果，不把当前阶段结果作为最终简历性能数字；
- 当前已保存并验收正式SFT LoRA Adapter（`outputs/training/sft_lora_train_v1/adapter/`），作为B4与M6起点；此前工程过拟合Adapter也保留。尚无GRPO Checkpoint或项目最终模型。

## 10. 重要文件与运行命令

M5自由生成入口与交接：`src/budgetrag/agents/qwen.py`、`scripts/evaluate_sft_agent.py`、`configs/evaluation/sft_validation_v1.json`、`tests/test_evaluate_sft_agent.py`、`reports/sft/m5_sft_acceptance_v1.md`。完整评价目录`outputs/evaluation/m5_validation_v1/`已在本地与服务器保存；复现命令和非覆盖约束见阶段报告。不要重复已完成训练、finalize、500题评价或merge命令。

本轮正式SFT关键文件：`configs/training/sft_lora_train_v1.json`、`scripts/run_sft_lora_train.py`、两份`data/manifests/sft_heuristic_gold_v1_{train_first3000,validation_first500}_top3_4k.json`。服务器正式产物在`outputs/training/sft_lora_train_v1/`；本地同目录仅取回`summary.json`、`trainer/trainer_state.json`和`validation_reload_losses.jsonl`，Adapter本体仍在服务器。

正式训练的已完成运行记录（输出已存在，不要直接重跑；后续新实验必须新配置/目录并重新选卡）：

```bash
CUDA_VISIBLE_DEVICES=0,1,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src torchrun --standalone --nproc-per-node=3 scripts/run_sft_lora_train.py --source-git-commit 1481fcd7f5610afe1d7d991bbc3dfdc0f7357aca
```

恢复归档的已完成运行记录（staging已归档，当前不能再次运行）：

```bash
CUDA_VISIBLE_DEVICES=0,1,3 BUDGETRAG_TRAINING_GPUS=0,1,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src torchrun --standalone --nproc-per-node=3 scripts/run_sft_lora_train.py --source-git-commit 1481fcd7f5610afe1d7d991bbc3dfdc0f7357aca --finalize-staging
```

重要文件：

- `AGENTS.md`：Codex 项目级工作规则；
- `PROJECT.md`：稳定的项目定义、技术路线、范围和成功标准；
- `PROGRESS.md`：动态状态、决定、阻塞和下一步；
- `README.md`：面向 GitHub 访问者的公开概览。
- `pyproject.toml`：Python 项目元数据、构建后端、版本约束和基础依赖声明。
- `src/budgetrag/__init__.py`：最小 Python 导入包入口。
- `scripts/check_environment.py`：已完成验收的可重复环境检查脚本。
- `scripts/smoke_test_qwen.py`：固定模型 revision 的离线 Tokenizer、单卡权重加载和确定性生成 Smoke Test。
- `scripts/inspect_hotpotqa.py`：固定版本、流式读取 HotpotQA Distractor Validation 第一条样本的最小检查脚本。
- `data/manifests/hotpotqa_distractor_1908d6af.json`：固定 revision 原始 Parquet 的来源、路径、哈希、大小和行数清单。
- `src/budgetrag/datasets/splits.py`：确定性四分法的纯函数实现。
- `tests/test_splits.py`：划分确定性、互斥性、覆盖性与非法输入的单元测试。
- `scripts/create_hotpotqa_splits.py`：读取真实 Parquet 并调用纯函数生成固定划分 Manifest 的 I/O 脚本。
- `data/manifests/hotpotqa_distractor_splits_v1.json`：四组数量、来源规则、ID 摘要、类型/难度统计及 Debug/Validation 显式 ID 清单。
- `src/budgetrag/evaluation/answer_metrics.py`：HotpotQA 答案标准化、Exact Match 与 Token-level F1/Precision/Recall 纯函数。
- `tests/test_answer_metrics.py`：答案标准化、EM 和 F1 的人工边界样例单元测试。
- `src/budgetrag/evaluation/evidence_metrics.py`：句子级 Supporting Fact EM/Precision/Recall/F1 纯函数。
- `tests/test_evidence_metrics.py`：Evidence 完全匹配、漏检、多检、空集合、去重和严格 ID 匹配测试。
- `src/budgetrag/retrieval/corpus.py`：段落级 `DocumentRecord`、句子级 `Evidence ID`、版本化稳定 ID 和单题 Context 聚合函数。
- `tests/test_corpus.py`：稳定 ID 固定值、内容变化、Evidence 映射、JSON 序列化、索引文本、单题聚合与非法输入测试。
- `scripts/build_debug_corpus.py`：从固定 Manifest/Parquet 构建无答案泄漏的按题 Debug JSONL，并验证 Gold Evidence 映射。
- `data/manifests/hotpotqa_debug_corpus_v1.json`：Debug 语料来源、ID规则、输出路径/哈希和真实统计；实际 JSONL 位于服务器 Git 忽略目录。
- `src/budgetrag/retrieval/bm25.py`：确定性Tokenizer、单题内存BM25评分和 `search(query, top_k)`。
- `tests/test_bm25.py`：Tokenizer、TF/IDF/长度归一化行为、确定排序、Top-K与非法参数测试。
- `src/budgetrag/evaluation/retrieval_metrics.py`：单样本Document Recall、Gold Evidence Coverage和全Gold覆盖诊断。
- `tests/test_retrieval_metrics.py`：Retriever指标完全/部分/零覆盖、严格句号、去重和空Gold测试。
- `src/budgetrag/environment/actions.py`：不可变Search/Answer内部动作、字段基础约束和确定性JSON序列化。
- `tests/test_actions.py`：动作不可变性、空Evidence、Parser/Environment职责边界、非法值和序列化测试。
- `src/budgetrag/environment/action_parser.py`：严格JSON解码、精确字段校验、稳定错误分类和可信动作转换。
- `tests/test_action_parser.py`：合法动作与各类非法模型文本的Parser边界测试。
- `src/budgetrag/environment/episode.py`：不可变Episode State、剩余搜索预算、已见Evidence和终止原因约束。
- `tests/test_episode.py`：预算边界、状态一致性、引用合法性和终止状态测试。
- `src/budgetrag/environment/observation.py`：把BM25结果转换成无标签泄漏的不可变Search Observation。
- `tests/test_observation.py`：真实BM25转换、Evidence可见集合、深复制隔离和Observation一致性测试。
- `src/budgetrag/environment/transitions.py`：合法Search的BM25调用、Observation构造，以及合法Answer的Evidence验证和原子状态转移。
- `tests/test_transitions.py`：Search/Answer成功路径、状态不可变、Evidence合并/引用去重及预算/终止前置条件测试。
- `src/budgetrag/environment/loop.py`：原始模型文本到Parser、Search/Answer转移和错误终态的统一单步入口。
- `tests/test_loop.py`：完整手工Agent Loop及Parser失败、伪造Evidence、超预算和零预算行为测试。
- `src/budgetrag/agents/prompting.py`：把活动Trajectory确定性渲染为Qwen Agent的System/User消息，声明动作协议并展示预算、历史和可见Evidence。
- `tests/test_agent_prompting.py`：Agent Prompt初始/搜索后状态、信息边界、确定性、零预算及终止轨迹测试。
- `src/budgetrag/agents/qwen.py`：固定revision Qwen的单设备加载、Chat Template、确定性生成、新Token切片、Token成本结果和无特殊标记的普通文本Token计数。
- `tests/test_qwen_generator.py`：生成接口切片/计数、参数校验，以及固定模型加载参数的无GPU单元测试。
- `src/budgetrag/agents/runner.py`：模型与Environment的多步交互循环、双重停止机制和逐步Token成本汇总。
- `tests/test_agent_runner.py`：Fake Generator下的多步Prompt反馈、终止条件、步骤上限、Token累计和输入边界测试。
- `src/budgetrag/baselines/react.py`：ReAct v1公平配置、统一Agent Loop单样本入口，以及从真实Trajectory派生答案、失败、动态搜索/重复行为和Token的结果包装。
- `src/budgetrag/baselines/react_jsonl.py`：从不可信Payload严格恢复ReAct配置、Trajectory、逐步Generation、Loop与结果对象，通过规范Payload回比拒绝嵌套和冗余字段篡改，并提供原子JSONL写入与带行号流式读取。
- `src/budgetrag/baselines/react_batch.py`：ReAct无Gold批量输入、单Generator复用、逐题独立BM25/状态、动态行为/成本汇总，以及严格Gold后连接的Answer、检索覆盖和最终引用Evidence评价。
- `configs/evaluation/react_debug_first10_v1.json`：固定Debug前10条、BM25 Top-5、动态Search预算、Qwen revision、ReAct Prompt、生成上限和输出目录的开发配置。
- `configs/evaluation/react_debug_200_v1.json`：与前10条同算法参数的完整200条ReAct开发配置，使用独立输出目录。
- `configs/evaluation/react_debug_200_clean_v1.json`：与原ReAct 200条算法/数据/模型字段一致、使用独立运行名和输出目录的干净重跑配置。
- `reports/tables/react_debug_200_v1_development.md`：ReAct 200条完整性、动态行为、Retriever/Answer/Citation分层诊断，以及四Baseline Accuracy-Cost配对分析。
- `reports/tables/react_debug_200_clean_v1.md`：ReAct干净重跑的定义、动态行为、Answer/Retrieval/Citation Evidence、四Baseline Accuracy-Cost对比、GPU映射、输出哈希和严格审计报告。
- `reports/tables/m4_debug_baseline_acceptance_v1.md`：M4四个干净Baseline的统一结果表、Accuracy-Cost前沿、证据分层、逐样本配对、验收清单和进入M5的Go结论。
- `reports/sft/sft_trajectory_schema_v1.md`：M5.1 Canonical Trajectory、单步Decision Example、Loss Mask、Gold/Split边界、过滤条件和合成两跳示例设计。
- `reports/sft/heuristic_gold_v1_real_sample_audit.md`：M5.2真实Train Bridge/Comparison样本的不同搜索次数、信息来源、BM25覆盖、停止条件、Answer/Evidence指标、Trajectory回放和SFT前处理审计。
- `scripts/audit_heuristic_boundaries.py`：按固定Train顺序只读扫描Bridge/Comparison原问题Top-K证据边界，输出代表性反例，不写训练数据。
- `src/budgetrag/training/sft_schema.py`：Canonical SFT来源、正向轨迹约束、确定性内容ID、稳定Payload与严格恢复。
- `tests/test_sft_schema.py`：Canonical SFT合法路径、零搜索、来源/Split、失败轨迹、规范Action、篡改和往返测试。
- `src/budgetrag/training/sft_examples.py`：从Canonical轨迹派生无未来信息泄漏的逐步Decision Example、推理同源消息和规范Action目标。
- `tests/test_sft_examples.py`：前缀长度、可见信息边界、目标序列化、来源继承、确定性、零搜索和非法位置测试。
- `src/budgetrag/training/sft_tokenization.py`：真实Chat Template前缀差分、可配置长度边界、Action+EOS监督和Assistant-only Labels构造；SFT v1调用上限为4K。
- `tests/test_sft_tokenization.py`：Loss Mask、EOS后模板Token、超长拒绝、模板漂移、EOS边界和Tokenizer返回类型测试。
- `src/budgetrag/training/sft_dataset.py`：严格流式组合JSONL读取、逐动作展开和Tokenization，保留定位元数据并提供未Padding模型字段副本。
- `tests/test_sft_dataset.py`：轨迹/动作顺序、惰性读取、Assistant-only Labels、字段副本、Split/参数和带位置失败测试。
- `src/budgetrag/training/sft_collator.py`：按当前Batch最大长度执行右侧动态Padding，分别使用Tokenizer PAD、Attention 0和Label `-100`。
- `tests/test_sft_collator.py`：不等长样本、监督数量、空Batch、Pad ID和字段对齐边界测试。
- `scripts/smoke_test_sft_batch.py`：从真实SFT Manifest和JSONL连接流式加载、Qwen Tokenizer与Collator的无模型只读验收入口。
- `configs/training/sft_lora_smoke_v1.json`：单卡BF16 LoRA 4K Smoke的模型、数据、Adapter、优化和无Checkpoint约束。
- `scripts/smoke_test_lora_sft.py`：严格预检后使用最长真实SFT样本执行一次LoRA前向、反向、梯度裁剪和参数更新，并记录峰值显存。
- `src/budgetrag/training/lora_trainer.py`：可独立测试的平均梯度累积、单次Optimizer更新和固定批次Eval Loss核心。
- `tests/test_lora_trainer.py`：用可人工计算的Toy模型验证Loss缩放、平均梯度、一次更新、评价模式和错误边界。
- `configs/training/sft_lora_overfit_v1.json`：固定8项、累积8项、5次Optimizer更新和事务输出目录的工程过拟合配置。
- `scripts/run_sft_lora_overfit.py`：真实小子集多步训练、JSONL日志、Adapter保存、释放后重新加载、Loss一致性和目录级发布入口。
- 服务器`outputs/training/sft_lora_overfit_v1/`：工程过拟合Adapter、逐步日志、resolved config与Summary；Git忽略且不是正式SFT Checkpoint。
- `src/budgetrag/training/sft_quality.py`：Canonical启发式轨迹的Answer/Evidence、Query来源/重复、真实Token和可配置长度入库过滤，以及结构化拒绝结果。
- `tests/test_sft_quality.py`：质量通过、答案/证据不匹配、首Query、无来源/重复Query、超长拒绝和模板错误传播测试。
- `src/budgetrag/training/sft_batch.py`：顺序组合单条构造与质量过滤，一次返回已接受Canonical轨迹及同源轻量Outcome/Summary，并固定SFT v1 Top-K=3、4K默认值。
- `tests/test_sft_batch.py`：一次/两次Search接受、构造/质量拒绝分层、Canonical轨迹顺序与Summary一致性、Token统计、模板错误传播和批次输入边界测试。
- `src/budgetrag/training/sft_jsonl.py`：同Split Canonical SFT轨迹的原子JSONL写入、严格流式恢复、双重去重和期望Split检查。
- `tests/test_sft_jsonl.py`：正常往返、中断/空写保护、重复轨迹/样本、Split混用、严格JSON、Payload篡改和准确行号测试。
- `scripts/preflight_heuristic_sft_train.py`：校验固定数据来源与Train顺序；默认只读汇总，显式输出时构造并无覆盖发布Canonical JSONL，Manifest模式重新构造并核对现有JSONL后无覆盖发布可追溯记录。
- `tests/test_preflight_heuristic_sft_train.py`：固定Train前缀、Manifest/Parquet完整性、默认只读、数据/Manifest受控发布、防覆盖、路径限制、重构一致性、回读失败清理和Tokenizer边界测试。
- `data/manifests/sft_heuristic_gold_v1_train_first200_top3_4k.json`：首个真实SFT Smoke数据的来源、选择范围、构造参数、生成提交、接受/拒绝统计及JSONL大小和SHA256；纳入Git。
- 服务器`data/processed/sft/heuristic_gold_v1/train_first200_top3_4k.jsonl`：首个真实Train SFT Smoke Test数据，保存169条Canonical Trajectory，可派生407个Decision Example；受Git忽略，以SHA256和后续Manifest追溯。
- `src/budgetrag/training/heuristic_builder.py`：`heuristic_gold_v1`原问题Search、Gold后连接、一次/两次Search成功路径、带span/步骤/Evidence来源的第二Query候选及稳定拒绝结果。
- `tests/test_heuristic_builder.py`：一次/两次Search成功与失败、Evidence合并、首次检索隔离、Question/Observation候选来源、无/多候选、ungrounded和预算边界测试。
- `scripts/run_react_debug_baseline.py`：ReAct配置/Manifest/无Gold输入准备、逐题预检、单Generator动态批量、Gold后连接评价和目录级事务输出的统一入口。
- `tests/test_react_baseline.py`：ReAct立即Answer、搜索后Answer、重复搜索、非法动作、预算耗尽和公平配置边界的Fake测试。
- `tests/test_react_jsonl.py`：ReAct成功/失败/超预算结果恢复往返、schema/类型/Evidence ID/终止原因/冗余字段篡改，以及原子失败安全、损坏行、重复样本和混合配置测试。
- `tests/test_react_batch.py`：ReAct批次顺序、动态生成次数、跨题隔离、失败保留、行为/Token汇总、三层质量评价、Gold/语料错配和无标签Summary测试。
- `tests/test_run_react_debug_baseline.py`：临时真实数据上的固定顺序/全样本预检，以及动态Fake调用、Gold时序、严格输出回读、故障清理和防覆盖测试。
- `src/budgetrag/baselines/direct.py`：Question-only Direct Prompt、固定配置、逐样本预测Schema、空输出错误和单条生成入口。
- `tests/test_direct_baseline.py`：Direct输入边界、无启发式答案修补、标准化、Token/配置Payload和错误测试。
- `src/budgetrag/baselines/fixed_rag.py`：原问题固定一次检索、Top-K Context Prompt、无Gold逐样本检索/预测Schema和单条生成入口。
- `tests/test_fixed_rag.py`：Fixed RAG固定Query/一次检索、Top-K信息边界、Payload、空输出和非法输入的Fake测试。
- `src/budgetrag/baselines/fixed_2step.py`：Fixed 2-Step双阶段Prompt、阶段约束Parser、稳定去重上下文、统一单样本成功/失败控制流、配置、实际搜索与分阶段Token结果，以及不含Gold的版本化Payload。
- `src/budgetrag/baselines/fixed_2step_jsonl.py`：从不可信Payload严格恢复Fixed 2-Step结果，原子JSONL写入、流式严格读取，以及ID/配置/行号与损坏输入检查。
- `src/budgetrag/baselines/fixed_2step_batch.py`：无Gold批量输入、逐题独立BM25、单Generator复用、预测侧成本/错误汇总，以及严格生成后Gold连接的Answer/Retrieval批量评价。
- `tests/test_fixed_2step.py`：第二次Query、Observation合并、最终Reader Prompt、成功调用顺序、成本/重复诊断，以及非法Query、提前Answer、空答案和基础设施异常边界测试。
- `tests/test_fixed_2step_jsonl.py`：成功/失败对象与文件往返、原子失败安全、损坏/重复JSON、未知字段、嵌套不一致、冗余值篡改、重复样本和混合配置测试。
- `tests/test_fixed_2step_batch.py`：批次顺序、候选池隔离、错误保留、实际成本/Token汇总、Gold后连接、失败样本评价、Summary信息边界和错配输入测试。
- `configs/evaluation/fixed_2step_debug_first10_v1.json`：固定Debug前10条、两阶段检索策略、BM25 Top-5、双Prompt版本、双生成上限、模型revision和输出目录的开发配置。
- `configs/evaluation/fixed_2step_debug_200_v1.json`：与前10条同算法参数的完整200条Fixed 2-Step开发配置，使用独立输出目录。
- `configs/evaluation/fixed_2step_debug_200_clean_v1.json`：与原Fixed 2-Step 200条算法/数据/模型字段一致、使用独立运行名和输出目录的干净重跑配置。
- `scripts/run_fixed_2step_debug_baseline.py`：Fixed 2-Step批量配置/数据准备、无GPU预检、单Generator无Gold生成、严格Gold后连接评价、可追溯Summary和目录级事务输出的统一入口。
- `tests/test_run_fixed_2step_debug_baseline.py`：临时真实文件上的预检、固定顺序、Gold读取时序、成功/Query错误混合批次、指标/成本、完整目录发布、故障清理和防覆盖测试。
- `src/budgetrag/baselines/fixed_rag_jsonl.py`：Fixed RAG嵌套Payload严格恢复、原子JSONL写入和带行号流式读取。
- `tests/test_fixed_rag_jsonl.py`：Fixed RAG结果正常往返、失败安全、损坏/篡改、重复样本和混合配置测试。
- `src/budgetrag/baselines/fixed_rag_batch.py`：无Gold批量输入、逐题独立BM25、单Generator复用，以及生成后Answer/Retriever/搜索与Token汇总。
- `tests/test_fixed_rag_batch.py`：批次顺序、候选池隔离、Gold后连接、部分证据覆盖、成本汇总和错误连接边界测试。
- `configs/evaluation/fixed_rag_debug_first10_v1.json`：固定Debug前10条、BM25 Top-5、Qwen revision、Prompt、贪心生成长度和输出目录的Fixed RAG配置。
- `configs/evaluation/fixed_rag_debug_200_v1.json`：与前10条同算法参数的完整200条Fixed RAG配置，使用独立输出目录。
- `configs/evaluation/fixed_rag_debug_200_clean_v1.json`：与原Fixed RAG 200条算法/数据/模型字段一致、使用独立运行名和输出目录的干净重跑配置。
- `scripts/run_fixed_rag_debug_baseline.py`：无GPU/无Gold预检，以及一次加载Qwen、逐题BM25、批量生成、生成后Gold评价和可追溯结果保存入口。
- `tests/test_run_fixed_rag_debug_baseline.py`：临时真实文件上的Gold读取时序、跨题隔离、预检无写入和模型加载前失败测试。
- `reports/failure_cases/fixed_rag_debug_first10_v1_audit.md`：Fixed前10条完整性、Answer/Retrieval/Token结果、与Direct逐样本配对，以及Over-search、Under-search和Reader失败审计。
- `reports/failure_cases/fixed_2step_debug_first10_v1_audit.md`：Fixed 2-Step前10条完整性、第二Query/重复文档诊断、与Direct/Fixed RAG配对，以及检索增益未转化和Reader退化案例。
- `reports/tables/fixed_rag_debug_200_v1_development.md`：Fixed 200条完整性、Answer/Retrieval/Token结果、分组统计、Direct配对类别、5条检索负收益反例和Accuracy-Cost解释。
- `reports/tables/fixed_rag_debug_200_clean_v1.md`：Fixed RAG干净重跑的定义、固定配置、效果/检索/Token、Direct对比、GPU映射、输出哈希和严格审计报告。
- `reports/tables/fixed_2step_debug_200_v1_development.md`：Fixed 2-Step 200条完整性、三Baseline Accuracy-Cost、配对纠错/退化、Retriever转化率、重复文档和代表性失败分析。
- `reports/tables/fixed_2step_debug_200_clean_v1.md`：Fixed 2-Step干净重跑的定义、两阶段数据流、效果/检索/分阶段Token、三Baseline对比、GPU映射、输出哈希和严格审计报告。
- 服务器 `outputs/baselines/fixed_rag_debug_200_v1/`：`predictions.jsonl`、`answer_retrieval_metrics.jsonl`、`summary.json`和`run.log`；属于Git忽略的完整200条dirty工作区开发输出。
- 服务器 `outputs/baselines/fixed_rag_debug_200_clean_v1/`：干净提交`a56e4b5`产生的Fixed RAG非覆盖式重跑输出，包含200条预测/指标、Summary和GPU运行日志。
- 服务器 `outputs/baselines/fixed_2step_debug_first10_v1/`：`predictions.jsonl`、`answer_retrieval_metrics.jsonl`和`summary.json`；属于Git忽略的前10条dirty工作区开发诊断输出。
- 服务器 `outputs/baselines/fixed_2step_debug_200_v1/`：`predictions.jsonl`、`answer_retrieval_metrics.jsonl`和`summary.json`；属于Git忽略的完整200条dirty工作区开发诊断输出。
- 服务器 `outputs/baselines/fixed_2step_debug_200_clean_v1/`：干净提交`ee815db`产生的Fixed 2-Step非覆盖式重跑输出，包含200条预测/指标、Summary和GPU运行日志。
- 服务器 `outputs/baselines/react_debug_200_v1/`：`predictions.jsonl`、`answer_retrieval_evidence_metrics.jsonl`、`summary.json`和`run.log`；属于Git忽略的完整200条dirty工作区开发诊断输出。
- 服务器 `outputs/baselines/react_debug_200_clean_v1/`：干净提交`664a25b`产生的ReAct非覆盖式重跑输出，包含200条完整动态轨迹、逐样本Answer/Retrieval/Citation Evidence指标、Summary和GPU运行日志。
- `scripts/smoke_test_fixed_rag.py`：固定Debug单样本的无GPU预检、真实BM25 + Qwen生成，以及严格生成后Gold Answer/Retriever覆盖评价入口。
- `scripts/smoke_test_fixed_2step.py`：固定Debug单样本无GPU预检，以及一次加载Qwen完成第二Query/第二检索/最终答案、无Gold预测原子落盘回读和严格Gold后连接评价的真实入口。
- `src/budgetrag/baselines/direct_jsonl.py`：Direct预测Payload严格恢复、配置/样本一致性、原子JSONL写入和带行号流式读取。
- `tests/test_direct_baseline_jsonl.py`：正常/错误结果往返、原子失败安全、损坏/篡改输入、重复样本、混合配置和类型边界测试。
- `src/budgetrag/baselines/direct_batch.py`：Question-only批量输入、同一Generator顺序生成、Gold后连接逐样本指标及批次Answer/Token汇总。
- `tests/test_direct_baseline_batch.py`：模型实例复用、固定顺序、Gold ID连接、空输出计分、指标/Token汇总和输入边界测试。
- `configs/evaluation/direct_debug_first10_v1.json`：固定Debug前10条、Qwen revision、Prompt、贪心生成长度和输出目录的真实Direct开发诊断配置。
- `configs/evaluation/direct_debug_200_v1.json`：固定完整200条Debug、Qwen revision、Prompt、贪心生成长度和独立输出目录的Direct配置。
- `configs/evaluation/direct_debug_200_clean_v1.json`：与原Direct 200条算法/数据/模型字段一致、使用独立运行名和输出目录的干净重跑配置。
- `reports/tables/direct_debug_200_clean_v1.md`：Direct干净重跑的定义、固定配置、效果/Token、GPU映射、输出哈希和严格审计报告。
- `scripts/run_direct_debug_baseline.py`：无GPU预检，以及一次加载Qwen、按固定ID顺序批量生成、生成后连接Gold并保存预测/指标/来源/汇总的统一实验入口。
- `tests/test_run_direct_debug_baseline.py`：临时Parquet上的预检无写入、顺序、单实例复用、Gold隔离和配置失败前置测试。
- `reports/failure_cases/direct_debug_first10_v1_audit.md`：前10条Prediction/Gold/Supporting Facts逐样本行为诊断、指标解释边界及完整200条Go/No-Go结论。
- `reports/tables/direct_debug_200_v1_development.md`：完整200条Direct开发诊断的总体/分组指标、Token分布、输出哈希、生成上限案例和解释边界。
- `scripts/smoke_test_direct_baseline.py`：固定Debug单样本的真实Question-only生成与生成后Gold Answer EM/F1验收入口。
- `scripts/smoke_test_agent_step.py`：用一条固定Debug样本验收真实Qwen、M3 Environment和Trajectory的一步或多步连接；默认`max_steps=1`保留单步入口，显式增大后逐步输出动作、检索、预算、停止原因和Token，不读取Gold Answer或Supporting Facts。
- `src/budgetrag/trajectories/schema.py`：连续Trajectory验证、版本化Payload和确定性JSON序列化。
- `src/budgetrag/trajectories/serialization.py`：从不可信Payload严格重建Trajectory及嵌套领域对象，并执行跨字段一致性检查。
- `src/budgetrag/trajectories/jsonl.py`：Trajectory的同目录临时文件原子写入、严格逐行流式读取和带行号错误报告。
- `tests/test_trajectory_jsonl.py`：JSONL正常往返、错误输入和写入中断安全性测试。
- `tests/test_trajectory.py`：完整轨迹、Evidence原文追溯、连续性、不可变追加和稳定JSON测试。
- `configs/retriever/bm25_debug_original_question_v1.json`：固定原问题Query、K=1～5、BM25参数、Oracle诊断和输出目录。
- `configs/retriever/bm25_debug_original_question_clean_v1.json`：与M2原配置算法字段一致、使用独立运行名和输出目录的干净重跑配置。
- `reports/tables/bm25_debug_original_question_clean_v1.md`：M2干净重跑的固定条件、质量指标、确定性、输出哈希和适用边界报告。
- `scripts/evaluate_debug_retriever.py`：生成逐样本完整排名、K前缀指标、Miss文件、延迟、Oracle Gold标题诊断和可追溯汇总。
- 服务器 `outputs/retrieval/bm25_debug_original_question_v1/`：`summary.json`、`per_sample.jsonl`和`misses_at_5.jsonl`；属于Git忽略的开发输出。
- 服务器 `outputs/retrieval/bm25_debug_original_question_clean_v1/`：干净提交`591d420`产生的非覆盖式M2重跑输出，含200条逐样本结果、47条Top-5 Miss和可追溯Summary。
- 服务器 `outputs/baselines/direct_debug_first10_v1/`：`predictions.jsonl`、`answer_metrics.jsonl`和`summary.json`；属于Git忽略的10条开发诊断输出。
- 服务器 `outputs/baselines/direct_debug_200_v1/`：`predictions.jsonl`、`answer_metrics.jsonl`、`summary.json`和`run.log`；属于Git忽略的完整200条dirty工作区开发输出。
- 服务器 `outputs/baselines/direct_debug_200_clean_v1/`：干净提交`673fe94`产生的Direct非覆盖式重跑输出，包含200条预测/指标、Summary和GPU运行日志。

当前可用的只读检查命令：

```powershell
git status --short --branch
git log -5 --oneline --decorate
nvidia-smi
conda info --envs
powershell -ExecutionPolicy Bypass -File remote-ssh-servers\scripts\remote_ssh.ps1 status
powershell -ExecutionPolicy Bypass -File remote-ssh-servers\scripts\remote_ssh.ps1 inspect
```

当前服务器同步命令（会修改服务器项目目录，运行前必须先检查 Git 状态）：

```powershell
powershell -ExecutionPolicy Bypass -File remote-ssh-servers\scripts\remote_ssh.ps1 sync -LocalPath D:\Codex\BudgetRAG-RL
```

当前 editable install 命令：

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

当前环境信息脚本命令：

```bash
python scripts/check_environment.py
```

当前 Qwen 单卡离线生成检查命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python scripts/smoke_test_qwen.py
```

当前真实模型单步Agent闭环命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_agent_step.py --top-k 1 --max-search-calls 3 --max-steps 1 --max-new-tokens 128
```

当前真实模型多步Agent闭环命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_agent_step.py --top-k 1 --max-search-calls 3 --max-steps 4 --max-new-tokens 128
```

当前真实Direct LLM单样本命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_direct_baseline.py --max-new-tokens 64
```

当前Fixed RAG单样本无GPU预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/smoke_test_fixed_rag.py --top-k 5 --max-new-tokens 64 --validate-only
```

当前真实Fixed RAG单样本命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_fixed_rag.py --top-k 5 --max-new-tokens 64
```

当前Fixed 2-Step单样本无GPU预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/smoke_test_fixed_2step.py --top-k 5 --query-max-new-tokens 64 --answer-max-new-tokens 64 --validate-only
```

当前Fixed 2-Step单样本真实命令（物理卡号必须按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_fixed_2step.py --top-k 5 --query-max-new-tokens 64 --answer-max-new-tokens 64
```

当前Fixed 2-Step前10条无GPU、无Gold预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_fixed_2step_debug_baseline.py --validate-only
```

当前ReAct前10条无GPU、无Gold、无Retriever调用预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_react_debug_baseline.py --validate-only
```

当前ReAct前10条真实开发诊断命令（物理卡号必须在运行前按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_react_debug_baseline.py
```

ReAct干净重跑配置的无GPU、无Gold、无Retriever调用预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_react_debug_baseline.py --config configs/evaluation/react_debug_200_clean_v1.json --validate-only
```

ReAct干净重跑使用的真实命令（输出已经存在，Runner会拒绝覆盖；物理卡号必须在运行前按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_react_debug_baseline.py --config configs/evaluation/react_debug_200_clean_v1.json
```

当前Fixed 2-Step前10条真实批量命令（物理卡号必须在运行前根据实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_fixed_2step_debug_baseline.py
```

Fixed 2-Step干净重跑配置的无GPU、无Gold预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_fixed_2step_debug_baseline.py --config configs/evaluation/fixed_2step_debug_200_clean_v1.json --validate-only
```

Fixed 2-Step干净重跑使用的真实命令（输出已经存在，Runner会拒绝覆盖；物理卡号必须按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_fixed_2step_debug_baseline.py --config configs/evaluation/fixed_2step_debug_200_clean_v1.json
```

当前Fixed RAG前10条无GPU、无Gold预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_fixed_rag_debug_baseline.py --validate-only
```

当前Fixed RAG前10条真实开发诊断命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_fixed_rag_debug_baseline.py
```

Fixed RAG干净重跑配置的无GPU、无Gold预检命令：

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=src python scripts/run_fixed_rag_debug_baseline.py --config configs/evaluation/fixed_rag_debug_200_clean_v1.json --validate-only
```

Fixed RAG干净重跑使用的真实命令（输出已经存在，Runner会拒绝覆盖；物理卡号必须按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_fixed_rag_debug_baseline.py --config configs/evaluation/fixed_rag_debug_200_clean_v1.json
```

当前固定Debug前10条Direct开发诊断命令（物理卡号应在运行前根据实际空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_direct_debug_baseline.py
```

当前完整200条Direct无GPU预检命令：

```bash
CUDA_VISIBLE_DEVICES= python scripts/run_direct_debug_baseline.py --config configs/evaluation/direct_debug_200_v1.json --validate-only
```

干净阶段快照形成后的完整200条Direct命令（物理卡号必须按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_direct_debug_baseline.py --config configs/evaluation/direct_debug_200_v1.json
```

当前完整单元测试命令：

```bash
PYTHONPATH=src python -m unittest discover -s tests -q
```

当前SFT流式加载层定向测试命令：

```bash
PYTHONPATH=src python -m unittest tests.test_sft_dataset -v
```

当前真实SFT动态Batch无GPU检查命令：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_sft_batch.py --batch-size 4
```

当前LoRA配置与数据无GPU预检命令：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_lora_sft.py --validate-only
```

当前单卡BF16 LoRA 4K一步Smoke命令（物理卡号必须按实时空闲情况选择）：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/smoke_test_lora_sft.py
```

当前多步LoRA过拟合无GPU预检命令（正式输出已存在，重复真实运行会拒绝覆盖）：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_sft_lora_overfit.py --validate-only
```

当前多步LoRA过拟合真实命令，仅作已完成运行记录：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/run_sft_lora_overfit.py
```

当前 HotpotQA 流式样本检查命令：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 python scripts/inspect_hotpotqa.py
```

当前最小依赖一致性检查命令：

```bash
python -m pip check
```

当前真实Train启发式SFT只读预检命令（不使用GPU、不写训练数据）：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/preflight_heuristic_sft_train.py --sample-count 200 --top-k 3 --max-length 4096
```

当前正式规模Train/Internal Validation只读预检命令（均已运行，不使用GPU、不写数据）：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/preflight_heuristic_sft_train.py --split train --sample-count 3000 --top-k 3 --max-length 4096
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/preflight_heuristic_sft_train.py --split validation --sample-count 500 --top-k 3 --max-length 4096
```

当前首个真实Train SFT Smoke Test生成命令（目标已存在，入口会拒绝覆盖；仅作运行记录）：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/preflight_heuristic_sft_train.py --sample-count 200 --top-k 3 --max-length 4096 --output-path data/processed/sft/heuristic_gold_v1/train_first200_top3_4k.jsonl
```

当前SFT Smoke数据Manifest生成命令（目标已存在，入口会拒绝覆盖；仅作运行记录）：

```bash
CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/preflight_heuristic_sft_train.py --sample-count 200 --top-k 3 --max-length 4096 --dataset-path data/processed/sft/heuristic_gold_v1/train_first200_top3_4k.jsonl --manifest-path data/manifests/sft_heuristic_gold_v1_train_first200_top3_4k.json --generation-git-commit e56ec8e70d16c9a39295aeef3555ab6ba81609e5
```

当前 Debug Retriever 语料构建命令：

```bash
PYTHONPATH=src python scripts/build_debug_corpus.py
```

正式SFT训练命令已见本节开头，GRPO命令尚未创建；SFT预检/数据生成命令只构造数据，不训练或产生Checkpoint。Fixed RAG与Direct的现有Debug批量命令只用于开发诊断，不能充当正式held-out评估。

## 11. 需要后续确认的问题

- 是否为服务器配置 GitHub SSH 凭据，还是继续使用本地 push 加 Git bundle 的同步方式；
- 后续数据集仓库能否复用 `hf-mirror.com`，或是否需要单独下载链接与本地上传；
- 若第一版完成后选择FullWiki泛化检查，再确认语料、索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
