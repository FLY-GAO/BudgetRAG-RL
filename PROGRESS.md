# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-26（Asia/Shanghai）
> **当前里程碑：** M4.2 Direct开发闭环完成；M4继续推进，准备定义Fixed RAG最小Baseline
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

项目的问题定义、范围、阶段路线和相关工作已完成第一轮整理。M0、M1和M2均已完成：固定200条Debug数据的按题BM25搜索、Recall/Coverage、逐样本排名、Miss样本、延迟和Oracle定向Query诊断均已生成并验证可重复。该报告仍是dirty工作区上的开发诊断，不是FullWiki或正式发布实验。M3已完成严格Action/Parser、不可变Environment状态转移、统一手工Agent Loop，以及可追溯Trajectory的稳定JSON、严格对象回放和原子JSONL读写。M4.1已完成Agent Prompt、固定revision Qwen生成接口、多步Runner及真实两步Smoke Test。M4.2 Direct已完成Question-only单条/批量生成、严格JSONL、Gold后连接评估、前10条审计、完整200条Debug开发诊断及生成长度上限诊断；200条均有效，EM=0.21、F1=0.268131、总Token=14,473，但运行Git为dirty，只能用于开发分析。下一步进入Fixed RAG。SFT和GRPO未开始，没有Checkpoint。

## 2. 已完成事项

- 明确项目方向：成本感知的自适应检索 Agent；
- 明确核心问题：Over-search、Under-search 与 Accuracy-Cost Trade-off；
- 明确主线：HotpotQA → BM25 → Search/Answer Agent → LoRA SFT → GRPO；
- 主模型确定为 `Qwen/Qwen2.5-3B-Instruct`；
- 明确单张 24GB RTX 4090 足以完成 Qwen2.5-3B 基础推理，3B LoRA/QLoRA 核心版本可按任务使用一张或多张空闲 GPU；
- 更新服务器 GPU 授权：不设最多两张的限制，每次检查实时占用后可使用任意空闲卡；四张 RTX 4090 均空闲时可按任务需要使用全部四张；
- 明确 Baseline、Reward、Budget Sweep、Ablation 和 Failure Analysis 的实验框架；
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
- 清理仅含 `.gitkeep` 的占位结构：删除 `configs/`、`outputs/`、`reports/` 以及尚未实现的 Agent/Retriever/Training 等源码子目录；保留当前 M1 使用的 `data/`、`scripts/`、`src/budgetrag/datasets/` 和近期测试目录，且不再追踪空目录。
- 修正 `.gitignore` 中过宽的 `datasets/` 规则为根目录限定的 `/datasets/`，避免误忽略未来的 `src/budgetrag/datasets/` Python 模块。
- 修正服务器同步脚本的排除规则，使其只排除仓库根目录的大型数据/输出目录，不再误排除 `src/budgetrag/datasets/`；本地归档内容检查和服务器同步后结构检查均通过。

## 3. 尚未完成事项

- M2阶段提交后的干净Git快照重跑与发布级结果固化；
- Direct、Fixed RAG、Fixed 2-Step 和 ReAct Baseline；
- SFT 数据、LoRA SFT、GRPO、Reward Sweep；
- Budget 实验、消融、失败分析、Demo 和最终简历结果。

## 4. 已确定的技术决策

| 项目 | 当前决定 |
| --- | --- |
| 数据集 | 第一阶段 HotpotQA Distractor；FullWiki 仅在基础流程稳定后 |
| Retriever | 第一版 BM25；Dense/Hybrid 后置 |
| 检索粒度 | Distractor 第一版按 Context 段落检索，Observation 保留编号句子，Agent 按句子引用 Evidence |
| Distractor 检索范围 | 每道题自带的3～10个 Context 组成独立候选池；这是开发环境，不等同于 FullWiki 全局检索 |
| BM25 Tokenizer | Query 与 Document 共用 Unicode 字母/数字提取和 `casefold()`；标点/连字符作为边界，第一版不做停用词、词干或语义扩展 |
| Distractor BM25 | 纯Python单题内存索引，默认 `k1=1.5`、`b=0.75`；正值IDF、TF饱和、长度归一化、Query Token去重、并列按 `doc_id` 排序；FullWiki时换可扩展实现 |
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
| SFT | BF16 LoRA；显存紧张时使用 4-bit QLoRA |
| RL | 先 Answer-only GRPO，再逐项加入 Evidence 和 Search Cost |
| 基础 Reward | Answer + Evidence - Search Cost - Invalid Action |
| 初始上下文 | 2K 起步，稳定后尝试 4K |
| 初始搜索配置 | Top-K 3～5，Max Search Calls 3～4；最终值由实验决定 |
| GPU 使用策略 | 运行前检查实时占用并用 `CUDA_VISIBLE_DEVICES` 选择空闲物理卡；不设两张上限，四张均空闲时可全部使用；GRPO 可从 Policy/rollout 双卡分工起步，再按实测扩展 |
| 核心展示 | Accuracy-Cost Curve、Budget Sweep、Reward Ablation、Failure Analysis |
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
- GitHub：`git@github.com:FLY-GAO/BudgetRAG-RL.git`；M0 环境与 Qwen Smoke Test 实现快照为 `7cee0e0`，M1.1 起步与占位结构清理快照为 `d78e71f`，均已发布到 `main`；
- 目标服务器：`node01`，项目路径 `/home/GaoLF/projects/budgetrag-rl`，Ubuntu 22.04.5 LTS；
- 服务器 GPU：可见 4 张 NVIDIA GeForce RTX 4090（每张 24564 MiB），驱动 595.71.05；不设最多两张的固定上限，每次运行前检查空闲显存、利用率和已有进程，可使用任意空闲卡，四张均空闲时可按任务需要全部使用；
- 服务器 CPU/内存/磁盘：双路 AMD EPYC 7763，共 256 逻辑 CPU；内存 503 GiB；项目所在文件系统约 5.8 TiB，总可用约 2.0 TiB（检查时）；
- 服务器 Python/Conda：已创建 `/home/GaoLF/.conda/envs/budgetrag-rl`，其中 Python 3.11.15、pip 26.1.2、`torch 2.11.0+cu128`、`numpy 2.4.6`、`transformers 5.14.1`、`tokenizers 0.22.2`、`safetensors 0.8.0`、`accelerate 1.14.0`、`huggingface-hub 1.28.0`、`datasets 5.0.1` 和 `pyarrow 25.0.1`。非登录 Shell 仍可能解析到系统 Python，执行项目命令前必须显式激活环境或使用 `conda run -n budgetrag-rl`；
- 服务器工具：Git 2.34.1、`tmux` 和 `screen` 可用；未发现 Slurm 命令；
- 服务器网络：GitHub HTTPS 能返回状态，但完整请求在 10 秒检查窗口内超时；服务器直连 GitHub 的 SSH fetch 未正常返回，当前可通过本地 Git bundle 完成安全同步；
- 本机可见 GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 582.05；不作为正式训练资源；
- GPU 选择方式：卡号不固定，通过 `nvidia-smi` 动态选择并用 `CUDA_VISIBLE_DEVICES` 显式映射；不得抢占已有任务，多卡运行需记录物理/逻辑卡号与实际 GPU 数量；
- 本地 Windows 工作站的 Conda 24.5.0 可用，但本地没有名为本项目的 Conda 环境；当前 PowerShell 中 `python`/`py` 命令不可直接使用，正式验证继续在服务器环境运行；
- `remote-ssh-servers/` 中的远程 SSH 辅助脚本已验证可用于状态检查、环境检查和项目同步；
- 数据目录忽略规则已调整：未来 `data/manifests/` 中的真实 Manifest 可追踪，原始数据、处理数据和运行输出仍被忽略；空目录不再用 `.gitkeep` 纳入 Git；
- 模型缓存：`/home/GaoLF/.cache/huggingface/hub`；Qwen2.5-3B-Instruct 固定 revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 已完整缓存，快照约 5.8 GiB；

## 6. 当前阻塞项

M4.1和M4.2当前没有工程阻塞，可以继续开发Fixed RAG。用户已于2026-08-26明确授权把当前M3～M4.2阶段成果同步到GitHub；本次提交只形成代码与文档的干净阶段快照，不会把此前dirty工作区上运行的200条数字追溯性升级为正式结果。服务器GPU为共享资源，未来重跑仍需检查实时空闲显存。M2和Direct均需在干净快照上重跑，才能升级为发布级可追溯结果。

## 7. 下一项最小任务

**M4.3：定义Fixed RAG最小Baseline的信息边界、固定检索流程、Prompt和结果Schema。**

Fixed RAG使用原问题固定执行一次BM25 Top-K，把返回的标题、稳定Evidence ID和原始句子作为Context交给同一Qwen，然后输出最短答案。下一步先只定义一条样本的输入/输出边界：生成阶段可以看到Question和Retriever Observation，但不能看到Gold Answer、Supporting Facts标签或候选池中未检索文档；同时记录检索次数、检索文档/Token、生成Token、模型/revision/Prompt和错误。先用Fake Retriever/Generator验证，再运行真实单样本。

## 8. 接下来三到五项任务

1. M4.3：定义并测试Fixed RAG单条生成、Prompt和结果Schema；
2. M4.3：建立Fixed RAG批量评估与Debug运行入口；
3. M4.4：实现Fixed 2-Step与Prompt/ReAct动态搜索Baseline；
4. 用户以后授权时整理并发布M3/M4阶段快照；
5. 在干净快照上重跑M2、Direct和Fixed RAG诊断，形成发布级可追溯结果。

## 9. 最近一次测试或实验结果

- 尚未运行正式 RAG、SFT 或 GRPO 实验；环境、Qwen 模型生成和 HotpotQA 流式样本读取 Smoke Test 已完成；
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
- 缓存核对显示用户级 Datasets 目录原有约 4.3 GiB 其他 JSON 缓存；本次 HotpotQA Hub 缓存仅约 36 KiB 元数据，未下载约 342.60 MiB 的完整 Distractor Parquet；
- `AGENTS.md`、`PROJECT.md`、`PROGRESS.md` 和 `README.md` 的学习型协作原则已完成一致性检查；
- 当前已有经过人工样例验证的Answer/Evidence指标、200条Retriever开发诊断和200条Direct开发诊断；尚无干净快照上的Direct、Fixed RAG、Agent、SFT或GRPO正式结果，因此没有可用于简历的最终指标；
- 当前不存在任何 SFT/GRPO Checkpoint。

## 10. 重要文件与运行命令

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
- `src/budgetrag/agents/qwen.py`：固定revision Qwen的单设备加载、Chat Template、确定性生成、新Token切片和Token成本结果。
- `tests/test_qwen_generator.py`：生成接口切片/计数、参数校验，以及固定模型加载参数的无GPU单元测试。
- `src/budgetrag/agents/runner.py`：模型与Environment的多步交互循环、双重停止机制和逐步Token成本汇总。
- `tests/test_agent_runner.py`：Fake Generator下的多步Prompt反馈、终止条件、步骤上限、Token累计和输入边界测试。
- `src/budgetrag/baselines/direct.py`：Question-only Direct Prompt、固定配置、逐样本预测Schema、空输出错误和单条生成入口。
- `tests/test_direct_baseline.py`：Direct输入边界、无启发式答案修补、标准化、Token/配置Payload和错误测试。
- `src/budgetrag/baselines/direct_jsonl.py`：Direct预测Payload严格恢复、配置/样本一致性、原子JSONL写入和带行号流式读取。
- `tests/test_direct_baseline_jsonl.py`：正常/错误结果往返、原子失败安全、损坏/篡改输入、重复样本、混合配置和类型边界测试。
- `src/budgetrag/baselines/direct_batch.py`：Question-only批量输入、同一Generator顺序生成、Gold后连接逐样本指标及批次Answer/Token汇总。
- `tests/test_direct_baseline_batch.py`：模型实例复用、固定顺序、Gold ID连接、空输出计分、指标/Token汇总和输入边界测试。
- `configs/evaluation/direct_debug_first10_v1.json`：固定Debug前10条、Qwen revision、Prompt、贪心生成长度和输出目录的真实Direct开发诊断配置。
- `configs/evaluation/direct_debug_200_v1.json`：固定完整200条Debug、Qwen revision、Prompt、贪心生成长度和独立输出目录的Direct配置。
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
- `scripts/evaluate_debug_retriever.py`：生成逐样本完整排名、K前缀指标、Miss文件、延迟、Oracle Gold标题诊断和可追溯汇总。
- 服务器 `outputs/retrieval/bm25_debug_original_question_v1/`：`summary.json`、`per_sample.jsonl`和`misses_at_5.jsonl`；属于Git忽略的开发输出。
- 服务器 `outputs/baselines/direct_debug_first10_v1/`：`predictions.jsonl`、`answer_metrics.jsonl`和`summary.json`；属于Git忽略的10条开发诊断输出。
- 服务器 `outputs/baselines/direct_debug_200_v1/`：`predictions.jsonl`、`answer_metrics.jsonl`、`summary.json`和`run.log`；属于Git忽略的完整200条dirty工作区开发输出。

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

当前 HotpotQA 流式样本检查命令：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 python scripts/inspect_hotpotqa.py
```

当前最小依赖一致性检查命令：

```bash
python -m pip check
```

当前 Debug Retriever 语料构建命令：

```bash
PYTHONPATH=src python scripts/build_debug_corpus.py
```

批量模型Baseline、SFT和GRPO命令尚未创建，不能提前填写伪命令；上面的Direct和Agent命令都只是单样本工程Smoke Test。

## 11. 需要后续确认的问题

- 是否为服务器配置 GitHub SSH 凭据，还是继续使用本地 push 加 Git bundle 的同步方式；
- 后续数据集仓库能否复用 `hf-mirror.com`，或是否需要单独下载链接与本地上传；
- FullWiki 语料与索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
