# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-24（Asia/Shanghai）
> **当前里程碑：** M2已完成，准备M3.1严格Search/Answer Action Schema
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

项目的问题定义、范围、阶段路线和相关工作已完成第一轮整理。M0、M1和M2均已完成：固定200条Debug数据的按题BM25搜索、Recall/Coverage、逐样本排名、Miss样本、延迟和Oracle定向Query诊断均已生成并验证可重复。该报告仍是dirty工作区上的开发诊断，不是FullWiki或正式发布实验。Agent、SFT和GRPO尚未开始，也没有Checkpoint。

## 2. 已完成事项

- 明确项目方向：成本感知的自适应检索 Agent；
- 明确核心问题：Over-search、Under-search 与 Accuracy-Cost Trade-off；
- 明确主线：HotpotQA → BM25 → Search/Answer Agent → LoRA SFT → GRPO；
- 主模型确定为 `Qwen/Qwen2.5-3B-Instruct`；
- 明确双 24GB RTX 4090 足以完成 3B LoRA/QLoRA 的简历级核心版本；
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
- 清理仅含 `.gitkeep` 的占位结构：删除 `configs/`、`outputs/`、`reports/` 以及尚未实现的 Agent/Retriever/Training 等源码子目录；保留当前 M1 使用的 `data/`、`scripts/`、`src/budgetrag/datasets/` 和近期测试目录，且不再追踪空目录。
- 修正 `.gitignore` 中过宽的 `datasets/` 规则为根目录限定的 `/datasets/`，避免误忽略未来的 `src/budgetrag/datasets/` Python 模块。
- 修正服务器同步脚本的排除规则，使其只排除仓库根目录的大型数据/输出目录，不再误排除 `src/budgetrag/datasets/`；本地归档内容检查和服务器同步后结构检查均通过。

## 3. 尚未完成事项

- M2阶段提交后的干净Git快照重跑与发布级结果固化；
- Search/Answer Action、Parser、Agent Environment 和 Trajectory；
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
| SFT | BF16 LoRA；显存紧张时使用 4-bit QLoRA |
| RL | 先 Answer-only GRPO，再逐项加入 Evidence 和 Search Cost |
| 基础 Reward | Answer + Evidence - Search Cost - Invalid Action |
| 初始上下文 | 2K 起步，稳定后尝试 4K |
| 初始搜索配置 | Top-K 3～5，Max Search Calls 3～4；最终值由实验决定 |
| 双卡目标分工 | 一张卡训练 Policy，一张卡运行 rollout/vLLM |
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
- 服务器 GPU：可见 4 张 NVIDIA GeForce RTX 4090（每张 24564 MiB），驱动 595.71.05；本项目仍严格按“最多使用两张 24GB 4090”的资源上限执行，不默认独占其他 GPU；
- 服务器 CPU/内存/磁盘：双路 AMD EPYC 7763，共 256 逻辑 CPU；内存 503 GiB；项目所在文件系统约 5.8 TiB，总可用约 2.0 TiB（检查时）；
- 服务器 Python/Conda：已创建 `/home/GaoLF/.conda/envs/budgetrag-rl`，其中 Python 3.11.15、pip 26.1.2、`torch 2.11.0+cu128`、`numpy 2.4.6`、`transformers 5.14.1`、`tokenizers 0.22.2`、`safetensors 0.8.0`、`accelerate 1.14.0`、`huggingface-hub 1.28.0`、`datasets 5.0.1` 和 `pyarrow 25.0.1`。非登录 Shell 仍可能解析到系统 Python，执行项目命令前必须显式激活环境或使用 `conda run -n budgetrag-rl`；
- 服务器工具：Git 2.34.1、`tmux` 和 `screen` 可用；未发现 Slurm 命令；
- 服务器网络：GitHub HTTPS 能返回状态，但完整请求在 10 秒检查窗口内超时；服务器直连 GitHub 的 SSH fetch 未正常返回，当前可通过本地 Git bundle 完成安全同步；
- 本机可见 GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 582.05；不作为正式训练资源；
- 可用资源上限：最多两张 24GB RTX 4090；硬件已在服务器上验证，但共享规则、可用卡号和连续运行时长仍需确认；
- 本地 Windows 工作站的 Conda 24.5.0 可用，但本地没有名为本项目的 Conda 环境；当前 PowerShell 中 `python`/`py` 命令不可直接使用，正式验证继续在服务器环境运行；
- `remote-ssh-servers/` 中的远程 SSH 辅助脚本已验证可用于状态检查、环境检查和项目同步；
- 数据目录忽略规则已调整：未来 `data/manifests/` 中的真实 Manifest 可追踪，原始数据、处理数据和运行输出仍被忽略；空目录不再用 `.gitkeep` 纳入 Git；
- 模型缓存：`/home/GaoLF/.cache/huggingface/hub`；Qwen2.5-3B-Instruct 固定 revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 已完整缓存，快照约 5.8 GiB；

## 6. 当前阻塞项

没有M3.1层面的阻塞：Retriever已通过受控Distractor开发环境验收。服务器GPU共享规则仍需在接入模型前确认，但Action Schema、Parser和手工Agent Loop阶段不需要GPU。本次M2报告记录的服务器Git基线为`c94ef55`且`dirty=true`，同时保存了配置/代码哈希；它足以用于开发决策，但阶段提交后应在干净快照上重跑，才能作为发布级结果。

## 7. 下一项最小任务

**M3.1：设计并实现严格Search/Answer Action Schema。**

先明确Search和Answer两种JSON动作的必需字段、禁止字段、类型约束和错误类别；实现最小数据结构与序列化约定，但先不连接模型。下一子步再实现严格Parser，并用手工合法/非法JSON测试，确保格式错误不会让Agent Environment崩溃。

## 8. 接下来三到五项任务

1. M3.1：定义Search/Answer Action Schema及合法/非法人工样例；
2. M3.2：实现严格Action Parser和错误分类单元测试；
3. M3.3：实现预算、终止原因和Observation更新的手工Agent Loop；
4. M3.4：实现Trajectory JSONL序列化、回放和Evidence追溯；
5. M2阶段提交后，在服务器干净Git快照上重跑Retriever诊断，形成发布级可追溯结果。

## 9. 最近一次测试或实验结果

- 尚未运行正式 RAG、SFT 或 GRPO 实验；环境、Qwen 模型生成和 HotpotQA 流式样本读取 Smoke Test 已完成；
- 本轮执行了仓库结构、Git 差异、服务器环境和三端同步检查；
- 八份文档覆盖检查已通过修订：项目定义、主线决策和当前状态一致，执行门槛与验收信息已补入 `PROJECT.md`；
- 已验证四份早期设计文档删除后均不存在，仓库根目录其他文件仍存在；
- 早期目录骨架和忽略规则曾通过存在性检查；M1清理时尚未创建Retriever、Agent或训练代码，当前已按需创建Retriever模块，Agent和训练模块仍未开始；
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
- 缓存核对显示用户级 Datasets 目录原有约 4.3 GiB 其他 JSON 缓存；本次 HotpotQA Hub 缓存仅约 36 KiB 元数据，未下载约 342.60 MiB 的完整 Distractor Parquet；
- `AGENTS.md`、`PROJECT.md`、`PROGRESS.md` 和 `README.md` 的学习型协作原则已完成一致性检查；
- 当前已有经过人工样例验证的 Answer/Evidence 指标函数，但尚未运行模型或 Retriever 的数据集级评估，因此不存在可报告的 Answer、Evidence、Retrieval 或训练结果；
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
- `configs/retriever/bm25_debug_original_question_v1.json`：固定原问题Query、K=1～5、BM25参数、Oracle诊断和输出目录。
- `scripts/evaluate_debug_retriever.py`：生成逐样本完整排名、K前缀指标、Miss文件、延迟、Oracle Gold标题诊断和可追溯汇总。
- 服务器 `outputs/retrieval/bm25_debug_original_question_v1/`：`summary.json`、`per_sample.jsonl`和`misses_at_5.jsonl`；属于Git忽略的开发输出。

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

数据、Baseline、SFT 和 GRPO 命令尚未创建，不能提前填写伪命令。

## 11. 需要后续确认的问题

- 最多两张 4090 的具体可用卡号、共享/独占规则和允许的连续运行时间；
- 是否为服务器配置 GitHub SSH 凭据，还是继续使用本地 push 加 Git bundle 的同步方式；
- 后续数据集仓库能否复用 `hf-mirror.com`，或是否需要单独下载链接与本地上传；
- FullWiki 语料与索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
