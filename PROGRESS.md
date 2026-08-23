# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-24（Asia/Shanghai）
> **当前里程碑：** M1（M1.1 进行中，已流式读取第一条 Distractor 样本）
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

项目的问题定义、范围、阶段路线和相关工作已完成第一轮整理，M0 环境与 Qwen 单卡生成 Smoke Test 已全部完成。仓库已移除未来阶段的空占位目录和全部 `.gitkeep`，后续目录随真实实现按需创建。M1.1 已开始：固定了 HotpotQA 数据仓库 revision，安装了 Hugging Face Datasets，并流式读取、人工检查了第一条 Distractor Validation 样本；尚未创建正式数据 Loader、固定划分或 Manifest。Retriever、Agent、SFT 和 GRPO 均未开始，也没有正式实验结果或 Checkpoint。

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
- 使用 `streaming=True` 成功读取一条 Distractor Validation 样本，核对了 7 个顶层字段、10 篇候选文档、2 篇支持文档及其金标准句子；尚未下载完整数据集或创建项目 Loader。
- 清理仅含 `.gitkeep` 的占位结构：删除 `configs/`、`outputs/`、`reports/` 以及尚未实现的 Agent/Retriever/Training 等源码子目录；保留当前 M1 使用的 `data/`、`scripts/`、`src/budgetrag/datasets/` 和近期测试目录，且不再追踪空目录。
- 修正 `.gitignore` 中过宽的 `datasets/` 规则为根目录限定的 `/datasets/`，避免误忽略未来的 `src/budgetrag/datasets/` Python 模块。
- 修正服务器同步脚本的排除规则，使其只排除仓库根目录的大型数据/输出目录，不再误排除 `src/budgetrag/datasets/`；本地归档内容检查和服务器同步后结构检查均通过。

## 3. 尚未完成事项

- HotpotQA 下载、固定划分、Manifest 与数据统计；
- Answer EM/F1 和 Supporting Fact 指标及测试；
- BM25 索引、搜索接口和 Retrieval Recall@K；
- Search/Answer Action、Parser、Agent Environment 和 Trajectory；
- Direct、Fixed RAG、Fixed 2-Step 和 ReAct Baseline；
- SFT 数据、LoRA SFT、GRPO、Reward Sweep；
- Budget 实验、消融、失败分析、Demo 和最终简历结果。

## 4. 已确定的技术决策

| 项目 | 当前决定 |
| --- | --- |
| 数据集 | 第一阶段 HotpotQA Distractor；FullWiki 仅在基础流程稳定后 |
| Retriever | 第一版 BM25；Dense/Hybrid 后置 |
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
| 服务器同步 | 已默认授权；需要远程运行或验证时由 Codex 检查路径和 Git 状态后直接同步并报告 |
| GitHub 同步 | 仅在阶段性节点由 Codex 提醒；必须等待用户明确同意后才能提交发布并 push |
| 大文件传输 | 下载前评估服务器速度；明显较慢时提供固定链接、清单、校验和目标目录，由用户本地下载并手动上传 |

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

没有 M1.1 层面的阻塞：服务器已通过镜像访问固定 revision，并能流式读取 Distractor Parquet。完整数据集尚未下载，后续应先评估速度再决定服务器直下或用户本地下载上传。服务器 GPU 共享规则、可使用卡号和连续运行时长仍需确认，但 M1 数据处理不需要 GPU。服务器到 GitHub 的 SSH 连接也需后续配置或继续使用 bundle 同步，不阻塞当前开发。

## 7. 下一项最小任务

**M1.1：根据第一条真实样本解释 Context、Supporting Facts 与 Distractor 的对应关系。**

先由用户用自己的话说明问题、答案、两条金标准证据和八篇干扰文档各自扮演什么角色；确认理解后，再共同设计一个最小 `inspect_hotpotqa.py`，将当前一次性检查变成可重复运行的项目工具。本步仍不下载完整数据集。

## 8. 接下来三到五项任务

1. M1.1：下载并读取少量 HotpotQA Distractor 样本，确认字段结构；
2. M1.2：实现固定划分、Manifest 和基础数据统计；
3. M1.3：实现 Answer EM/F1 的人工样例测试；
4. M1.4：实现 Supporting Fact Precision/Recall/F1 的人工样例测试；
5. M2.1：确定 BM25 文档粒度和稳定 Evidence ID 设计。

## 9. 最近一次测试或实验结果

- 尚未运行正式 RAG、SFT 或 GRPO 实验；环境、Qwen 模型生成和 HotpotQA 流式样本读取 Smoke Test 已完成；
- 本轮执行了仓库结构、Git 差异、服务器环境和三端同步检查；
- 八份文档覆盖检查已通过修订：项目定义、主线决策和当前状态一致，执行门槛与验收信息已补入 `PROJECT.md`；
- 已验证四份早期设计文档删除后均不存在，仓库根目录其他文件仍存在；
- 早期目录骨架和忽略规则曾通过存在性检查；当前已按需精简，尚未创建任何 Retriever、Agent 或训练功能代码；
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
- 缓存核对显示用户级 Datasets 目录原有约 4.3 GiB 其他 JSON 缓存；本次 HotpotQA Hub 缓存仅约 36 KiB 元数据，未下载约 342.60 MiB 的完整 Distractor Parquet；
- `AGENTS.md`、`PROJECT.md`、`PROGRESS.md` 和 `README.md` 的学习型协作原则已完成一致性检查；
- 因为还没有数据、评价或 RAG 核心实现，当前不存在可报告的 Answer、Evidence、Retrieval 或训练指标；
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

当前最小依赖一致性检查命令：

```bash
python -m pip check
```

数据、Baseline、SFT 和 GRPO 命令尚未创建，不能提前填写伪命令。

## 11. 需要后续确认的问题

- 最多两张 4090 的具体可用卡号、共享/独占规则和允许的连续运行时间；
- 是否为服务器配置 GitHub SSH 凭据，还是继续使用本地 push 加 Git bundle 的同步方式；
- 后续数据集仓库能否复用 `hf-mirror.com`，或是否需要单独下载链接与本地上传；
- FullWiki 语料与索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
