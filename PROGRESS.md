# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-23（Asia/Shanghai）
> **当前里程碑：** M0（M0.1 服务器只读检查已完成，准备 M0.2）
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

项目的问题定义、范围、阶段路线和相关工作已完成第一轮整理，仓库目录骨架已经建立，并已同步到 GitHub 与目标服务器。M0.1 服务器只读检查已完成，但仓库尚未进入功能实现：没有项目 Python 环境、数据 Loader、指标、Retriever、Agent、SFT 或 GRPO 代码，也没有实验结果或 Checkpoint。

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
- 按 `PROJECT.md` 建立 `configs/`、`data/`、`src/budgetrag/`、`scripts/`、`tests/`、`outputs/` 和 `reports/` 目录骨架，并用 `.gitkeep` 保留空目录；
- 修正数据与输出忽略规则：Manifest 可追踪，`data/raw/`、`data/processed/` 和 `outputs/` 中的实际产物保持忽略；
- 将当前文档、目录骨架、忽略规则和旧文档删除记录提交到 `main`，并同步到 GitHub 和目标服务器；
- 完成 M0.1 服务器只读检查：操作系统、GPU、驱动、CPU、内存、磁盘、Python、Conda、Git、调度工具和网络状态均已记录；
- 服务器原有 Git 历史与当前 GitHub 历史不相交；对齐前已保留服务器本地备份分支和 stash，随后将服务器 `main` 安全对齐到当前 GitHub `main`。

## 3. 尚未完成事项

- M0：项目隔离环境、Python/PyTorch/CUDA 兼容组合和依赖锁定；
- `pyproject.toml`、Python 包初始化文件和环境检查脚本；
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

## 5. 当前环境和资源

- 当前工作区：`D:\Codex\BudgetRAG-RL`；
- 当前交互环境：Windows PowerShell；
- GitHub：`git@github.com:FLY-GAO/BudgetRAG-RL.git`；同步完成检查时本地 `main`、`origin/main` 和服务器 `main` 对齐，工作树干净；
- 目标服务器：`node01`，项目路径 `/home/GaoLF/projects/budgetrag-rl`，Ubuntu 22.04.5 LTS；
- 服务器 GPU：可见 4 张 NVIDIA GeForce RTX 4090（每张 24564 MiB），驱动 595.71.05；本项目仍严格按“最多使用两张 24GB 4090”的资源上限执行，不默认独占其他 GPU；
- 服务器 CPU/内存/磁盘：双路 AMD EPYC 7763，共 256 逻辑 CPU；内存 503 GiB；项目所在文件系统约 5.8 TiB，总可用约 2.0 TiB（检查时）；
- 服务器 Python：系统 `python3` 为 3.10.12，`python` 命令不存在；未发现 Conda；
- 服务器工具：Git 2.34.1、`tmux` 和 `screen` 可用；未发现 Slurm 命令；
- 服务器网络：GitHub HTTPS 能返回状态，但完整请求在 10 秒检查窗口内超时；服务器直连 GitHub 的 SSH fetch 未正常返回，当前可通过本地 Git bundle 完成安全同步；
- 本机可见 GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 582.05；不作为正式训练资源；
- 可用资源上限：最多两张 24GB RTX 4090；硬件已在服务器上验证，但共享规则、可用卡号和连续运行时长仍需确认；
- Conda 24.5.0 可用，但没有名为本项目的 Conda 环境；当前 PowerShell 中 `python`/`py` 命令不可直接使用；
- `remote-ssh-servers/` 中的远程 SSH 辅助脚本已验证可用于状态检查、环境检查和项目同步；
- 数据目录忽略规则已调整：`data/manifests/` 可追踪，原始数据、处理数据和运行输出仍被忽略；

## 6. 当前阻塞项

没有项目定义层面的阻塞。当前实际阻塞是服务器尚无项目隔离环境，也未发现 Conda；需要先选择用户目录下的环境方案并锁定 Python/PyTorch/CUDA 兼容组合。服务器 GPU 共享规则、可使用卡号和连续运行时长仍需确认。服务器到 GitHub 的 SSH 连接也需后续配置或继续使用 bundle 同步，但不阻塞本地开发和当前服务器文件同步。

## 7. 下一项最小任务

**M0.2：确定并创建服务器上的项目隔离环境。**

开始前先解释 Conda、虚拟环境、CUDA Driver、CUDA Runtime 和 PyTorch 版本之间的关系。然后在不修改系统 Python 的前提下，选择用户目录下可维护的环境方案，锁定 Python 与 PyTorch 版本，并验证环境可激活、`python`/`pip` 可用以及 PyTorch 能识别 GPU。

## 8. 接下来三到五项任务

1. M0.2：选择环境管理方案，创建项目隔离环境并确定 Python/PyTorch/CUDA 兼容组合；
2. M0.3：创建 `pyproject.toml`、Python 包初始化文件和 `scripts/check_environment.py`；
3. M0.4：运行环境检查与最小 Qwen2.5-3B 推理 Smoke Test；
4. M1.1：下载并读取少量 HotpotQA Distractor 样本，确认字段结构；
5. M1.2：实现固定划分、Manifest 和基础数据统计。

## 9. 最近一次测试或实验结果

- 尚未运行任何项目功能测试、模型推理或训练实验；
- 本轮执行了仓库结构、Git 差异、服务器环境和三端同步检查；
- 八份文档覆盖检查已通过修订：项目定义、主线决策和当前状态一致，执行门槛与验收信息已补入 `PROJECT.md`；
- 已验证四份早期设计文档删除后均不存在，仓库根目录其他文件仍存在；
- 目录骨架存在性及 Git 忽略规则检查通过；尚未创建或运行任何功能代码；
- `git diff --check` 通过；27 个规划目录存在性检查通过；数据与输出忽略规则检查通过；
- GitHub `main` 与本地提交核对通过；服务器根文档 SHA-256 与本地核对一致，服务器 `main` 与 GitHub `main` 对齐且工作树干净；
- M0.1 只读检查结果：4 张 4090、驱动、系统资源、Python、Git 和基础工具均可识别；项目环境仍未创建；
- 因为还没有项目代码，当前不存在可报告的 Answer、Evidence、Retrieval 或训练指标；
- 当前不存在任何 SFT/GRPO Checkpoint。

## 10. 重要文件与运行命令

重要文件：

- `AGENTS.md`：Codex 项目级工作规则；
- `PROJECT.md`：稳定的项目定义、技术路线、范围和成功标准；
- `PROGRESS.md`：动态状态、决定、阻塞和下一步；
- `README.md`：面向 GitHub 访问者的公开概览。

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

项目安装、测试、数据、Baseline、SFT 和 GRPO 命令尚未创建，不能提前填写伪命令。

## 11. 需要后续确认的问题

- 服务器环境管理采用用户目录 Miniconda、Micromamba、`venv` 还是其他方案；
- 最多两张 4090 的具体可用卡号、共享/独占规则和允许的连续运行时间；
- 是否为服务器配置 GitHub SSH 凭据，还是继续使用本地 push 加 Git bundle 的同步方式；
- Hugging Face 模型和数据集下载是否需要镜像或代理；
- FullWiki 语料与索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
