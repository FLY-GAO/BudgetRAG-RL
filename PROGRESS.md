# BudgetRAG-RL 项目进度

> **最后更新时间：** 2026-08-23（Asia/Shanghai）
> **当前里程碑：** M0 开始前 / M0 初始阶段
> **状态原则：** 本文只记录已经发生且可检查的事实；计划不等于完成。

## 1. 当前摘要

项目的问题定义、范围、阶段路线和相关工作已完成第一轮整理，仓库目录骨架已经建立。仓库尚未进入功能实现：没有项目 Python 环境、数据 Loader、指标、Retriever、Agent、SFT 或 GRPO 代码，也没有实验结果或 Checkpoint。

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

## 3. 尚未完成事项

- M0：目标 Linux GPU 服务器连接、驱动/CUDA、Git SSH、项目 Conda 环境和依赖锁定；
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
- Git：`main` 分支，配置了 GitHub `origin`；检查时本地 `main` 与 `origin/main` 对齐；
- Git 工作区检查时，四份新文档尚未跟踪；原本已跟踪的 `项目介绍.md`、`执行计划.md` 显示为删除，原本未跟踪的 `项目1.md`、`项目2.md` 已删除；未替用户暂存或提交；
- 本机可见 GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB，驱动 582.05；不作为正式训练资源；
- 可用资源上限：最多两张 24GB RTX 4090，尚未在目标 Linux 服务器上实际验证；
- Conda 24.5.0 可用，但没有名为本项目的 Conda 环境；当前 PowerShell 中 `python`/`py` 命令不可直接使用；
- `remote-ssh-servers/` 中已有远程 SSH 辅助文件，但本轮没有验证目标服务器连接；
- 数据目录忽略规则已调整：`data/manifests/` 可追踪，原始数据、处理数据和运行输出仍被忽略；

## 6. 当前阻塞项

没有项目定义层面的阻塞。开始 M0 前需要确认并验证目标 Linux GPU 服务器：SSH 可访问、两张 4090 是否实际可见、驱动/CUDA/Python/磁盘空间是否满足要求。未验证这些条件前不能锁定最终依赖或训练配置。

## 7. 下一项最小任务

**M0.1：只读检查目标 Linux 服务器环境。**

验收内容：记录操作系统、`nvidia-smi`、两张 GPU、驱动、CUDA、CPU、内存、磁盘、Python/Conda、Git 和网络访问情况；本任务先检查，不安装依赖、不修改服务器配置。

## 8. 接下来三到五项任务

1. M0.1：检查目标 Linux 服务器与 GPU 环境；
2. M0.2：创建项目 Conda 环境，确定 Python/PyTorch/CUDA 兼容组合；
3. M0.3：创建 `pyproject.toml`、Python 包初始化文件和 `scripts/check_environment.py`；
4. M0.4：运行环境检查与最小 Qwen2.5-3B 推理 Smoke Test；
5. M1.1：下载并读取少量 HotpotQA Distractor 样本，确认字段结构。

## 9. 最近一次测试或实验结果

- 尚未运行任何项目功能测试、模型推理或训练实验；
- 本轮仅执行仓库/Git/环境只读检查和 Markdown 文档检查；
- 八份文档覆盖检查已通过修订：项目定义、主线决策和当前状态一致，执行门槛与验收信息已补入 `PROJECT.md`；
- 已验证四份早期设计文档删除后均不存在，仓库根目录其他文件仍存在；
- 目录骨架存在性及 Git 忽略规则检查通过；尚未创建或运行任何功能代码；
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
```

项目安装、测试、数据、Baseline、SFT 和 GRPO 命令尚未创建，不能提前填写伪命令。

## 11. 需要后续确认的问题

- 目标 Linux 服务器的 SSH 主机、操作系统、驱动/CUDA、CPU、内存和可用磁盘；
- 两张 4090 是否可同时独占或稳定使用，以及允许的连续运行时间；
- Hugging Face 模型和数据集下载是否需要镜像或代理；
- FullWiki 语料与索引的数据盘位置和容量；
- 实验跟踪最终使用 W&B、MLflow 还是本地 JSONL；
- TRL 多轮 Agent rollout 采用 `environment_factory` 还是自定义 `rollout_func`，需在 M3/M6 Smoke Test 后决定。
