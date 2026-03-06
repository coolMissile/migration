# 实验迁移文件

## 文件说明

### experiments/
- `run_multi_model.py` - 单模型全部实验运行器
- `run_all_parallel.sh` - 全并发运行脚本
- `check_status.py` - 检查实验状态
- `generate_charts.py` - 生成对比图表
- `generate_tables.py` - 生成结果表格
- `v5_aligned_comparison.py` - 对齐对比图

### progressive_eoh/
核心运行代码：
- `cfg.py` - 配置文件（含 API 设置）
- `runner_primitive.py` - Baseline 实验运行器
- `runner_primitive_progressive.py` - Progressive 实验运行器
- `primitive_evolution.py` - 进化算子实现
- `curriculum.py` - 课程学习相关

#### progressive_eoh/primitives/
- `base.py` - Primitive 基类和 PrimitiveLibrary
- `combination.py` - Combination 和 CombinationPopulation

#### progressive_eoh/primitive_prompts/
Phase 1 (原语发现):
- `phase1_discover.py`, `phase1_mutate.py`, `phase1_crossover.py`
- `phase1_simplify.py`, `phase1_specialize.py`, `phase1_abstract.py`
- `phase1_param_tune.py`, `phase1_select_best.py`, `phase1_generalize.py`

Phase 2 (组合进化):
- `phase2_design.py`, `phase2_restructure.py`, `phase2_substitute.py`

Phase 3 (困难优化):
- `phase3_ensemble.py`, `phase3_adaptive.py`, `phase3_specialize.py`
- `phase3_repair.py`, `phase3_finetune.py`

#### progressive_eoh/problems/
- `base.py` - 问题基类
- `bpp.py`, `tsp.py`, `fssp.py`, `cvrp.py` - 各问题实现

#### progressive_eoh/prompts/
- `bpp_prompts.py`, `tsp_prompts.py`, `fssp_prompts.py`, `cvrp_prompts.py`

### decomposers/
- `base.py` - 分解器基类
- `bpp_decomposer.py` - BPP 问题分解器
- `tsp_decomposer.py` - TSP 问题分解器
- `fssp_decomposer.py` - FSSP 问题分解器
- `cvrp_decomposer.py` - CVRP 问题分解器

### 根目录
- `prepare_fixed_instances.py` - 固定实例准备脚本（使用 decomposers）


## 使用方法

### 环境准备
```bash
# 激活 conda 环境（包含 numba 等依赖）
source ~/miniconda3/bin/activate
cd /Users/koriyoshi/Downloads/migration
```

### 快速开始：运行单个问题
```bash
# TSP (使用 GLS 框架，Gap评估)
python -m progressive_eoh.runner_primitive_progressive --problem tsp

# BPP
python -m progressive_eoh.runner_primitive_progressive --problem bpp

# FSSP
python -m progressive_eoh.runner_primitive_progressive --problem fssp
```

### 完整实验运行
```bash
# 运行所有模型、所有问题（并发）
nohup caffeinate -s ./experiments/run_all_parallel.sh > results/parallel_run.log 2>&1 &

# 单个模型
python experiments/run_multi_model.py --model gpt-4o-mini

# 检查状态
python experiments/check_status.py

# 生成图表
python experiments/generate_charts.py --results-dir results/v6_gpt-4o-mini
```

### 环境变量
```bash
export EOH_LLM_MODEL="gpt-4o-mini"
```

## 问题评估指标

| 问题 | 评估方法 | 进化函数 | 指标 |
|------|----------|----------|------|
| **TSP** | GLS | `update_edge_distance` | Gap % |
| BPP | Greedy | `score` | 箱数 |
| FSSP | NEH | `get_matrix_and_jobs` | Makespan |
| CVRP | ACO | `select_next_node` | 距离 |

## TSP-GLS 框架

TSP 使用 Guided Local Search，支持按实例族群进化：

```python
# 20个实例族群，每个包含:
# - 1个 Hard 实例 (原始TSPLIB)
# - 3个 Easy 实例 (分解)
# - 3个 Mid 实例 (分解)

families = runner.get_tsp_families()  # ['TSP_level_5_p654', ...]

# 按族群评估
gap = runner._evaluate_tsp_family(code, 'TSP_level_5_p654', 'hard')
```

支持的距离类型：EUC_2D (14), GEO (4), ATT (1), CEIL_2D (1)

