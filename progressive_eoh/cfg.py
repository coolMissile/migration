#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Centralized configuration for progressive EoH experiments."""

from pathlib import Path

# =============================================================================
# LLM API Settings (与原始EoH实验一致)
# Environment variable EOH_LLM_MODEL can override the model
# =============================================================================
import os

LLM_API_ENDPOINT = "https://api.zhizengzeng.com/v1/chat/completions"
LLM_API_KEY = "sk-zk25aedc78a7301db757272abfb46328e8e6778ecd35fd61"
LLM_MODEL = os.environ.get("EOH_LLM_MODEL", "deepseek-coder")

# =============================================================================
# Path Settings
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
BENCHMARK_ROOT = PROJECT_ROOT / "benchmarks" / "eoh_format"
EOH_ROOT = PROJECT_ROOT / "EoH"
RESULTS_ROOT = PROJECT_ROOT / "results"

# =============================================================================
# Evolution Parameters (与原始EoH对齐)
# =============================================================================
EC_POP_SIZE = 6          # 种群大小
EC_N_POP = 20            # 进化代数
EC_OPERATORS = ["e1", "e2", "m1", "m2"]  # 进化算子
EC_OPERATOR_WEIGHTS = [1.0, 1.0, 1.0, 1.0]
EC_M = 2                 # 交叉父代数量

# =============================================================================
# Evaluation Settings
# =============================================================================
EVA_TIMEOUT = 180        # 单次评估超时(秒) - FSSP评估20个hard实例需要~65秒
EVA_NUMBA_DECORATOR = False
EXP_N_PROC = 4           # 并行进程数
EXP_DEBUG_MODE = False

# =============================================================================
# Curriculum Settings
# =============================================================================
# 难度级别映射
DIFFICULTY_LEVELS = ["easy", "mid", "hard"]

# 每代评估的实例总数(与baseline对齐)
EVAL_BUDGET_PER_GEN = 30

# 默认curriculum模式
DEFAULT_CURRICULUM_MODE = "none"  # "none", "easy2hard", "linear"

