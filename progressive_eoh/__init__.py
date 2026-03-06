#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Progressive EoH: Primitive-based Evolution for Heuristic Discovery.

This package provides a primitive discovery framework for automatic algorithm design,
using evolutionary operators to discover, combine, and optimize algorithm components.

Main components:
    - Problems: BPP, TSP, FSSP, CVRP with difficulty stratification
    - Primitives: Reusable algorithm components
    - PrimitiveEvolution: Evolutionary operators for primitive discovery
"""

from .cfg import (
    LLM_API_ENDPOINT,
    LLM_API_KEY,
    LLM_MODEL,
    BENCHMARK_ROOT,
    EC_POP_SIZE,
    EC_N_POP,
)
from .curriculum import CurriculumScheduler

__all__ = [
    # Config
    "LLM_API_ENDPOINT",
    "LLM_API_KEY",
    "LLM_MODEL",
    "BENCHMARK_ROOT",
    "EC_POP_SIZE",
    "EC_N_POP",
    # Core
    "CurriculumScheduler",
]
