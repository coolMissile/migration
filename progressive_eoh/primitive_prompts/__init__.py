#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive discovery and combination prompts.

Phase 1 (Primitive Discovery):
- primitive_discover: Generate new primitives from scratch
- primitive_mutate: Modify primitive structure
- primitive_crossover: Combine ideas from two primitives
- primitive_abstract: Extract general patterns
- primitive_simplify: Simplify complex primitives
- primitive_specialize: Create specialized variants

Phase 2 (Combination Evolution):
- combination_design: Design how to combine primitives
- combination_restructure: Restructure combination logic
- combination_substitute: Replace primitives in combination

Phase 3 (Hard Instance Optimization):
- hard_ensemble: Ensemble multiple approaches
- hard_adaptive: Add scale-adaptive mechanisms
- hard_specialize: Specialize for large scale
- hard_repair: Fix failures on specific instances
- hard_finetune: Fine-tune parameters
"""

from .phase1_discover import PrimitiveDiscoverPrompt
from .phase1_mutate import PrimitiveMutatePrompt
from .phase1_crossover import PrimitiveCrossoverPrompt
from .phase1_abstract import PrimitiveAbstractPrompt
from .phase1_simplify import PrimitiveSimplifyPrompt
from .phase1_specialize import PrimitiveSpecializePrompt

from .phase2_design import CombinationDesignPrompt
from .phase2_restructure import CombinationRestructurePrompt
from .phase2_substitute import CombinationSubstitutePrompt

from .phase3_ensemble import HardEnsemblePrompt
from .phase3_adaptive import HardAdaptivePrompt
from .phase3_specialize import HardSpecializePrompt
from .phase3_repair import HardRepairPrompt
from .phase3_finetune import HardFinetunePrompt

__all__ = [
    # Phase 1
    "PrimitiveDiscoverPrompt",
    "PrimitiveMutatePrompt",
    "PrimitiveCrossoverPrompt",
    "PrimitiveAbstractPrompt",
    "PrimitiveSimplifyPrompt",
    "PrimitiveSpecializePrompt",
    # Phase 2
    "CombinationDesignPrompt",
    "CombinationRestructurePrompt",
    "CombinationSubstitutePrompt",
    # Phase 3
    "HardEnsemblePrompt",
    "HardAdaptivePrompt",
    "HardSpecializePrompt",
    "HardRepairPrompt",
    "HardFinetunePrompt",
]


