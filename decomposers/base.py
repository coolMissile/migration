#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Base class for task decomposers.

Task decomposers break down hard problem instances into simpler sub-problems
that can be used for skill learning at smaller scales.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class SubProblem:
    """A decomposed sub-problem from a larger instance.
    
    Attributes:
        data: The sub-problem data (format depends on problem type).
        scale: Size/complexity of this sub-problem.
        parent_instance: Reference to the original instance.
        decomposition_info: Metadata about how this was decomposed.
    """
    data: Any
    scale: int
    parent_instance: Optional[Any] = None
    decomposition_info: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.decomposition_info is None:
            self.decomposition_info = {}


class TaskDecomposer(ABC):
    """Abstract base class for problem-specific task decomposers.
    
    Each problem type (BPP, TSP, FSSP, CVRP) has its own decomposer that
    knows how to break down large instances into smaller, simpler ones.
    
    Decomposition strategies:
    - Scale reduction: Reduce problem size (fewer items/cities/jobs)
    - Constraint relaxation: Remove or simplify constraints
    - Spatial partitioning: Divide problem space into regions
    """
    
    def __init__(self, scale_levels: List[int]):
        """Initialize decomposer.
        
        Args:
            scale_levels: List of target scales, from smallest to largest.
                         e.g., [20, 50, 100] for TSP with 20, 50, 100 cities.
        """
        self.scale_levels = sorted(scale_levels)
    
    @abstractmethod
    def decompose(
        self,
        instance: Any,
        target_scale: int,
    ) -> List[SubProblem]:
        """Decompose an instance into sub-problems at target scale.
        
        Args:
            instance: The original problem instance.
            target_scale: Desired scale for sub-problems.
        
        Returns:
            List of sub-problems at approximately the target scale.
        """
        pass
    
    @abstractmethod
    def get_instance_scale(self, instance: Any) -> int:
        """Get the scale (size/complexity) of an instance.
        
        Args:
            instance: A problem instance.
        
        Returns:
            Integer representing the scale.
        """
        pass
    
    def get_scale_levels(self) -> List[int]:
        """Get available scale levels for progressive training."""
        return self.scale_levels
    
    def get_nearest_scale(self, target: int) -> int:
        """Get the nearest available scale level."""
        return min(self.scale_levels, key=lambda x: abs(x - target))
    
    def filter_instances_by_scale(
        self,
        instances: List[Any],
        min_scale: Optional[int] = None,
        max_scale: Optional[int] = None,
    ) -> List[Any]:
        """Filter instances by scale range.
        
        Args:
            instances: List of problem instances.
            min_scale: Minimum scale (inclusive).
            max_scale: Maximum scale (inclusive).
        
        Returns:
            Filtered list of instances.
        """
        result = []
        for inst in instances:
            scale = self.get_instance_scale(inst)
            if min_scale is not None and scale < min_scale:
                continue
            if max_scale is not None and scale > max_scale:
                continue
            result.append(inst)
        return result
    
    def create_scale_curriculum(
        self,
        instances: List[Any],
        n_generations: int,
    ) -> List[int]:
        """Create a curriculum of scales for progressive training.
        
        Args:
            instances: Available instances.
            n_generations: Total number of training generations.
        
        Returns:
            List of scale levels for each generation.
        """
        n_levels = len(self.scale_levels)
        gens_per_level = n_generations // n_levels
        
        curriculum = []
        for i, scale in enumerate(self.scale_levels):
            n_gens = gens_per_level
            if i == n_levels - 1:
                # Last level gets remaining generations
                n_gens = n_generations - len(curriculum)
            curriculum.extend([scale] * n_gens)
        
        return curriculum

