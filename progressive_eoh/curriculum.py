#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Curriculum scheduler for progressive difficulty training."""

import random
from typing import Any, Dict, List

from .cfg import DIFFICULTY_LEVELS


class CurriculumScheduler:
    """Controls difficulty distribution across evolution generations.
    
    Implements curriculum learning by gradually shifting instance difficulty
    from easy to hard as evolution progresses.
    
    Supported modes:
        - "easy2hard": Three-phase schedule (easy -> mixed -> hard-weighted)
        - "linear": Linear interpolation from easy-only to uniform
        - "uniform": Fixed uniform distribution (for ablation)
    """
    
    def __init__(self, n_pop: int, mode: str = "easy2hard"):
        """Initialize scheduler.
        
        Args:
            n_pop: Total number of evolution generations.
            mode: Curriculum strategy ("easy2hard", "linear", "uniform").
        """
        self.n_pop = n_pop
        self.mode = mode
        
        if mode not in ("easy2hard", "linear", "uniform"):
            raise ValueError(f"Unknown curriculum mode: {mode}")
    
    def get_difficulty_weights(self, pop_idx: int) -> Dict[str, float]:
        """Get difficulty distribution weights for current generation.
        
        Args:
            pop_idx: Current generation index (0-based).
            
        Returns:
            Dict mapping difficulty level to weight (sums to 1.0).
        """
        if self.mode == "uniform":
            return {"easy": 0.33, "mid": 0.34, "hard": 0.33}
        
        ratio = (pop_idx + 1) / self.n_pop
        
        if self.mode == "easy2hard":
            return self._easy2hard_weights(ratio)
        elif self.mode == "linear":
            return self._linear_weights(ratio)
        
        return {"easy": 0.33, "mid": 0.34, "hard": 0.33}
    
    def _easy2hard_weights(self, ratio: float) -> Dict[str, float]:
        """Three-phase curriculum: easy -> mixed -> hard-weighted."""
        if ratio <= 0.3:
            # Phase 1: Focus on easy instances
            return {"easy": 0.8, "mid": 0.2, "hard": 0.0}
        elif ratio <= 0.7:
            # Phase 2: Gradual introduction of harder instances
            return {"easy": 0.4, "mid": 0.4, "hard": 0.2}
        else:
            # Phase 3: Full difficulty exposure with hard emphasis
            return {"easy": 0.2, "mid": 0.3, "hard": 0.5}
    
    def _linear_weights(self, ratio: float) -> Dict[str, float]:
        """Linear transition from easy-only to uniform."""
        # Start: easy=1.0, mid=0.0, hard=0.0
        # End: easy=0.33, mid=0.34, hard=0.33
        easy = 1.0 - 0.67 * ratio
        mid = 0.34 * ratio
        hard = 0.33 * ratio
        return {"easy": easy, "mid": mid, "hard": hard}
    
    def sample_instances(
        self,
        pop_idx: int,
        instances_by_difficulty: Dict[str, List[Any]],
        total_budget: int,
    ) -> List[Any]:
        """Sample instances according to current difficulty distribution.
        
        Args:
            pop_idx: Current generation index.
            instances_by_difficulty: Dict mapping difficulty to instance lists.
            total_budget: Total number of instances to sample.
            
        Returns:
            List of sampled instances.
        """
        weights = self.get_difficulty_weights(pop_idx)
        
        n_easy = int(total_budget * weights["easy"])
        n_mid = int(total_budget * weights["mid"])
        n_hard = total_budget - n_easy - n_mid  # remainder goes to hard
        
        chosen = []
        
        for difficulty, n_sample in [("easy", n_easy), ("mid", n_mid), ("hard", n_hard)]:
            available = instances_by_difficulty.get(difficulty, [])
            if available:
                n_actual = min(n_sample, len(available))
                if n_actual > 0:
                    chosen.extend(random.sample(available, n_actual))
        
        return chosen
    
    def get_phase_description(self, pop_idx: int) -> str:
        """Get human-readable description of current phase."""
        weights = self.get_difficulty_weights(pop_idx)
        return (
            f"Gen {pop_idx}: "
            f"easy={weights['easy']:.0%}, "
            f"mid={weights['mid']:.0%}, "
            f"hard={weights['hard']:.0%}"
        )

