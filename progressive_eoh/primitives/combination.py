#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combination class for combining primitives into complete algorithms."""

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import Primitive


@dataclass
class Combination:
    """A combination of primitives forming a complete algorithm.
    
    A Combination selects 2-4 primitives from the library and defines
    how they work together to solve the problem.
    
    Combination strategies:
    - Serial: Output of component A feeds into component B
    - Parallel: Multiple components compute independently, then aggregate
    - Conditional: Different components for different situations
    - Weighted: Weighted sum of component results
    """
    
    description: str             # How the combination works
    code: str                    # Complete algorithm code
    primitives_used: List[str]   # Names of primitives used
    combination_strategy: str    # "serial", "parallel", "conditional", "weighted", etc.
    fitness: float = float('inf')
    problem_type: str = ""
    generation: int = 0
    combination_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parent_ids: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "description": self.description,
            "code": self.code,
            "primitives_used": self.primitives_used,
            "combination_strategy": self.combination_strategy,
            "fitness": self.fitness,
            "problem_type": self.problem_type,
            "generation": self.generation,
            "combination_id": self.combination_id,
            "parent_ids": self.parent_ids,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Combination":
        """Create from dictionary."""
        return cls(
            description=data["description"],
            code=data["code"],
            primitives_used=data.get("primitives_used", []),
            combination_strategy=data.get("combination_strategy", "unknown"),
            fitness=data.get("fitness", float('inf')),
            problem_type=data.get("problem_type", ""),
            generation=data.get("generation", 0),
            combination_id=data.get("combination_id", uuid.uuid4().hex[:8]),
            parent_ids=data.get("parent_ids", []),
        )
    
    def __repr__(self) -> str:
        prims = ", ".join(self.primitives_used[:3])
        if len(self.primitives_used) > 3:
            prims += "..."
        return f"Combination([{prims}], strategy={self.combination_strategy}, fitness={self.fitness:.4f})"


class CombinationPopulation:
    """Population of combinations for evolutionary optimization."""
    
    def __init__(self, max_size: int = 10):
        """Initialize population.
        
        Args:
            max_size: Maximum population size.
        """
        self.combinations: List[Combination] = []
        self.max_size = max_size
    
    def add(self, combination: Combination) -> None:
        """Add a combination to the population."""
        self.combinations.append(combination)
        self._maintain_size()
    
    def _maintain_size(self) -> None:
        """Keep population within max size by removing worst performers."""
        if len(self.combinations) > self.max_size:
            self.combinations = sorted(
                self.combinations, 
                key=lambda c: c.fitness
            )[:self.max_size]
    
    def get_best(self) -> Optional[Combination]:
        """Get the best combination."""
        if not self.combinations:
            return None
        return min(self.combinations, key=lambda c: c.fitness)
    
    def get_top_k(self, k: int = 5) -> List[Combination]:
        """Get top-k combinations by fitness."""
        sorted_combs = sorted(self.combinations, key=lambda c: c.fitness)
        return sorted_combs[:k]
    
    def tournament_select(self, k: int = 2) -> Combination:
        """Tournament selection - select best from k random individuals."""
        import random
        tournament = random.sample(
            self.combinations, 
            min(k, len(self.combinations))
        )
        return min(tournament, key=lambda c: c.fitness)
    
    def get_diverse(self, k: int = 3) -> List[Combination]:
        """Get k diverse combinations."""
        if len(self.combinations) <= k:
            return self.combinations
        
        import random
        
        # Best one always included
        sorted_combs = sorted(self.combinations, key=lambda c: c.fitness)
        selected = [sorted_combs[0]]
        
        # Add diverse ones (different strategies or primitives)
        remaining = sorted_combs[1:]
        while len(selected) < k and remaining:
            # Find most different from selected
            best_diff = None
            best_score = -1
            
            for comb in remaining:
                # Count different primitives
                diff_score = 0
                for sel in selected:
                    diff = len(set(comb.primitives_used) - set(sel.primitives_used))
                    diff += (1 if comb.combination_strategy != sel.combination_strategy else 0)
                    diff_score += diff
                
                if diff_score > best_score:
                    best_score = diff_score
                    best_diff = comb
            
            if best_diff:
                selected.append(best_diff)
                remaining.remove(best_diff)
            else:
                break
        
        return selected
    
    def __len__(self) -> int:
        return len(self.combinations)
    
    def __iter__(self):
        return iter(self.combinations)
    
    def save(self, path: Path) -> None:
        """Save population to file."""
        data = {
            "combinations": [c.to_dict() for c in self.combinations],
            "max_size": self.max_size,
        }
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, path: Path) -> None:
        """Load population from file."""
        if not path.exists():
            return
        
        with open(path, 'r') as f:
            data = json.load(f)
        
        self.combinations = [
            Combination.from_dict(c) for c in data.get("combinations", [])
        ]
        self.max_size = data.get("max_size", 10)


