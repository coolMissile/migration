#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Base classes for primitive discovery framework."""

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class Primitive:
    """A reusable algorithmic component (5-15 lines of code).
    
    Primitives are small, composable functions that can be combined
    to form complete algorithms. They are discovered and evolved by LLM.
    
    Example primitives:
    - Distance processing: inverse_distance, log_distance, normalized_distance
    - Scoring: greedy_score, lookahead_score, entropy_score
    - Aggregation: weighted_sum, softmax_select, rank_based
    """
    
    name: str                    # LLM-generated name, e.g., "distance_ratio_scorer"
    description: str             # What it does and when to use it
    code: str                    # 5-15 lines of Python code
    fitness: float = float('inf')  # Evaluation score (lower is better)
    problem_type: str = ""       # TSP, BPP, FSSP, CVRP
    generation: int = 0          # When it was discovered
    primitive_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    parent_ids: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "code": self.code,
            "fitness": self.fitness,
            "problem_type": self.problem_type,
            "generation": self.generation,
            "primitive_id": self.primitive_id,
            "parent_ids": self.parent_ids,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Primitive":
        """Create from dictionary."""
        return cls(
            name=data["name"],
            description=data["description"],
            code=data["code"],
            fitness=data.get("fitness", float('inf')),
            problem_type=data.get("problem_type", ""),
            generation=data.get("generation", 0),
            primitive_id=data.get("primitive_id", uuid.uuid4().hex[:8]),
            parent_ids=data.get("parent_ids", []),
        )
    
    def __repr__(self) -> str:
        return f"Primitive({self.name}, fitness={self.fitness:.4f})"


class PrimitiveLibrary:
    """Library for storing and managing discovered primitives.
    
    The library maintains a collection of primitives and provides
    methods for adding, retrieving, and selecting primitives for
    combination.
    """
    
    def __init__(self, save_path: Optional[Path] = None):
        """Initialize primitive library.
        
        Args:
            save_path: Path to save/load library state.
        """
        self.primitives: List[Primitive] = []
        self.save_path = save_path
    
    def add(self, primitive: Primitive) -> None:
        """Add a primitive to the library."""
        self.primitives.append(primitive)
    
    def get_all(self) -> List[Primitive]:
        """Get all primitives."""
        return self.primitives
    
    def get_top_k(self, k: int = 5) -> List[Primitive]:
        """Get top-k primitives by fitness (lower is better)."""
        sorted_prims = sorted(self.primitives, key=lambda p: p.fitness)
        return sorted_prims[:k]
    
    def get_diverse(self, k: int = 5) -> List[Primitive]:
        """Get k diverse primitives (mix of best and random).
        
        Selects some top performers and some random ones for diversity.
        """
        if len(self.primitives) <= k:
            return self.primitives
        
        import random
        
        # Get top half from best performers
        sorted_prims = sorted(self.primitives, key=lambda p: p.fitness)
        n_top = k // 2
        selected = sorted_prims[:n_top]
        
        # Get remaining from random selection
        remaining = [p for p in self.primitives if p not in selected]
        n_random = k - n_top
        if remaining and n_random > 0:
            selected.extend(random.sample(remaining, min(n_random, len(remaining))))
        
        return selected
    
    def get_by_generation(self, generation: int) -> List[Primitive]:
        """Get primitives discovered at a specific generation."""
        return [p for p in self.primitives if p.generation == generation]
    
    def get_by_fitness_range(
        self, 
        min_fitness: float = 0, 
        max_fitness: float = float('inf')
    ) -> List[Primitive]:
        """Get primitives within a fitness range."""
        return [
            p for p in self.primitives 
            if min_fitness <= p.fitness <= max_fitness
        ]
    
    def __len__(self) -> int:
        return len(self.primitives)
    
    def __iter__(self):
        return iter(self.primitives)
    
    def save(self) -> None:
        """Save library to file."""
        if self.save_path is None:
            return
        
        data = {
            "primitives": [p.to_dict() for p in self.primitives]
        }
        
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.save_path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self) -> None:
        """Load library from file."""
        if self.save_path is None or not self.save_path.exists():
            return
        
        with open(self.save_path, 'r') as f:
            data = json.load(f)
        
        self.primitives = [
            Primitive.from_dict(p) for p in data.get("primitives", [])
        ]
    
    def summary(self) -> str:
        """Get a summary of the library."""
        if not self.primitives:
            return "Empty library"
        
        best = min(self.primitives, key=lambda p: p.fitness)
        return (
            f"Library: {len(self.primitives)} primitives, "
            f"best fitness: {best.fitness:.4f} ({best.name})"
        )


