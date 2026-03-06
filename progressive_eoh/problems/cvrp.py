#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CVRP Problem implementation for progressive learning.

Capacitated Vehicle Routing Problem with ACO-based evaluation.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.spatial import distance_matrix as compute_distance_matrix

from .base import ProgressiveProblem
from ..prompts.cvrp_prompts import CVRPPrompts

# Add CVRP evaluation to path
CVRP_PATH = Path(__file__).parent.parent.parent / "cvrp_transfer_package"
sys.path.insert(0, str(CVRP_PATH))

try:
    from evaluation.aco import ACO
except ImportError:
    ACO = None
    print("Warning: CVRP ACO module not found. CVRP evaluation will not work.")


# Default parameters
CAPACITY = 50
N_ITERATIONS = 100
N_ANTS = 30


class CVRPProblem(ProgressiveProblem):
    """CVRP problem with ACO-based evaluation.
    
    Instance format:
    {
        "name": str,
        "demands": np.ndarray,      # (n,) demands, depot=0
        "coordinates": np.ndarray,  # (n, 2) coordinates
        "capacity": int,
        "n_customers": int,
    }
    """
    
    def __init__(
        self,
        n_pop: int = 10,
        curriculum_mode: str = "none",
        eval_budget: int = 20,
        training_mode: str = "curriculum",
        eval_mode: str = "curriculum",
        capacity: int = CAPACITY,
    ):
        """Initialize CVRP problem.
        
        Args:
            n_pop: Number of generations.
            curriculum_mode: Curriculum strategy.
            eval_budget: Number of instances per evaluation.
            training_mode: Training mode.
            eval_mode: Evaluation mode.
            capacity: Vehicle capacity.
        """
        self.capacity = capacity
        self._prompts = CVRPPrompts()
        super().__init__(
            n_pop=n_pop,
            curriculum_mode=curriculum_mode,
            eval_budget=eval_budget,
            training_mode=training_mode,
            eval_mode=eval_mode,
        )
    
    @property
    def prompts(self) -> CVRPPrompts:
        return self._prompts
    
    def _load_instances(self) -> None:
        """Load CVRP benchmark instances."""
        dataset_dir = CVRP_PATH / "dataset"
        
        # Load different scales
        scale_files = {
            20: ["val20_dataset.npy", "test20_dataset.npy"],
            50: ["val50_dataset.npy", "test50_dataset.npy"],
            100: ["val100_dataset.npy", "test100_dataset.npy"],
        }
        
        for scale, files in scale_files.items():
            for filename in files:
                filepath = dataset_dir / filename
                if not filepath.exists():
                    continue
                
                dataset = np.load(filepath)
                # dataset shape: (n_instances, n_nodes, 3)
                # [:, :, 0] = demands, [:, :, 1:] = coordinates
                
                for i in range(len(dataset)):
                    instance = {
                        "name": f"{filename.replace('.npy', '')}_{i}",
                        "demands": dataset[i, :, 0],
                        "coordinates": dataset[i, :, 1:],
                        "capacity": self.capacity,
                        "n_customers": len(dataset[i]) - 1,  # exclude depot
                    }
                    self.instances_all.append(instance)
                    
                    # Classify by scale (as difficulty)
                    difficulty = self._get_difficulty(scale)
                    self.instances_by_difficulty[difficulty].append(instance)
    
    def _get_difficulty(self, scale: int) -> str:
        """Map scale to difficulty level."""
        if scale <= 20:
            return "easy"
        elif scale <= 50:
            return "mid"
        else:
            return "hard"
    
    def _evaluate_on_instances(self, code: str, instances: List[Dict[str, Any]]) -> float:
        """Evaluate heuristic code on instances.
        
        Args:
            code: Python code defining heuristics function.
            instances: List of CVRP instances.
        
        Returns:
            Average route length (lower is better).
        """
        if ACO is None:
            return float('inf')
        
        # Compile the heuristic function
        try:
            local_vars = {'np': np}
            exec(code, local_vars)
            heuristic_func = local_vars.get('heuristics')
            if heuristic_func is None:
                return float('inf')
        except Exception as e:
            if hasattr(self, 'debug_mode') and self.debug_mode:
                print(f"Code compilation error: {e}")
            return float('inf')
        
        results = []
        for instance in instances:
            try:
                result = self._evaluate_single(heuristic_func, instance)
                results.append(result)
            except Exception as e:
                if hasattr(self, 'debug_mode') and self.debug_mode:
                    print(f"Evaluation error on {instance['name']}: {e}")
                results.append(float('inf'))
        
        # Return average (filter out inf for partial results)
        valid_results = [r for r in results if r < float('inf')]
        if not valid_results:
            return float('inf')
        
        return np.mean(valid_results)
    
    def _evaluate_single(
        self,
        heuristic_func,
        instance: Dict[str, Any],
    ) -> float:
        """Evaluate on a single instance."""
        coordinates = np.array(instance["coordinates"])
        demands = np.array(instance["demands"])
        capacity = instance["capacity"]
        
        # Compute distance matrix
        dist_mat = compute_distance_matrix(coordinates, coordinates)
        dist_mat[np.diag_indices_from(dist_mat)] = 1  # Avoid division by zero
        
        # Get heuristic matrix
        heu = heuristic_func(
            dist_mat.copy(),
            coordinates.copy(),
            demands.copy(),
            capacity,
        )
        
        # Sanitize heuristic matrix to prevent NaN in ACO
        # - Replace NaN/Inf with safe values
        # - Ensure all values are positive (negative values cause NaN when raised to non-integer power)
        heu = np.nan_to_num(heu, nan=1e-9, posinf=1e9, neginf=1e-9)
        heu = np.maximum(heu, 1e-9)  # Force all values to be positive
        
        # Run ACO
        aco = ACO(dist_mat, demands, heu, capacity, n_ants=N_ANTS)
        obj = aco.run(N_ITERATIONS)
        
        return obj.item() if hasattr(obj, 'item') else float(obj)
    
    def evaluate_full(self, code: str) -> float:
        """Evaluate on full benchmark."""
        if self.eval_mode == "hard_only":
            instances = self.instances_by_difficulty["hard"]
        else:
            instances = self.instances_all
        
        return self._evaluate_on_instances(code, instances)


# Alias for compatibility
CVRP = CVRPProblem

