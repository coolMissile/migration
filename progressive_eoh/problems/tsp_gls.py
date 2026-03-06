#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TSP-GLS Problem - uses Guided Local Search framework from EoH.

This module implements TSP evaluation using GLS, which evolves the
`update_edge_distance` heuristic function.

Key differences from greedy construction:
- Uses local search (2-opt + relocate) for iterative improvement
- Evolves a perturbation/penalty function to escape local optima
- Returns Gap percentage: (best_cost / optimal - 1) * 100
"""

import json
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional
from progressive_eoh.gls import gls_evol
import numpy as np
from progressive_eoh.gls.gls_operators import two_opt_a2a, relocate_a2a


# Path to fixed instances (project_root/fixed_instances/tsp)
FIXED_INSTANCES_DIR = Path(__file__).parent.parent.parent / "fixed_instances" / "tsp"



class TSPGLSProblem:
    """TSP problem using Guided Local Search framework.
    
    Evolves: update_edge_distance(edge_distance, local_opt_tour, edge_n_used)
    Returns: Average Gap percentage across instances
    """
    
    def __init__(
        self,
        n_instances: int = 5,
        time_limit: float = 10.0,
        max_iterations: int = 100,
        perturbation_moves: int = 1,
        neighbor_size: int = 100,
        debug_mode: bool = True,
    ):
        """Initialize TSP-GLS problem.
        
        Args:
            n_instances: Number of instances to evaluate on
            time_limit: Maximum seconds per instance
            max_iterations: Maximum GLS iterations per instance
            perturbation_moves: Moves per perturbation step
            neighbor_size: Size of neighbor matrix
            debug_mode: Print debug information
        """
        self.n_instances = n_instances
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        self.perturbation_moves = perturbation_moves
        self.neighbor_size = neighbor_size
        self.debug_mode = debug_mode
        
        # Load fixed instances
        self.instances = {"easy": [], "mid": [], "hard": []}
        self._load_fixed_instances()
        
        # Build instance family mapping (hard -> easy/mid decompositions)
        self.instance_families = {}
        self._build_instance_families()
        
        # Prompts for LLM evolution
        self.prompt_task = (
            "Task: Given an edge distance matrix and a local optimal route, "
            "please help me design a strategy to update the distance matrix to "
            "avoid being trapped in the local optimum with the final goal of "
            "finding a tour with minimized distance. "
            "You should create a heuristic for me to update the edge distance matrix."
        )
        self.prompt_func_name = "update_edge_distance"
        self.prompt_func_inputs = ["edge_distance", "local_opt_tour", "edge_n_used"]
        self.prompt_func_outputs = ["updated_edge_distance"]
        self.prompt_inout_inf = (
            "'local_opt_tour' includes the local optimal tour of IDs, "
            "'edge_distance' and 'edge_n_used' are matrices, "
            "'edge_n_used' includes the number of each edge used during permutation. "
            "All are Numpy arrays."
        )

    
    def _load_fixed_instances(self):
        """Load fixed instances from JSON files.
        
        For non-EUC_2D instances (ATT, CEIL_2D, GEO), regenerate the distance
        matrix using the correct distance calculation to match TSPLIB optimal values.
        """
        for difficulty in ["easy", "mid", "hard"]:
            path = FIXED_INSTANCES_DIR / f"{difficulty}.json"
            if not path.exists():
                print(f"WARNING: {path} not found")
                continue
            
            with open(path) as f:
                raw_instances = json.load(f)
            
            for inst in raw_instances:
                coords = np.array(inst["coordinates"])
                distance_type = inst.get("distance_type", "EUC_2D")
                
                # For non-EUC_2D types, regenerate distance matrix
                if distance_type in ("ATT", "CEIL_2D", "GEO"):
                    distances = self._generate_distance_matrix(coords, distance_type)
                else:
                    distances = np.array(inst["distances"])
                
                processed = {
                    "name": inst["name"],
                    "coordinates": coords,
                    "distances": distances,
                    "n_cities": inst["n_cities"],
                    "optimal": inst.get("optimal"),
                    "distance_type": distance_type,
                }
                self.instances[difficulty].append(processed)
            
            print(f"Loaded {len(self.instances[difficulty])} {difficulty} instances for GLS")

    
    def _generate_distance_matrix(self, coords: np.ndarray, distance_type: str) -> np.ndarray:
        """Generate distance matrix using correct distance type."""
        n = len(coords)
        dist = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                d = self._compute_distance(coords[i], coords[j], distance_type)
                dist[i, j] = d
                dist[j, i] = d
        
        return dist
    
    def _compute_distance(self, c1: np.ndarray, c2: np.ndarray, distance_type: str) -> float:
        """Compute distance between two points using specified type."""
        if distance_type == "ATT":
            dx, dy = c1[0] - c2[0], c1[1] - c2[1]
            r = np.sqrt((dx * dx + dy * dy) / 10.0)
            t = int(r + 0.5)
            return t + 1 if t < r else t
        elif distance_type == "CEIL_2D":
            return int(np.ceil(np.linalg.norm(c1 - c2)))
        elif distance_type == "GEO":
            PI = 3.141592
            RRR = 6378.388
            def to_radians(coord):
                deg = int(coord)
                minute = coord - deg
                return PI * (deg + 5.0 * minute / 3.0) / 180.0
            lat1, lon1 = to_radians(c1[0]), to_radians(c1[1])
            lat2, lon2 = to_radians(c2[0]), to_radians(c2[1])
            q1 = np.cos(lon1 - lon2)
            q2 = np.cos(lat1 - lat2)
            q3 = np.cos(lat1 + lat2)
            return int(RRR * np.arccos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)
        else:  # EUC_2D
            return np.linalg.norm(c1 - c2)
    
    def _tour_cost(self, dist_matrix: np.ndarray, tour: np.ndarray) -> float:
        """Calculate tour cost from route representation."""
        cost = 0.0
        n = dist_matrix.shape[0]
        s = 0
        for i in range(n):
            e = int(tour[s, 1])
            cost += dist_matrix[s, e]
            s = e
        return cost
    
    def _solve_instance(
        self,
        instance: Dict,
        heuristic_module: Any,
    ) -> float:
        """Solve single instance using GLS with evolved heuristic.
        
        Returns: Gap percentage
        """
        coords = instance["coordinates"]
        dist_matrix = instance["distances"]
        optimal = instance.get("optimal")
        n = len(coords)
        
        # if optimal is None or optimal <= 0:
        #     print(f"Instance {instance['name']} has no valid optimal value.")
        #     return float('inf')
        
        # Generate initial solution using nearest neighbor
        init_tour = gls_evol.nearest_neighbor_2End(dist_matrix, 0).astype(int)
        init_cost = self._tour_cost(dist_matrix, init_tour)
        
        # Generate neighbor matrix
        nb = min(self.neighbor_size, n - 1)
        nearest_indices = np.argsort(dist_matrix, axis=1)[:, 1:nb+1].astype(int)
        
        # Run GLS
        try:
            best_tour, best_cost, _ = gls_evol.guided_local_search(
                coords, dist_matrix, nearest_indices,
                init_tour, init_cost,
                time.time() + self.time_limit,
                self.max_iterations,
                self.perturbation_moves,
                first_improvement=False,
                guide_algorithm=heuristic_module,
            )
            if optimal is None or optimal <= 0:
                return best_cost

            gap = (best_cost / optimal - 1) * 100
            return gap

        except Exception as e:
            if self.debug_mode:
                print(f"GLS error: {e}")
            return float('inf')
    
    def evaluate(self, code_string: str, difficulty: str = "hard") -> Optional[float]:
        """Evaluate heuristic code on instances.
        
        Args:
            code_string: Python code containing update_edge_distance function
            difficulty: "easy", "mid", or "hard"
            
        Returns:
            Average Gap percentage, or None if evaluation failed
        """
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                print(f"Evaluating on {difficulty} instances...")
                # Create module from code
                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module
                
                # Get instances to evaluate
                instances = self.instances.get(difficulty, [])
                if not instances:
                    print(f"No instances for difficulty: {difficulty}")
                    return None
                
                # Sample if needed
                if len(instances) > self.n_instances:
                    import random
                    instances = random.sample(instances, self.n_instances)
                
                # Evaluate on each instance
                gaps = []
                for inst in instances:
                    gap  =  self._solve_instance(inst, heuristic_module)
                    for i in range(3):
                        tmp = self._solve_instance(inst, heuristic_module)
                        if tmp > gap:
                            gap = tmp
                    if gap < float('inf'):
                        gaps.append(gap)
                
                if not gaps:
                    return None

                return float(np.mean(gaps))
                
        except Exception as e:
            print(f"Evaluation error: {e}")
            if self.debug_mode:
                print(f"Evaluation error: {e}")
            return None
    
    def evaluate_all_hard(self, code_string: str,json_file_name=None) -> Optional[float]:
        """Evaluate on ALL hard instances (no sampling)."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module
                
                gaps = []
                for inst in self.instances["hard"]:
                    gap = self._solve_instance(inst, heuristic_module)
                    for i in range(3):
                        tmp = self._solve_instance(inst, heuristic_module)
                        if tmp > gap:
                            gap = tmp
                    if gap < float('inf'):
                        gaps.append(gap)
                
                if not gaps:
                    return None
                
                return float(np.mean(gaps))
                
        except Exception as e:
            if self.debug_mode:
                print(f"Evaluation error: {e}")
            return None

    def _build_instance_families(self):
        """Build mapping from hard instances to their easy/mid decompositions."""
        # Initialize from hard instances
        for h in self.instances["hard"]:
            self.instance_families[h["name"]] = {
                "hard": h,
                "easy": [],
                "mid": [],
                "optimal": h.get("optimal"),
                "distance_type": h.get("distance_type", "EUC_2D"),
            }
        
        # Link easy instances to parents
        for e in self.instances["easy"]:
            # Extract parent name: TSP_level_5_p654_easy_0 -> TSP_level_5_p654
            parts = e["name"].rsplit("_", 2)
            if len(parts) >= 3 and parts[1] == "easy":
                parent = parts[0]
                if parent in self.instance_families:
                    self.instance_families[parent]["easy"].append(e)
        
        # Link mid instances to parents
        for m in self.instances["mid"]:
            parts = m["name"].rsplit("_", 2)
            if len(parts) >= 3 and parts[1] == "mid":
                parent = parts[0]
                if parent in self.instance_families:
                    self.instance_families[parent]["mid"].append(m)
        
        if self.debug_mode:
            print(f"Built {len(self.instance_families)} instance families")
    
    def get_family_names(self) -> List[str]:
        """Get list of all instance family names (hard instance names)."""
        return list(self.instance_families.keys())
    
    def evaluate_family(self, code_string: str, family_name: str, difficulty: str) -> Optional[float]:
        """Evaluate heuristic on a specific instance family at given difficulty.
        
        Args:
            code_string: Python code containing update_edge_distance
            family_name: Name of the hard instance (e.g., "TSP_level_5_p654")
            difficulty: "easy", "mid", or "hard"
            
        Returns:
            For hard: Gap percentage
            For easy/mid: Average tour cost (lower is better)
        """
        family = self.instance_families.get(family_name)
        if not family:
            return None
        
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module
                
                if difficulty == "hard":
                    # Single hard instance - return Gap
                    return self._solve_instance(family["hard"], heuristic_module)
                else:
                    # Easy or mid - return average tour cost (no optimal for these)
                    instances = family.get(difficulty, [])
                    if not instances:
                        return None
                    
                    costs = []
                    for inst in instances:
                        cost = self._get_tour_cost(inst, heuristic_module)
                        if cost < float('inf'):
                            costs.append(cost)
                    
                    return float(np.mean(costs)) if costs else None
                    
        except Exception as e:
            if self.debug_mode:
                print(f"Family evaluation error: {e}")
            return None
    
    def _get_tour_cost(self, instance: Dict, heuristic_module: Any) -> float:
        """Get tour cost using GLS (without Gap calculation).
        
        Used for easy/mid instances that don't have optimal values.
        """
        coords = instance["coordinates"]
        dist_matrix = instance["distances"]
        n = len(coords)
        
        try:
            init_tour = gls_evol.nearest_neighbor_2End(dist_matrix, 0).astype(int)
            init_cost = self._tour_cost(dist_matrix, init_tour)
            
            nb = min(self.neighbor_size, n - 1)
            nearest_indices = np.argsort(dist_matrix, axis=1)[:, 1:nb+1].astype(int)
            
            best_tour, best_cost, _ = gls_evol.guided_local_search(
                coords, dist_matrix, nearest_indices,
                init_tour, init_cost,
                time.time() + self.time_limit,
                self.max_iterations,
                self.perturbation_moves,
                first_improvement=False,
                guide_algorithm=heuristic_module,
            )
            return best_cost
        except:
            return float('inf')






# Default heuristic for testing
DEFAULT_HEURISTIC = '''
import numpy as np
def update_edge_distance(edge_distance: np.ndarray, local_opt_tour: np.ndarray, edge_n_used: np.ndarray) -> np.ndarray:\n    \"\"\"\n    Design a novel algorithm to update the distance matrix.\n\n    Args:\n    edge_distance: A matrix of the distance.\n    local_opt_tour: An array of the local optimal tour of IDs.\n    edge_n_used: A matrix of the number of each edge used during permutation.\n\n    Return:\n    updated_edge_distance: A matrix of the updated distance.\n    \"\"\"\n    updated_edge_distance = edge_distance.copy()\n    perturbation_factor = 0.05  # Stochastic perturbation factor\n\n    for i in range(len(local_opt_tour) - 1):\n        edge = (local_opt_tour[i], local_opt_tour[i + 1])\n        updated_edge_distance[edge] *= 1.1  # Increase distance of used edges\n\n    # Apply a random perturbation to all edges\n    random_adjustment = np.random.uniform(-perturbation_factor, perturbation_factor, edge_distance.shape)\n    updated_edge_distance += random_adjustment\n    \n    # Ensure no distances become negative\n    updated_edge_distance = np.clip(updated_edge_distance, a_min=0, a_max=None)\n\n    return updated_edge_distance\n\n
'''


if __name__ == "__main__":
    # Quick test
    print("Testing TSP-GLS Problem...")
    
    problem = TSPGLSProblem(n_instances=2, time_limit=5, max_iterations=50, debug_mode=True)
    
    print(f"\nInstances loaded:")
    for d, insts in problem.instances.items():
        print(f"  {d}: {len(insts)}")
        if d == "hard":
            for inst in insts:
                print(f"    {inst['name']}")


    print("\nTesting default heuristic...")
    gap = problem.evaluate_all_hard(DEFAULT_HEURISTIC)
    print(f"Average Gap on hard: {gap:.2f}%" if gap else "Evaluation failed")
