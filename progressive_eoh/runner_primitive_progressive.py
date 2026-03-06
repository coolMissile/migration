#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runner for PROGRESSIVE primitive discovery - truly progressive learning.

Uses FIXED instance sets decomposed from Hard instances:
- Phase 1: Evaluate on fixed EASY instances (decomposed from Hard)
- Phase 2: Evaluate on fixed MID instances (decomposed from Hard)
- Phase 3: Evaluate on fixed HARD instances (same as Baseline)

Key guarantee: No random sampling - every generation uses ALL fixed instances.
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent  # 回到 migration 目录
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))



import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from progressive_eoh.cfg import EC_N_POP, EC_POP_SIZE, EVAL_BUDGET_PER_GEN
from progressive_eoh.primitives.base import Primitive, PrimitiveLibrary
from progressive_eoh.primitives.combination import Combination, CombinationPopulation
from progressive_eoh.primitive_evolution import PrimitiveEvolution

from progressive_eoh.problems import BPPProblem, TSPProblem, FSSPProblem, CVRPProblem
from progressive_eoh.problems.tsp_gls import TSPGLSProblem
from progressive_eoh.prompts import BPPPrompts, TSPPrompts, FSSPPrompts, CVRPPrompts


# Path to fixed instances
FIXED_INSTANCES_DIR = Path(__file__).parent.parent / "fixed_instances"

# Problem configuration with wrapper templates
PROBLEM_CONFIG = {
    "tsp": {
        "problem_class": TSPGLSProblem,  # Use GLS-based problem
        "prompts_class": TSPPrompts,
        "func_name": "update_edge_distance",
        "func_inputs": ["edge_distance", "local_opt_tour", "edge_n_used"],
        "func_outputs": ["updated_edge_distance"],
        "scale_levels": [50, 150, 500],  # Easy, Mid, Hard city counts
        # Wrapper to evaluate primitives in GLS context
        "primitive_wrapper": '''
import numpy as np

{primitive_code}

def update_edge_distance(edge_distance, local_opt_tour, edge_n_used):
    """Update edge distances to escape local optima in GLS.
    
    Args:
        edge_distance: Current distance matrix (np.ndarray)
        local_opt_tour: Current local optimal tour (np.ndarray of node IDs)
        edge_n_used: Usage count matrix for edges (np.ndarray)
    
    Returns:
        updated_edge_distance: Modified distance matrix
    """
    n = len(edge_distance)
    updated = edge_distance.copy()
    
    # Apply penalty based on edge usage to escape local optima
    lambda_param = 0.1
    updated = updated + lambda_param * edge_n_used * edge_distance
    
    return updated
''',
    },
    "bpp": {

        "problem_class": BPPProblem,
        "prompts_class": BPPPrompts,
        "func_name": "score",
        "func_inputs": ["item", "bins"],
        "func_outputs": ["priorities"],
        "scale_levels": [50, 100, 200],
        "primitive_wrapper": '''
import numpy as np

{primitive_code}

def score(item, bins):
    """Wrapper to evaluate primitive."""
    priorities = []
    for remaining in bins:
        if remaining >= item:
            # Best fit: prefer bins with less waste
            priorities.append(-(remaining - item))
        else:
            priorities.append(-float('inf'))
    return priorities
''',
    },
    "fssp": {
        "problem_class": FSSPProblem,
        "prompts_class": FSSPPrompts,
        "func_name": "get_matrix_and_jobs",
        "func_inputs": ["sequence", "tasks", "n_machines", "n_jobs"],
        "func_outputs": ["perturbed_tasks", "jobs_to_perturb"],
        "scale_levels": [10, 30, 50],
        "primitive_wrapper": '''
import numpy as np

{primitive_code}

def get_matrix_and_jobs(sequence, tasks, n_machines, n_jobs):
    """Wrapper for GLS perturbation."""
    # Identify critical jobs by total processing time
    total_times = np.sum(tasks, axis=1)
    critical_jobs = np.argsort(total_times)[-min(5, n_jobs):]
    return tasks, list(critical_jobs)
''',
    },
    "cvrp": {
        "problem_class": CVRPProblem,
        "prompts_class": CVRPPrompts,
        "func_name": "heuristics",
        "func_inputs": ["distance_matrix", "coordinates", "demands", "capacity"],
        "func_outputs": ["heuristic_matrix"],
        "scale_levels": [20, 50, 100],
        "primitive_wrapper": '''
import numpy as np

{primitive_code}

def heuristics(distance_matrix, coordinates, demands, capacity):
    """Wrapper to evaluate primitive."""
    n = len(distance_matrix)
    heuristic_matrix = 1.0 / (distance_matrix + 1e-10)
    np.fill_diagonal(heuristic_matrix, 0)
    return heuristic_matrix
''',
    },
}


class ProgressivePrimitiveRunner:
    """Runner with TRUE progressive learning across scales.
    
    Uses FIXED instances decomposed from Hard:
    - Phase 1: ALL fixed Easy instances (no sampling)
    - Phase 2: ALL fixed Mid instances (no sampling)
    - Phase 3: ALL fixed Hard instances (no sampling)
    """
    
    def __init__(
        self,
        problem_type: str,
        n_pop: int = 15,
        pop_size: int = 8,
        eval_budget: int = 20,
        output_dir: str = None,
        debug_mode: bool = True,
        phase1_gens: int = None,
        phase2_gens: int = None,
        phase3_gens: int = None,
        use_fixed_instances: bool = True,
    ):
        self.problem_type = problem_type
        self.n_pop = n_pop
        self.pop_size = pop_size
        self.eval_budget = eval_budget
        self.debug_mode = debug_mode
        self.use_fixed_instances = use_fixed_instances
        
        # Custom phase allocation (if provided)
        if phase1_gens is not None and phase2_gens is not None and phase3_gens is not None:
            self.phase1_gens = phase1_gens
            self.phase2_gens = phase2_gens
            self.phase3_gens = phase3_gens
            self.n_pop = phase1_gens + phase2_gens + phase3_gens
        else:
            self.phase1_gens = n_pop // 3
            self.phase2_gens = n_pop // 3
            self.phase3_gens = n_pop - self.phase1_gens - self.phase2_gens
        
        config = PROBLEM_CONFIG[problem_type]
        self.func_name = config["func_name"]
        self.func_inputs = config["func_inputs"]
        self.func_outputs = config["func_outputs"]
        self.scale_levels = config["scale_levels"]
        self.primitive_wrapper = config["primitive_wrapper"]
        
        # Create problem with CURRICULUM mode for progressive learning
        # TSP uses specialized GLS-based problem class
        if problem_type == "tsp":
            self.problem = config["problem_class"](
                n_instances=5,          # Instances per evaluation during evolution
                time_limit=10.0,        # Seconds per instance
                max_iterations=100,     # GLS iterations per instance
                debug_mode=debug_mode,
            )
        else:
            self.problem = config["problem_class"](
                n_pop=n_pop,
                curriculum_mode="none",  # We'll manually control difficulty
                eval_budget=eval_budget,
                training_mode="curriculum",  # Use curriculum for training
                eval_mode="hard_only",  # Final eval on hard
            )

        
        # Load fixed instances
        self.fixed_instances = {"easy": None, "mid": None, "hard": None}
        if use_fixed_instances:
            self._load_fixed_instances()
        
        prompts = config["prompts_class"]()
        self.task_description = prompts.prompt_task
        self.input_output_info = getattr(prompts, 'prompt_inout_inf', '')
        
        self.evolution = PrimitiveEvolution(
            problem_type=problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            input_output_info=self.input_output_info,
            debug_mode=debug_mode,
        )
        
        self.primitive_library = PrimitiveLibrary()
        self.combination_population = CombinationPopulation(max_size=pop_size * 2)
        
        if output_dir:
            self.output_dir = Path(output_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = Path(f"results/{problem_type}_progressive_{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {
            "problem_type": problem_type,
            "n_pop": n_pop,
            "pop_size": pop_size,
            "eval_budget": eval_budget,
            "progressive": True,
            "use_fixed_instances": use_fixed_instances,
            "n_fixed_instances": {
                "easy": len(self.fixed_instances["easy"]) if self.fixed_instances["easy"] else 0,
                "mid": len(self.fixed_instances["mid"]) if self.fixed_instances["mid"] else 0,
                "hard": len(self.fixed_instances["hard"]) if self.fixed_instances["hard"] else 0,
            },
            "generations": [],
            "best_primitive_fitness": float('inf'),
            "best_combination_fitness": float('inf'),
            "final_fitness": float('inf'),
        }
    
    def _load_fixed_instances(self):
        """Load fixed instances from JSON files."""
        instance_dir = FIXED_INSTANCES_DIR / self.problem_type
        
        for difficulty in ["easy", "mid", "hard"]:
            path = instance_dir / f"{difficulty}.json"
            if not path.exists():
                print(f"WARNING: Fixed {difficulty} instances not found at {path}")
                continue
            
            with open(path) as f:
                raw_instances = json.load(f)
            
            # Convert back to numpy arrays where needed
            converted = []
            for inst in raw_instances:
                inst_converted = {}
                for key, value in inst.items():
                    if key in ['coordinates', 'distances', 'tasks', 'demands'] and isinstance(value, list):
                        inst_converted[key] = np.array(value)
                    else:
                        inst_converted[key] = value
                converted.append(inst_converted)
            
            self.fixed_instances[difficulty] = converted
            print(f"Loaded {len(converted)} fixed {difficulty} instances")
        
        # Build instance family mapping (TSP only)
        if self.problem_type == "tsp":
            self._build_instance_families()
    
    def _build_instance_families(self):
        """Build mapping from parent Hard instance to its Easy/Mid decompositions."""
        self.instance_families = {}
        
        # Initialize from hard instances
        for h in self.fixed_instances.get("hard", []):
            self.instance_families[h["name"]] = {
                "hard": h,
                "easy": [],
                "mid": [],
                "optimal": h.get("optimal"),
                "distance_type": h.get("distance_type", "EUC_2D"),
            }
        
        # Link easy instances to parents
        for e in self.fixed_instances.get("easy", []):
            parent = e.get("parent")
            if parent and parent in self.instance_families:
                self.instance_families[parent]["easy"].append(e)
        
        # Link mid instances to parents
        for m in self.fixed_instances.get("mid", []):
            parent = m.get("parent")
            if parent and parent in self.instance_families:
                self.instance_families[parent]["mid"].append(m)
        
        print(f"Built {len(self.instance_families)} instance families")

    @staticmethod
    def _late_exploration_rate(phase_progress: float, max_rate: float = 0.75) -> float:
        """Increase exploration only in the later half of a phase."""
        progress = min(max(phase_progress, 0.0), 1.0)
        if progress <= 0.5:
            return 0.0
        return max_rate * ((progress - 0.5) / 0.5)

    def _select_primitives(self, k: int, exploration_rate: float) -> List[Primitive]:
        """Select primitives with late-stage random exploration."""
        all_prims = self.primitive_library.get_all()
        if len(all_prims) <= k:
            return all_prims
        if random.random() < exploration_rate:
            return random.sample(all_prims, k)
        return self.primitive_library.get_diverse(k)

    def _select_combinations(self, k: int, exploration_rate: float) -> List[Combination]:
        """Select combinations with late-stage random exploration."""
        all_combs = self.combination_population.combinations
        if len(all_combs) <= k:
            return all_combs
        if random.random() < exploration_rate:
            return random.sample(all_combs, k)
        return self.combination_population.get_diverse(k)

    def _select_combination(self, exploration_rate: float) -> Optional[Combination]:
        """Select one combination, reducing best-only bias in late generations."""
        if len(self.combination_population) == 0:
            return None
        if random.random() < exploration_rate:
            return random.choice(self.combination_population.combinations)
        return self.combination_population.tournament_select()

    def _select_repair_target(self, exploration_rate: float) -> Optional[Combination]:
        """Select repair target; late stage samples more from weak tails."""
        if len(self.combination_population) == 0:
            return None
        ranked = sorted(self.combination_population.combinations, key=lambda c: c.fitness)
        if random.random() < exploration_rate:
            tail = ranked[max(1, len(ranked) // 2):]
            return random.choice(tail)
        return ranked[-1]
    
    def run(self):
        """Run progressive primitive discovery."""
        print(f"\n{'='*60}")
        print(f"PROGRESSIVE PRIMITIVE DISCOVERY: {self.problem_type.upper()}")
        print(f"{'='*60}")
        print(f"Generations: {self.n_pop}, Pop: {self.pop_size}")
        print(f"Phase allocation: P1={self.phase1_gens}, P2={self.phase2_gens}, P3={self.phase3_gens}")
        print(f"Scale levels: {self.scale_levels}")
        print(f"Output: {self.output_dir}")
        print(f"{'='*60}")
        
        generation = 0
        
        # Phase 1: EASY instances
        print(f"\n{'='*50}")
        print(f"PHASE 1: PRIMITIVE DISCOVERY (Easy Instances) - {self.phase1_gens} gens")
        print(f"{'='*50}")
        
        for pg in range(self.phase1_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P1:{pg+1}/{self.phase1_gens}) [EASY] ---")
            self._run_phase1(generation, difficulty="easy")
            self._save_progress(generation)
        
        # Phase 2: MID instances
        print(f"\n{'='*50}")
        print(f"PHASE 2: COMBINATION EVOLUTION (Mid Instances) - {self.phase2_gens} gens")
        print(f"{'='*50}")
        
        for pg in range(self.phase2_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P2:{pg+1}/{self.phase2_gens}) [MID] ---")
            self._run_phase2(
                generation,
                difficulty="mid",
                phase_progress=(pg + 1) / max(1, self.phase2_gens),
            )
            self._save_progress(generation)
        
        # Phase 3: HARD instances
        print(f"\n{'='*50}")
        print(f"PHASE 3: HARD OPTIMIZATION - {self.phase3_gens} gens")
        print(f"{'='*50}")
        
        for pg in range(self.phase3_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P3:{pg+1}/{self.phase3_gens}) [HARD] ---")
            self._run_phase3(
                generation,
                difficulty="hard",
                phase_progress=(pg + 1) / max(1, self.phase3_gens),
            )
            self._save_progress(generation)
        
        # Final evaluation
        self._final_evaluation()
        self._save_results()
        
        return self.results
    
    def _get_instances(self, difficulty: str) -> List[Any]:
        """Get ALL fixed instances for specified difficulty (no sampling!)."""
        # Use fixed instances if available
        if self.fixed_instances.get(difficulty):
            return self.fixed_instances[difficulty]  # Return ALL, no sampling!
        
        # Fallback to original behavior
        instances = self.problem.instances_by_difficulty.get(difficulty, [])
        if not instances:
            instances = self.problem.instances_all
        return instances
    
    def _evaluate_on_difficulty(self, code: str, difficulty: str) -> float:
        """Evaluate code on ALL fixed instances at specified difficulty.
        
        For TSP: uses TSPGLSProblem.evaluate() which returns Gap percentage
        For other problems: returns average distance/cost
        """
        # TSP uses GLS-based evaluation for all difficulties
        if self.problem_type == "tsp":
            return self._evaluate_tsp_gls(code, difficulty)
        
        # All other problems: use standard evaluation
        instances = self._get_instances(difficulty)
        try:
            fitness = self.problem._evaluate_on_instances(code, instances)
            return fitness if fitness is not None else float('inf')
        except:
            return float('inf')
    
    def _evaluate_tsp_gls(self, code: str, difficulty: str) -> float:
        """Evaluate TSP code using GLS framework.
        
        Returns average Gap percentage for hard instances,
        average tour cost for easy/mid (normalized).
        """
        try:
            # TSPGLSProblem handles GLS evaluation internally
            gap = self.problem.evaluate(code, difficulty=difficulty)
            if gap is not None:
                return gap
            return float('inf')
        except Exception as e:
            print(f"  GLS evaluation error: {e}")
            if self.debug_mode:
                print(f"  GLS evaluation error: {e}")
            return float('inf')
    
    def _evaluate_tsp_family(self, code: str, family_name: str, difficulty: str) -> float:
        """Evaluate TSP code on a specific instance family.
        
        Args:
            code: Python code containing update_edge_distance
            family_name: Name of the hard instance (family parent)
            difficulty: "easy", "mid", or "hard"
            
        Returns:
            Gap percentage
        """
        try:
            gap = self.problem.evaluate_family(code, family_name, difficulty)
            if gap is not None:
                return gap
            return float('inf')
        except Exception as e:
            if self.debug_mode:
                print(f"  Family {family_name} evaluation error: {e}")
            return float('inf')
    
    def get_tsp_families(self) -> list:
        """Get list of TSP instance family names for per-family evolution."""
        if self.problem_type == "tsp" and hasattr(self.problem, 'get_family_names'):
            return self.problem.get_family_names()
        return []


    def _wrap_primitive(self, code: str) -> str:
        """Wrap primitive code for evaluation."""
        # If code already has the target function, use it directly
        if f"def {self.func_name}" in code:
            if "import numpy" not in code:
                code = "import numpy as np\n\n" + code
            return code
        
        # Otherwise, wrap with template
        return self.primitive_wrapper.format(primitive_code=code)
    
    def _run_phase1(self, generation: int, difficulty: str):
        """Phase 1: Primitive discovery on easy instances."""
        hints = ["distance", "scoring", "aggregation", "ranking", "normalization", None]
        # Extended ops with EoH-inspired operators: param_tune (m2), select_best (e2), generalize (m3)
        ops = ["discover", "mutate", "crossover", "simplify", "specialize", "abstract",
               "param_tune", "select_best", "generalize"]
        
        for i in range(self.pop_size):
            op = ops[i % len(ops)]
            result = None
            
            if op == "discover" or len(self.primitive_library) == 0:
                result = self.evolution.primitive_discover(
                    self.primitive_library.get_all(),
                    hints[i % len(hints)],
                )
            elif op == "mutate" and len(self.primitive_library) > 0:
                parent = random.choice(self.primitive_library.get_diverse(5))
                result = self.evolution.primitive_mutate(parent)
            elif op == "crossover" and len(self.primitive_library) >= 2:
                parents = random.sample(self.primitive_library.get_diverse(5), 2)
                result = self.evolution.primitive_crossover(parents[0], parents[1])
            elif op == "simplify" and len(self.primitive_library) > 0:
                result = self.evolution.primitive_simplify(
                    random.choice(self.primitive_library.get_all())
                )
            elif op == "specialize" and len(self.primitive_library) > 0:
                result = self.evolution.primitive_specialize(
                    random.choice(self.primitive_library.get_all())
                )
            elif op == "abstract" and len(self.primitive_library) >= 2:
                result = self.evolution.primitive_abstract(
                    self.primitive_library.get_diverse(3)
                )
            # New EoH-inspired operators
            elif op == "param_tune" and len(self.primitive_library) > 0:
                parent = random.choice(self.primitive_library.get_diverse(5))
                result = self.evolution.primitive_param_tune(parent)
            elif op == "select_best" and len(self.primitive_library) >= 3:
                prims = self.primitive_library.get_diverse(4)
                result = self.evolution.primitive_select_best(prims)
            elif op == "generalize" and len(self.primitive_library) > 0:
                parent = random.choice(self.primitive_library.get_diverse(5))
                result = self.evolution.primitive_generalize(parent)
            
            if result:
                name, desc, code = result
                wrapped = self._wrap_primitive(code)
                fitness = self._evaluate_on_difficulty(wrapped, difficulty)
                
                prim = Primitive(
                    name=name, description=desc, code=code,
                    fitness=fitness, problem_type=self.problem_type,
                    generation=generation,
                )
                self.primitive_library.add(prim)
                
                if fitness < self.results["best_primitive_fitness"]:
                    self.results["best_primitive_fitness"] = fitness
                    print(f"  [{op}] {name}: {fitness:.4f} *BEST*")
                else:
                    print(f"  [{op}] {name}: {fitness:.4f}")

        print(f"  Library: {len(self.primitive_library)} primitives")
    
    def _run_phase2(self, generation: int, difficulty: str, phase_progress: float = 0.0):
        """Phase 2: Combination evolution on mid instances."""
        if len(self.primitive_library) == 0:
            self._run_phase1(generation, "easy")
            return
        
        exploration_rate = self._late_exploration_rate(phase_progress, max_rate=0.65)
        if exploration_rate > 0:
            print(f"  Exploration rate: {exploration_rate:.0%}")

        # Extended operators: added mutate and crossover for diversity
        ops = ["design", "restructure", "substitute", "mutate", "crossover"]
        
        for i in range(self.pop_size):
            if random.random() < exploration_rate:
                op = random.choice(ops)
            else:
                op = ops[i % len(ops)]
            result = None
            
            if op == "design" or len(self.combination_population) == 0:
                prims = self._select_primitives(4, exploration_rate)
                result = self.evolution.combination_design(prims)
            elif op == "restructure":
                comb = self._select_combination(exploration_rate)
                if comb:
                    result = self.evolution.combination_restructure(comb)
            elif op == "substitute" and len(self.combination_population) > 0:
                comb = self._select_combination(exploration_rate)
                if comb and comb.primitives_used:
                    prim = random.choice(comb.primitives_used)
                    result = self.evolution.combination_substitute(
                        comb, prim, self._select_primitives(5, exploration_rate)
                    )
            elif op == "mutate" and len(self.combination_population) > 0:
                # Mutate a combination - reuse primitive mutate logic on the combination code
                comb = self._select_combination(exploration_rate)
                if not comb:
                    continue
                # Create a pseudo-primitive from the combination for mutation
                from progressive_eoh.primitives.base import Primitive
                pseudo_prim = Primitive(
                    name="combination_code",
                    description=comb.description,
                    code=comb.code,
                    fitness=comb.fitness,
                    problem_type=self.problem_type,
                )
                mutate_result = self.evolution.primitive_mutate(pseudo_prim, mutation_hint="improve efficiency")
                if mutate_result:
                    name, desc, code = mutate_result
                    result = (desc, code, "mutated", comb.primitives_used)
            elif op == "crossover" and len(self.combination_population) >= 2:
                # Crossover two combinations
                combs = self._select_combinations(2, exploration_rate)
                if len(combs) >= 2:
                    from progressive_eoh.primitives.base import Primitive
                    prim_a = Primitive(name="comb_a", description=combs[0].description,
                                       code=combs[0].code, fitness=combs[0].fitness, problem_type=self.problem_type)
                    prim_b = Primitive(name="comb_b", description=combs[1].description,
                                       code=combs[1].code, fitness=combs[1].fitness, problem_type=self.problem_type)
                    cross_result = self.evolution.primitive_crossover(prim_a, prim_b)
                    if cross_result:
                        name, desc, code = cross_result
                        combined_prims = list(set(combs[0].primitives_used + combs[1].primitives_used))
                        result = (desc, code, "crossover", combined_prims)
            
            if result:
                desc, code, strategy, prims_used = result
                fitness = self._evaluate_on_difficulty(code, difficulty)
                
                comb = Combination(
                    description=desc, code=code,
                    primitives_used=prims_used,
                    combination_strategy=strategy,
                    fitness=fitness, problem_type=self.problem_type,
                    generation=generation,
                )
                self.combination_population.add(comb)
                
                if fitness < self.results["best_combination_fitness"]:
                    self.results["best_combination_fitness"] = fitness
                    print(f"  [{op}] {strategy}: {fitness:.4f} *BEST*")
                else:
                    print(f"  [{op}] {strategy}: {fitness:.4f}")

        print(f"  Population: {len(self.combination_population)}")
    
    def _run_phase3(self, generation: int, difficulty: str, phase_progress: float = 0.0):
        """Phase 3: Hard instance optimization."""
        if len(self.combination_population) == 0:
            self._run_phase2(generation, "mid", phase_progress=phase_progress)
            return
        
        exploration_rate = self._late_exploration_rate(phase_progress, max_rate=0.8)
        if exploration_rate > 0:
            print(f"  Exploration rate: {exploration_rate:.0%}")

        # Extended operators: added mutate and crossover for more exploration
        ops = ["ensemble", "adaptive", "specialize", "repair", "finetune", "mutate", "crossover"]
        
        for i in range(self.pop_size):
            if random.random() < exploration_rate:
                op = random.choice(ops)
            else:
                op = ops[i % len(ops)]
            result = None
            
            if op == "ensemble":
                result = self.evolution.hard_ensemble(
                    self._select_combinations(3, exploration_rate), {}
                )
            elif op == "adaptive":
                comb = self._select_combination(exploration_rate)
                if comb:
                    result = self.evolution.hard_adaptive(comb)
            elif op == "specialize":
                comb = self._select_combination(exploration_rate)
                if comb:
                    result = self.evolution.hard_specialize(comb)
            elif op == "repair":
                target = self._select_repair_target(exploration_rate)
                if target:
                    result = self.evolution.hard_repair(target)
            elif op == "finetune":
                comb = self._select_combination(exploration_rate)
                if comb:
                    result = self.evolution.hard_finetune(comb, {})
            elif op == "mutate" and len(self.combination_population) > 0:
                # Mutate a combination for hard instances
                comb = self._select_combination(exploration_rate)
                if not comb:
                    continue
                from progressive_eoh.primitives.base import Primitive
                pseudo_prim = Primitive(
                    name="hard_combination",
                    description=comb.description,
                    code=comb.code,
                    fitness=comb.fitness,
                    problem_type=self.problem_type,
                )
                mutate_result = self.evolution.primitive_mutate(pseudo_prim, mutation_hint="optimize for large scale")
                if mutate_result:
                    name, desc, code = mutate_result
                    result = (desc, code, "hard_mutate", comb.primitives_used)
            elif op == "crossover" and len(self.combination_population) >= 2:
                # Crossover two top combinations
                combs = self._select_combinations(2, exploration_rate)
                if len(combs) >= 2:
                    from progressive_eoh.primitives.base import Primitive
                    prim_a = Primitive(name="hard_comb_a", description=combs[0].description,
                                       code=combs[0].code, fitness=combs[0].fitness, problem_type=self.problem_type)
                    prim_b = Primitive(name="hard_comb_b", description=combs[1].description,
                                       code=combs[1].code, fitness=combs[1].fitness, problem_type=self.problem_type)
                    cross_result = self.evolution.primitive_crossover(prim_a, prim_b)
                    if cross_result:
                        name, desc, code = cross_result
                        combined_prims = list(set(combs[0].primitives_used + combs[1].primitives_used))
                        result = (desc, code, "hard_crossover", combined_prims)
            
            if result:
                desc, code, strategy, prims = result
                fitness = self._evaluate_on_difficulty(code, difficulty)
                
                comb = Combination(
                    description=desc, code=code,
                    primitives_used=prims,
                    combination_strategy=f"hard_{op}",
                    fitness=fitness, problem_type=self.problem_type,
                    generation=generation,
                )
                self.combination_population.add(comb)
                
                if fitness < self.results["best_combination_fitness"]:
                    self.results["best_combination_fitness"] = fitness
                    print(f"  [{op}] {fitness:.4f} *BEST*")
                else:
                    print(f"  [{op}] {fitness:.4f}")

        print(f"  Population: {len(self.combination_population)}")
    
    def _final_evaluation(self):
        """Final evaluation on ALL fixed hard instances."""
        print(f"\n{'='*50}")
        print("FINAL EVALUATION (Fixed Hard Instances)")
        print(f"{'='*50}")
        
        best = self.combination_population.get_best()
        if best:
            # Use fixed hard instances for final eval (same as Phase 3)
            hard_instances = self._get_instances("hard")
            final = self.problem._evaluate_on_instances(best.code, hard_instances)
            
            self.results["final_fitness"] = final
            print(f"Evaluated on {len(hard_instances)} fixed hard instances")
            print(f"Best combination fitness: {best.fitness:.2f}")
            print(f"Final fitness: {final:.2f}")
            
            n_easy = len(self.fixed_instances["easy"]) if self.fixed_instances["easy"] else 0
            n_mid = len(self.fixed_instances["mid"]) if self.fixed_instances["mid"] else 0
            n_hard = len(hard_instances)
            
            with open(self.output_dir / "best_algorithm.py", 'w') as f:
                f.write(f"# Fitness: {final}\n")
                f.write(f"# Strategy: {best.combination_strategy}\n")
                f.write(f"# Fixed instances: easy={n_easy}, mid={n_mid}, hard={n_hard}\n\n")
                f.write(best.code)
    
    def _save_progress(self, gen: int):
        """Save progress."""
        self.results["generations"].append({
            "gen": gen,
            "primitives": len(self.primitive_library),
            "combinations": len(self.combination_population),
            "best_prim": self.results["best_primitive_fitness"],
            "best_comb": self.results["best_combination_fitness"],
        })
        
        self.primitive_library.save_path = self.output_dir / "primitives.json"
        self.primitive_library.save()
        self.combination_population.save(self.output_dir / "combinations.json")
    
    def _save_results(self):
        """Save results."""
        with open(self.output_dir / "results.json", 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nSaved to {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Progressive Primitive Discovery")
    parser.add_argument("--problem", default="tsp", choices=["tsp", "bpp", "fssp", "cvrp"])
    parser.add_argument("--n-pop", type=int, default=15)
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--eval-budget", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-fixed-instances", action="store_true",
                        help="Disable fixed instances (use original random sampling)")
    # Custom phase allocation
    parser.add_argument("--phase1-gens", type=int, default=None, help="Generations for Phase 1 (Easy)")
    parser.add_argument("--phase2-gens", type=int, default=None, help="Generations for Phase 2 (Mid)")
    parser.add_argument("--phase3-gens", type=int, default=None, help="Generations for Phase 3 (Hard)")
    
    args = parser.parse_args()
    
    runner = ProgressivePrimitiveRunner(
        args.problem, args.n_pop, args.pop_size,
        args.eval_budget, args.output_dir, args.debug,
        phase1_gens=args.phase1_gens,
        phase2_gens=args.phase2_gens,
        phase3_gens=args.phase3_gens,
        use_fixed_instances=not args.no_fixed_instances,
    )
    runner.run()


if __name__ == "__main__":
    main()
