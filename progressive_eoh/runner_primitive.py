#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runner for primitive discovery experiments.

Uses FIXED instance sets for fair evaluation:
- Hard instances are loaded from fixed_instances/{problem}/hard.json
- No random sampling - every generation uses ALL fixed instances
- This ensures fitness values are directly comparable across generations
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cfg import EC_N_POP, EC_POP_SIZE, EVAL_BUDGET_PER_GEN
from .primitives.base import Primitive, PrimitiveLibrary
from .primitives.combination import Combination, CombinationPopulation
from .primitive_evolution import PrimitiveEvolution

from .problems import BPPProblem, TSPProblem, FSSPProblem, CVRPProblem
from .prompts import BPPPrompts, TSPPrompts, FSSPPrompts, CVRPPrompts

# Path to fixed instances
FIXED_INSTANCES_DIR = Path(__file__).parent.parent / "fixed_instances"

PROBLEM_CONFIG = {
    "tsp": {
        "problem_class": TSPProblem,
        "prompts_class": TSPPrompts,
        "func_name": "select_next_node",
        "func_inputs": ["current_node", "destination_node", "unvisited_nodes", "distance_matrix"],
        "func_outputs": ["heuristics"],
        "scale_levels": [50, 100, 200],
    },
    "bpp": {
        "problem_class": BPPProblem,
        "prompts_class": BPPPrompts,
        "func_name": "score",
        "func_inputs": ["item", "bins"],
        "func_outputs": ["priorities"],
        "scale_levels": [50, 100, 200],
    },
    "fssp": {
        "problem_class": FSSPProblem,
        "prompts_class": FSSPPrompts,
        "func_name": "get_matrix_and_jobs",
        "func_inputs": ["sequence", "tasks", "n_machines", "n_jobs"],
        "func_outputs": ["perturbed_tasks", "jobs_to_perturb"],
        "scale_levels": [10, 30, 50],
    },
    "cvrp": {
        "problem_class": CVRPProblem,
        "prompts_class": CVRPPrompts,
        "func_name": "heuristics",
        "func_inputs": ["distance_matrix", "coordinates", "demands", "capacity"],
        "func_outputs": ["heuristic_matrix"],
        "scale_levels": [20, 50, 100],
    },
}


class PrimitiveRunner:
    """Runner for primitive discovery experiments.
    
    Uses FIXED instance sets - no random sampling.
    """
    
    def __init__(
        self,
        problem_type: str,
        n_pop: int = 15,
        pop_size: int = 8,
        eval_budget: int = 20,
        output_dir: str = None,
        debug_mode: bool = False,
        use_fixed_instances: bool = True,
    ):
        self.problem_type = problem_type
        self.n_pop = n_pop
        self.pop_size = pop_size
        self.eval_budget = eval_budget
        self.debug_mode = debug_mode
        self.use_fixed_instances = use_fixed_instances
        
        config = PROBLEM_CONFIG[problem_type]
        self.func_name = config["func_name"]
        self.func_inputs = config["func_inputs"]
        self.func_outputs = config["func_outputs"]
        self.scale_levels = config["scale_levels"]
        
        self.problem = config["problem_class"](
            n_pop=n_pop,
            curriculum_mode="none",
            eval_budget=eval_budget,
            training_mode="hard_only",
            eval_mode="hard_only",
        )
        
        # Load fixed instances if available
        self.fixed_hard_instances = None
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
            self.output_dir = Path(f"results/{problem_type}_primitive_{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {
            "problem_type": problem_type,
            "n_pop": n_pop,
            "pop_size": pop_size,
            "eval_budget": eval_budget,
            "use_fixed_instances": use_fixed_instances,
            "n_fixed_instances": len(self.fixed_hard_instances) if self.fixed_hard_instances else 0,
            "generations": [],
            "best_primitive_fitness": float('inf'),
            "best_combination_fitness": float('inf'),
            "final_fitness": float('inf'),
        }
    
    def _load_fixed_instances(self):
        """Load fixed instances from JSON files."""
        instances_path = FIXED_INSTANCES_DIR / self.problem_type / "hard.json"
        if not instances_path.exists():
            print(f"WARNING: Fixed instances not found at {instances_path}")
            print("Run prepare_fixed_instances.py first!")
            return
        
        with open(instances_path) as f:
            raw_instances = json.load(f)
        
        # Convert back to numpy arrays where needed
        self.fixed_hard_instances = []
        for inst in raw_instances:
            converted = {}
            for key, value in inst.items():
                if key in ['coordinates', 'distances', 'tasks', 'demands'] and isinstance(value, list):
                    converted[key] = np.array(value)
                else:
                    converted[key] = value
            self.fixed_hard_instances.append(converted)
        
        print(f"Loaded {len(self.fixed_hard_instances)} fixed hard instances")

    @staticmethod
    def _late_exploration_rate(phase_progress: float, max_rate: float = 0.7) -> float:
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
        """Run the 3-phase primitive discovery experiment."""
        print(f"\n{'='*60}")
        print(f"PRIMITIVE DISCOVERY: {self.problem_type.upper()}")
        print(f"{'='*60}")
        print(f"Generations: {self.n_pop}, Pop: {self.pop_size}")
        print(f"Output: {self.output_dir}")
        
        phase1_gens = self.n_pop // 3
        phase2_gens = self.n_pop // 3
        phase3_gens = self.n_pop - phase1_gens - phase2_gens
        
        generation = 0
        
        # Phase 1
        print(f"\n{'='*50}")
        print("PHASE 1: PRIMITIVE DISCOVERY")
        print(f"{'='*50}")
        
        for pg in range(phase1_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P1:{pg+1}/{phase1_gens}) ---")
            self._run_phase1(generation)
            self._save_progress(generation)
        
        # Phase 2
        print(f"\n{'='*50}")
        print("PHASE 2: COMBINATION EVOLUTION")
        print(f"{'='*50}")
        
        for pg in range(phase2_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P2:{pg+1}/{phase2_gens}) ---")
            self._run_phase2(
                generation,
                phase_progress=(pg + 1) / max(1, phase2_gens),
            )
            self._save_progress(generation)
        
        # Phase 3
        print(f"\n{'='*50}")
        print("PHASE 3: HARD OPTIMIZATION")
        print(f"{'='*50}")
        
        for pg in range(phase3_gens):
            generation += 1
            print(f"\n--- Gen {generation} (P3:{pg+1}/{phase3_gens}) ---")
            self._run_phase3(
                generation,
                phase_progress=(pg + 1) / max(1, phase3_gens),
            )
            self._save_progress(generation)
        
        # Final
        self._final_evaluation()
        self._save_results()
        
        return self.results
    
    def _run_phase1(self, generation: int):
        """Phase 1: Primitive discovery."""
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
                algo = self._wrap_primitive(code)
                fitness = self._evaluate(algo)
                
                prim = Primitive(
                    name=name, description=desc, code=code,
                    fitness=fitness, problem_type=self.problem_type,
                    generation=generation,
                )
                self.primitive_library.add(prim)
                
                if fitness < self.results["best_primitive_fitness"]:
                    self.results["best_primitive_fitness"] = fitness
                    print(f"  [{op}] {name}: {fitness:.2f} *BEST*")
                else:
                    print(f"  [{op}] {name}: {fitness:.2f}")
        
        print(f"  Library: {len(self.primitive_library)} primitives")
    
    def _run_phase2(self, generation: int, phase_progress: float = 0.0):
        """Phase 2: Combination evolution."""
        if len(self.primitive_library) == 0:
            self._run_phase1(generation)
            return
        
        exploration_rate = self._late_exploration_rate(phase_progress, max_rate=0.6)
        if exploration_rate > 0:
            print(f"  Exploration rate: {exploration_rate:.0%}")

        ops = ["design", "restructure", "substitute"]
        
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
            
            if result:
                desc, code, strategy, prims_used = result
                fitness = self._evaluate(code)
                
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
                    print(f"  [{op}] {strategy}: {fitness:.2f} *BEST*")
                else:
                    print(f"  [{op}] {strategy}: {fitness:.2f}")
        
        print(f"  Population: {len(self.combination_population)}")
    
    def _run_phase3(self, generation: int, phase_progress: float = 0.0):
        """Phase 3: Hard instance optimization."""
        if len(self.combination_population) == 0:
            self._run_phase2(generation, phase_progress=phase_progress)
            return
        
        exploration_rate = self._late_exploration_rate(phase_progress, max_rate=0.75)
        if exploration_rate > 0:
            print(f"  Exploration rate: {exploration_rate:.0%}")

        ops = ["ensemble", "adaptive", "specialize", "repair", "finetune"]
        
        hard = self.problem.instances_by_difficulty.get("hard", [])
        stats = {"count": len(hard)}
        
        for i in range(self.pop_size):
            if random.random() < exploration_rate:
                op = random.choice(ops)
            else:
                op = ops[i % len(ops)]
            result = None
            
            if op == "ensemble":
                result = self.evolution.hard_ensemble(
                    self._select_combinations(3, exploration_rate), stats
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
                    result = self.evolution.hard_finetune(comb, stats)
            
            if result:
                desc, code, strategy, prims = result
                fitness = self._evaluate(code)
                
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
                    print(f"  [{op}] {fitness:.2f} *BEST*")
                else:
                    print(f"  [{op}] {fitness:.2f}")
        
        print(f"  Population: {len(self.combination_population)}")
    
    def _wrap_primitive(self, code: str) -> str:
        """Wrap primitive code - now just returns code as LLM generates complete functions."""
        # Ensure numpy import is present
        if "import numpy" not in code:
            code = "import numpy as np\n\n" + code
        return code
    
    def _evaluate(self, code: str) -> float:
        """Evaluate code on fixed instances (no sampling)."""
        try:
            if self.fixed_hard_instances:
                # Use ALL fixed instances - no sampling!
                f = self.problem._evaluate_on_instances(code, self.fixed_hard_instances)
            else:
                # Fallback to original behavior
                f = self.problem.evaluate(code)
            return f if f is not None else float('inf')
        except:
            return float('inf')
    
    def _final_evaluation(self):
        """Final evaluation on fixed instances."""
        print(f"\n{'='*50}")
        print("FINAL EVALUATION (Fixed Instances)")
        print(f"{'='*50}")
        
        best = self.combination_population.get_best()
        if best:
            # Use same fixed instances for final eval
            if self.fixed_hard_instances:
                final = self.problem._evaluate_on_instances(best.code, self.fixed_hard_instances)
                print(f"Evaluated on {len(self.fixed_hard_instances)} fixed hard instances")
            else:
                final = self.problem.evaluate_full(best.code)
            
            self.results["final_fitness"] = final
            print(f"Best combination fitness: {best.fitness:.2f}")
            print(f"Final fitness: {final:.2f}")
            
            with open(self.output_dir / "best_algorithm.py", 'w') as f:
                f.write(f"# Fitness: {final}\n# Fixed instances: {len(self.fixed_hard_instances) if self.fixed_hard_instances else 'N/A'}\n{best.code}")
    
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", default="tsp", choices=["tsp", "bpp", "fssp", "cvrp"])
    parser.add_argument("--n-pop", type=int, default=15)
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--eval-budget", type=int, default=20)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-fixed-instances", action="store_true",
                        help="Disable fixed instances (use original random sampling)")
    
    args = parser.parse_args()
    
    runner = PrimitiveRunner(
        args.problem, args.n_pop, args.pop_size,
        args.eval_budget, args.output_dir, args.debug,
        use_fixed_instances=not args.no_fixed_instances
    )
    runner.run()


if __name__ == "__main__":
    main()
