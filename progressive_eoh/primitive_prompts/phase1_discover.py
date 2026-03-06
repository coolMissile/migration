#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive discovery prompt - generate new primitives from scratch."""


class PrimitiveDiscoverPrompt:
    """Prompt for discovering new algorithmic primitives.
    
    This operator generates reusable algorithm components from scratch.
    Primitives should be small (5-15 lines), composable, and scale-invariant.
    """
    
    # Example primitive categories for guidance
    PRIMITIVE_HINTS = {
        "tsp": [
            ("distance_transform", "inverse_distance, log_distance, normalized_distance"),
            ("scoring", "greedy_score, lookahead_score, nearest_neighbor_score"),
            ("aggregation", "weighted_sum, softmax_select, rank_based_select"),
            ("context", "position_based, cluster_aware, path_history_aware"),
        ],
        "bpp": [
            ("fit_evaluation", "exact_fit_bonus, waste_penalty, utilization_score"),
            ("bin_preference", "fullest_bin_first, emptiest_bin_first, best_fit"),
            ("item_analysis", "size_ratio_score, relative_size_score"),
            ("aggregation", "weighted_combination, threshold_based, adaptive_weight"),
        ],
        "fssp": [
            ("job_priority", "shortest_job_first, longest_job_first, slack_based"),
            ("machine_load", "load_balance_score, bottleneck_aware_score"),
            ("sequencing", "makespan_estimate, idle_time_penalty"),
            ("aggregation", "multi_criteria_combine, dynamic_weight"),
        ],
        "cvrp": [
            ("distance_cost", "travel_distance_score, detour_penalty"),
            ("capacity_fit", "demand_ratio_score, remaining_capacity_fit"),
            ("route_quality", "compactness_score, balance_score"),
            ("selection", "greedy_insert, savings_based, regret_based"),
        ],
    }
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        task_description: str,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        existing_primitives: list = None,
        diversity_hint: str = None,
    ) -> str:
        """Generate primitive discovery prompt.
        
        Args:
            problem_type: Type of problem (tsp, bpp, fssp, cvrp).
            task_description: Description of the problem.
            func_name: Name of the function to generate.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            existing_primitives: Already discovered primitives to avoid duplication.
            diversity_hint: Hint for what type of approach to explore.
        
        Returns:
            Prompt string for LLM.
        """
        hints = cls.PRIMITIVE_HINTS.get(problem_type, [])
        hint_text = "\n".join([
            f"  - {category}: e.g., {examples}"
            for category, examples in hints
        ])
        
        existing_text = ""
        if existing_primitives:
            existing_descs = [p.description[:50] for p in existing_primitives[:5]]
            existing_text = f"""
EXISTING APPROACHES (try something different):
{chr(10).join(f'  - {desc}' for desc in existing_descs)}
"""
        
        diversity_text = ""
        if diversity_hint:
            diversity_text = f"""
EXPLORATION FOCUS: Try an approach based on {diversity_hint}
"""
        
        inputs_str = ", ".join(func_inputs)
        outputs_str = ", ".join(func_outputs)
        
        # Special output hints for different problems
        output_hints = ""
        if problem_type == "fssp":
            output_hints = """
OUTPUT REQUIREMENTS:
- 'perturbed_tasks' should be a modified tasks matrix (same shape as input tasks)
- 'jobs_to_perturb' MUST be a list of at least 2 job indices (integers from 0 to n_jobs-1)
- Example: return modified_tasks.copy(), [0, 1, 2]
"""
        elif problem_type == "bpp":
            output_hints = """
OUTPUT REQUIREMENTS:
- Return an array of scores for each bin (same length as bins array)
- Higher scores mean better bins for the current item
"""
        elif problem_type == "tsp":
            output_hints = """
OUTPUT REQUIREMENTS:
- Return an array of heuristic values for selecting the next node
"""
        elif problem_type == "cvrp":
            output_hints = """
OUTPUT REQUIREMENTS:
- Return a heuristic matrix of shape (n, n) where n is number of customers
- Higher values indicate preferred edges
"""
        
        prompt = f"""You are an expert algorithm designer creating a HEURISTIC FUNCTION.

=== PROBLEM ===
{task_description}

=== YOUR TASK ===
Design a simple but effective heuristic function with a UNIQUE approach.
{existing_text}{diversity_text}
=== APPROACH IDEAS ===
{hint_text}
{output_hints}
=== REQUIREMENTS ===
1. Function name: {func_name}
2. Inputs: {inputs_str}
3. Outputs: {outputs_str}
4. Use numpy for efficiency
5. Keep it simple (10-20 lines of core logic)
6. Be creative - try an unusual approach!

=== OUTPUT FORMAT ===

STEP 1: Describe your approach:
{{Primitive: [NAME], Function: [WHAT IT COMPUTES], Insight: [WHY IT WORKS]}}

STEP 2: Implement the complete function:

```python
import numpy as np

def {func_name}({inputs_str}):
    '''
    [Brief description]
    Approach: [Your unique approach]
    '''
    # Your implementation
    ...
    return {outputs_str}
```

Provide ONLY the description and code."""

        return prompt

