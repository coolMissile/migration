#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard ensemble prompt - ensemble multiple approaches for hard instances."""


class HardEnsemblePrompt:
    """Prompt for creating an ensemble of approaches for hard instances.
    
    This operator combines multiple different algorithms into an
    ensemble that can handle diverse hard instances.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        combinations: list,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        hard_instance_stats: dict = None,
        input_output_info: str = "",
    ) -> str:
        """Generate hard ensemble prompt.
        
        Args:
            problem_type: Type of problem.
            combinations: Top combinations to ensemble.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            hard_instance_stats: Statistics about hard instances.
            input_output_info: Data format information.
        
        Returns:
            Prompt string for LLM.
        """
        combinations_text = ""
        for i, comb in enumerate(combinations):
            combinations_text += f"""
=== Algorithm {i+1} ===
Description: {comb.description}
Strategy: {comb.combination_strategy}
Fitness: {comb.fitness:.4f}
Strengths: [Infer from description]

Code:
```python
{comb.code}
```
"""
        
        stats_text = ""
        if hard_instance_stats:
            stats_text = f"""
=== HARD INSTANCE STATISTICS ===
Scale range: {hard_instance_stats.get('scale_min', '?')} - {hard_instance_stats.get('scale_max', '?')}
Average scale: {hard_instance_stats.get('scale_avg', '?')}
Instance count: {hard_instance_stats.get('count', '?')}
"""
        
        io_info_text = ""
        if input_output_info:
            io_info_text = f"""
=== CRITICAL: INPUT/OUTPUT FORMAT ===
{input_output_info}
"""
        
        prompt = f"""You are an expert algorithm designer creating an ENSEMBLE for hard instances.

=== TOP PERFORMING ALGORITHMS ===
{combinations_text}
{stats_text}{io_info_text}
=== YOUR TASK ===
Design an ENSEMBLE that combines these algorithms intelligently for hard instances.

=== ENSEMBLE STRATEGIES ===
1. VOTING: Each algorithm votes, majority wins
2. WEIGHTED AVERAGE: Weight by past performance
3. ADAPTIVE SELECTION: Choose algorithm based on instance features
4. CASCADING: Try algorithms in order, use first success
5. STACKING: Use one algorithm's output as another's input
6. INSTANCE-AWARE: Detect instance type and route to best algorithm
7. CONFIDENCE-BASED: Use algorithm with highest confidence

=== ENSEMBLE GUIDELINES ===
- Exploit COMPLEMENTARY strengths
- Add MINIMAL overhead
- Handle DIVERSE instances
- Be ROBUST to failures

=== OUTPUT FORMAT ===

STEP 1: Design your ensemble:
{{Strategy: [ENSEMBLE APPROACH], Algorithm Roles: [HOW EACH CONTRIBUTES], Selection Logic: [WHEN TO USE WHICH]}}

STEP 2: Implement the ensemble:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Ensemble of top algorithms for hard instances.
    Strategy: [your ensemble strategy]
    '''
    # Define component algorithms (inline or as subfunctions)
    # ...
    
    # Ensemble logic
    # ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the design and code. No other explanations."""

        return prompt

