#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard adaptive prompt - add scale-adaptive mechanisms."""


class HardAdaptivePrompt:
    """Prompt for adding scale-adaptive mechanisms to algorithms.
    
    This operator modifies an algorithm to automatically adapt
    its behavior based on problem scale and characteristics.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        combination,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        scale_range: tuple = None,
        input_output_info: str = "",
    ) -> str:
        """Generate hard adaptive prompt.
        
        Args:
            problem_type: Type of problem.
            combination: The combination to make adaptive.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            scale_range: (min_scale, max_scale) of hard instances.
            input_output_info: Data format information.
        
        Returns:
            Prompt string for LLM.
        """
        scale_text = ""
        if scale_range:
            scale_text = f"""
=== SCALE INFORMATION ===
Hard instances range: {scale_range[0]} to {scale_range[1]}
The algorithm must work well across this entire range.
"""
        
        io_info_text = ""
        if input_output_info:
            io_info_text = f"""
=== CRITICAL: INPUT/OUTPUT FORMAT ===
{input_output_info}
"""
        
        prompt = f"""You are an expert algorithm designer adding SCALE-ADAPTIVE mechanisms.

=== CURRENT ALGORITHM ===
Description: {combination.description}
Fitness: {combination.fitness:.4f}

Code:
```python
{combination.code}
```
{scale_text}{io_info_text}
=== PROBLEM ===
This algorithm may perform well at one scale but poorly at another.

=== YOUR TASK ===
Add ADAPTIVE mechanisms that adjust behavior based on problem scale/size.

=== ADAPTATION STRATEGIES ===
1. SCALE-DEPENDENT PARAMETERS
   - Adjust thresholds based on n (problem size)
   - Use relative values instead of absolute
   - Scale weights inversely with size

2. ADAPTIVE COMPUTATION
   - Use approximation for large instances
   - Sampling strategies for big problems
   - Early termination based on size

3. DYNAMIC BEHAVIOR
   - More exploration for large instances
   - More exploitation for small instances
   - Adjust greediness with scale

4. NORMALIZATION
   - Normalize by problem statistics (mean, std)
   - Use percentile-based thresholds
   - Log-scale for large ranges

=== OUTPUT FORMAT ===

STEP 1: Identify adaptation needs:
{{Scale Sensitivity: [WHAT CHANGES WITH SCALE], Adaptation Plan: [HOW TO ADDRESS IT]}}

STEP 2: Implement adaptive version:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Scale-adaptive algorithm.
    Adaptations: [list key adaptations]
    '''
    # Detect scale/size
    n = ...  # problem size
    
    # Compute scale-dependent parameters
    # ...
    
    # Adaptive computation
    # ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the analysis and code. No other explanations."""

        return prompt

