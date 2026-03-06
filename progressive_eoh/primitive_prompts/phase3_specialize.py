#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard specialize prompt - specialize for large-scale problems."""


class HardSpecializePrompt:
    """Prompt for specializing algorithms for large-scale hard instances.
    
    This operator creates a version specifically optimized for
    the characteristics of large-scale problems.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        combination,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        large_scale_properties: dict = None,
        input_output_info: str = "",
    ) -> str:
        """Generate hard specialize prompt.
        
        Args:
            problem_type: Type of problem.
            combination: The combination to specialize.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            large_scale_properties: Known properties of large instances.
            input_output_info: Data format information.
        
        Returns:
            Prompt string for LLM.
        """
        properties_text = ""
        if large_scale_properties:
            props = "\n".join([f"  - {k}: {v}" for k, v in large_scale_properties.items()])
            properties_text = f"""
=== LARGE-SCALE INSTANCE PROPERTIES ===
{props}
"""
        else:
            properties_text = f"""
=== TYPICAL LARGE-SCALE PROPERTIES ===
For {problem_type.upper()}:
  - Larger search space
  - More local optima
  - Statistical regularities emerge
  - Local structure becomes more important
  - Global optimization becomes harder
"""
        
        io_info_text = ""
        if input_output_info:
            io_info_text = f"""
=== CRITICAL: INPUT/OUTPUT FORMAT ===
{input_output_info}
"""
        
        prompt = f"""You are an expert algorithm designer creating a LARGE-SCALE SPECIALIST.

=== CURRENT ALGORITHM ===
Description: {combination.description}
Fitness: {combination.fitness:.4f}

Code:
```python
{combination.code}
```
{properties_text}{io_info_text}
=== YOUR TASK ===
Create a version SPECIALIZED for large-scale hard instances.

=== LARGE-SCALE OPTIMIZATION STRATEGIES ===
1. LOCALITY FOCUS
   - Exploit local structure
   - Divide-and-conquer approaches
   - Hierarchical methods

2. COMPUTATIONAL EFFICIENCY
   - Avoid O(n²) when possible
   - Use sampling for estimation
   - Lazy evaluation
   - Caching/memoization

3. STATISTICAL APPROACHES
   - Use aggregate statistics
   - Percentile-based decisions
   - Distribution-aware methods

4. APPROXIMATE METHODS
   - Good-enough solutions quickly
   - Iterative refinement
   - Bounded suboptimality

=== OUTPUT FORMAT ===

STEP 1: Specialization strategy:
{{Large-Scale Challenges: [WHAT'S HARD AT SCALE], Specializations: [YOUR OPTIMIZATIONS]}}

STEP 2: Implement specialized version:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Large-scale specialist algorithm.
    Optimized for: [what makes it good for large scale]
    '''
    # Large-scale optimizations
    # ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the strategy and code. No other explanations."""

        return prompt

