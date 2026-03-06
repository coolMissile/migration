#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard repair prompt - fix algorithm failures on specific instances."""


class HardRepairPrompt:
    """Prompt for repairing algorithm failures on hard instances.
    
    This operator diagnoses why an algorithm fails on certain instances
    and fixes the issues.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        combination,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        failure_info: dict = None,
        input_output_info: str = "",
    ) -> str:
        """Generate hard repair prompt.
        
        Args:
            problem_type: Type of problem.
            combination: The combination to repair.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            failure_info: Information about failure cases.
            input_output_info: Data format information.
        
        Returns:
            Prompt string for LLM.
        """
        failure_text = ""
        if failure_info:
            failure_text = f"""
=== FAILURE INFORMATION ===
Failed instances: {failure_info.get('count', 'unknown')}
Failure mode: {failure_info.get('mode', 'poor performance')}
Instance characteristics: {failure_info.get('characteristics', 'unknown')}
Error type: {failure_info.get('error_type', 'none - just bad results')}
"""
        else:
            failure_text = """
=== FAILURE INFORMATION ===
The algorithm performs poorly on some hard instances.
Diagnose potential issues and fix them.
"""
        
        io_info_text = ""
        if input_output_info:
            io_info_text = f"""
=== CRITICAL: INPUT/OUTPUT FORMAT ===
{input_output_info}
"""
        
        prompt = f"""You are an expert algorithm designer performing DIAGNOSIS and REPAIR.

=== FAILING ALGORITHM ===
Description: {combination.description}
Fitness: {combination.fitness:.4f}

Code:
```python
{combination.code}
```
{failure_text}{io_info_text}
=== YOUR TASK ===
1. DIAGNOSE why the algorithm fails
2. REPAIR the issues

=== COMMON FAILURE MODES ===
1. NUMERICAL ISSUES
   - Division by zero
   - Overflow/underflow
   - NaN propagation
   - Poor conditioning

2. EDGE CASES
   - Empty inputs
   - Single element
   - All same values
   - Extreme values

3. ALGORITHMIC ISSUES
   - Gets stuck in local optima
   - Ignores important information
   - Wrong assumptions about data
   - Ineffective heuristic

4. SCALE ISSUES
   - Works at small scale, fails at large
   - Parameters don't scale

=== OUTPUT FORMAT ===

STEP 1: Diagnosis:
{{Problem Identified: [ROOT CAUSE], Evidence: [HOW YOU IDENTIFIED IT], Fix: [WHAT TO CHANGE]}}

STEP 2: Implement repaired version:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Repaired algorithm.
    Fixed: [what was fixed]
    '''
    # Repaired implementation with fixes
    # ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the diagnosis and code. No other explanations."""

        return prompt

