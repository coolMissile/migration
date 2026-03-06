#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combination design prompt - intelligently combine primitives."""


class CombinationDesignPrompt:
    """Prompt for designing how to combine primitives into a complete algorithm.
    
    This operator selects 2-4 primitives from the library and designs
    an intelligent way to combine them.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        task_description: str,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        primitives: list,
        input_output_info: str = "",
    ) -> str:
        """Generate combination design prompt.
        
        Args:
            problem_type: Type of problem.
            task_description: Description of the problem.
            func_name: Name of the function to implement.
            func_inputs: List of input parameter names.
            func_outputs: List of output names.
            primitives: Available primitives to choose from.
            input_output_info: Additional I/O information.
        
        Returns:
            Prompt string for LLM.
        """
        primitives_text = ""
        for i, prim in enumerate(primitives):
            primitives_text += f"""
[{i+1}] {prim.name}
    Description: {prim.description}
    Fitness: {prim.fitness:.4f}
    Code:
```python
{prim.code}
```
"""
        
        joined_inputs = ", ".join(f"'{s}'" for s in func_inputs)
        joined_outputs = ", ".join(f"'{s}'" for s in func_outputs)
        
        prompt = f"""You are an expert algorithm designer creating a COMBINATION of primitives.

=== PROBLEM CONTEXT ===
{task_description}

=== AVAILABLE PRIMITIVES ===
{primitives_text}

=== YOUR TASK ===
Select 2-4 primitives and design how to COMBINE them into a complete algorithm.

=== COMBINATION STRATEGIES ===
1. SERIAL: Output of A feeds into B, then to C
   score = C(B(A(input)))

2. PARALLEL: Multiple primitives compute independently, aggregate results
   score = aggregate(A(input), B(input), C(input))

3. CONDITIONAL: Different primitives for different situations
   score = A(input) if condition else B(input)

4. WEIGHTED: Weighted sum of primitive outputs
   score = w1*A(input) + w2*B(input) + w3*C(input)

5. HIERARCHICAL: Some primitives provide features to others
   features = A(input)
   score = B(input, features)

6. ENSEMBLE: Vote or average multiple approaches
   score = majority_vote([A(input), B(input), C(input)])

=== OUTPUT FORMAT ===

STEP 1: Design your combination:
{{Selected Primitives: [LIST], Strategy: [WHICH COMBINATION STRATEGY], Rationale: [WHY THIS COMBINATION]}}

STEP 2: Implement the complete algorithm:
- Function name: {func_name}
- Inputs: {joined_inputs}
- Outputs: {joined_outputs}
- {input_output_info}

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Combined algorithm using selected primitives.
    Strategy: [your strategy]
    '''
    # Define or inline the selected primitives
    # ...
    
    # Combine them according to your strategy
    # ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the design description and complete code. No other explanations."""

        return prompt


