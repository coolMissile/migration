#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combination substitute prompt - replace a primitive in the combination."""


class CombinationSubstitutePrompt:
    """Prompt for substituting a primitive in a combination.
    
    This operator replaces one primitive in the combination with
    a different one from the library.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        current_combination,
        primitive_to_replace: str,
        candidate_primitives: list,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
    ) -> str:
        """Generate combination substitute prompt.
        
        Args:
            problem_type: Type of problem.
            current_combination: The combination to modify.
            primitive_to_replace: Name of primitive to replace.
            candidate_primitives: Alternative primitives to choose from.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
        
        Returns:
            Prompt string for LLM.
        """
        candidates_text = ""
        for i, prim in enumerate(candidate_primitives):
            candidates_text += f"""
[{i+1}] {prim.name}
    Description: {prim.description}
    Fitness: {prim.fitness:.4f}
    Code:
```python
{prim.code}
```
"""
        
        prompt = f"""You are an expert algorithm designer performing SUBSTITUTION.

=== CURRENT COMBINATION ===
Description: {current_combination.description}
Strategy: {current_combination.combination_strategy}
Primitives used: {', '.join(current_combination.primitives_used)}
Fitness: {current_combination.fitness:.4f}

Code:
```python
{current_combination.code}
```

=== PRIMITIVE TO REPLACE ===
{primitive_to_replace}

=== CANDIDATE REPLACEMENTS ===
{candidates_text}

=== YOUR TASK ===
1. Select the BEST replacement primitive
2. Adapt the combination to use it
3. Ensure the new combination is coherent

=== SELECTION CRITERIA ===
- Better individual fitness
- Better synergy with other primitives
- Complementary capabilities
- Novel approach

=== OUTPUT FORMAT ===

STEP 1: Justify your choice:
{{Replacing: [{primitive_to_replace}], With: [CHOSEN PRIMITIVE], Reason: [WHY THIS IS A GOOD SUBSTITUTION]}}

STEP 2: Implement updated combination:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Updated combination with substituted primitive.
    '''
    # Updated implementation with new primitive
    ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the justification and code. No other explanations."""

        return prompt


