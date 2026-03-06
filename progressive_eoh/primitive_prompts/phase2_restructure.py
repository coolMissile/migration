#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combination restructure prompt - change how primitives are combined."""


class CombinationRestructurePrompt:
    """Prompt for restructuring how primitives are combined.
    
    This operator keeps the same primitives but changes the combination
    structure/strategy.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        current_combination,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
    ) -> str:
        """Generate combination restructure prompt.
        
        Args:
            problem_type: Type of problem.
            current_combination: The combination to restructure.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
        
        Returns:
            Prompt string for LLM.
        """
        prompt = f"""You are an expert algorithm designer RESTRUCTURING a combination.

=== CURRENT COMBINATION ===
Description: {current_combination.description}
Strategy: {current_combination.combination_strategy}
Primitives used: {', '.join(current_combination.primitives_used)}
Fitness: {current_combination.fitness:.4f}

Code:
```python
{current_combination.code}
```

=== YOUR TASK ===
RESTRUCTURE the combination - keep the same primitives but change HOW they work together.

=== RESTRUCTURING IDEAS ===
1. REORDER: Change the sequence of operations
2. REWEIGHT: Adjust the importance of each primitive
3. ADD CONDITION: Make some primitives conditional
4. CHANGE AGGREGATION: Different way to combine outputs
5. ADD FEEDBACK: Let later stages influence earlier ones
6. PARALLELIZE: Run sequential parts in parallel
7. ADD FALLBACK: Use backup primitive if primary fails

=== RESTRUCTURING GUIDELINES ===
- The primitives themselves stay the same
- Only the combination logic changes
- Aim for better fitness

=== OUTPUT FORMAT ===

STEP 1: Describe restructuring:
{{Old Strategy: [{current_combination.combination_strategy}], New Strategy: [YOUR NEW APPROACH], Change: [WHAT'S DIFFERENT]}}

STEP 2: Implement restructured combination:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Restructured combination.
    New strategy: [your new strategy]
    '''
    # Same primitives, new structure
    ...
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the description and code. No other explanations."""

        return prompt


