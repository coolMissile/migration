"""Phase 1: Select best parts - Analyze multiple algorithms and combine best parts."""

import random


def get_select_best_prompt(
    problem_type: str,
    task_description: str,
    func_name: str,
    func_inputs: list,
    func_outputs: list,
    primitives: list,  # Multiple parent primitives
) -> str:
    """Generate prompt for selecting best parts from multiple algorithms.
    
    This is similar to EoH's e2 operator - analyzes multiple algorithms
    and selects the best components from each.
    """
    # Format primitives
    primitives_text = ""
    for i, p in enumerate(primitives[:4], 1):  # Up to 4 parents
        primitives_text += f"""
Algorithm {i}:
Description: {p.get('description', 'Unknown')}
Fitness: {p.get('fitness', 'N/A')}
Code:
```python
{p.get('code', '')}
```
"""
    
    prompt = f"""Task: {task_description}

I have multiple algorithms with different approaches:
{primitives_text}

Please analyze these algorithms and:
1. Identify the BEST COMPONENT or TECHNIQUE from each algorithm
2. Explain why each component works well
3. Create a NEW algorithm that COMBINES the best parts from different algorithms

Requirements:
1. Don't just average or blend - select and integrate specific techniques
2. The new algorithm should leverage the strengths of each parent
3. The function must be named `{func_name}`
4. Input: {', '.join(func_inputs)}
5. Output: {', '.join(func_outputs)}

Provide:
{{A description of which parts you selected from which algorithm and how you combined them}}
```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    # Your combined code here
    ...
```

Do not give additional explanations."""

    return prompt


