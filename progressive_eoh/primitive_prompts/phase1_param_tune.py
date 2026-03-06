"""Phase 1: Parameter tuning - Modify algorithm parameters."""

import random


def get_param_tune_prompt(
    problem_type: str,
    task_description: str,
    func_name: str,
    func_inputs: list,
    func_outputs: list,
    parent_primitive: dict,
) -> str:
    """Generate prompt for parameter tuning mutation.
    
    This is similar to EoH's m2 operator - identifies and modifies parameters.
    """
    parent_desc = parent_primitive.get("description", "Unknown")
    parent_code = parent_primitive.get("code", "")
    
    # Parameter tuning directions
    tune_directions = [
        "increasing sensitivity to distance/proximity",
        "decreasing sensitivity to distance/proximity", 
        "adding exponential scaling",
        "using logarithmic scaling",
        "adjusting weight coefficients",
        "modifying threshold values",
        "changing normalization factors",
    ]
    direction = random.choice(tune_directions)
    
    prompt = f"""Task: {task_description}

I have an algorithm with the following implementation:
Description: {parent_desc}
Code:
```python
{parent_code}
```

Please identify the main PARAMETERS in this algorithm (such as weights, thresholds, exponents, scaling factors) and create a NEW version with DIFFERENT parameter settings.

Tuning direction: {direction}

Requirements:
1. Identify 2-3 key parameters in the code
2. Modify these parameters to potentially improve performance
3. Keep the overall algorithm structure the same
4. The function must be named `{func_name}`
5. Input: {', '.join(func_inputs)}
6. Output: {', '.join(func_outputs)}

Provide:
{{A brief description of what parameters were changed and why}}
```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    # Your modified code here
    ...
```

Do not give additional explanations."""

    return prompt


