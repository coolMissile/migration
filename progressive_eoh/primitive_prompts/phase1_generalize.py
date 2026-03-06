"""Phase 1: Generalize - Simplify to improve generalization."""

import random


def get_generalize_prompt(
    problem_type: str,
    task_description: str,
    func_name: str,
    func_inputs: list,
    func_outputs: list,
    parent_primitive: dict,
) -> str:
    """Generate prompt for generalization mutation.
    
    This is similar to EoH's m3 operator - identifies overfitting components
    and simplifies them for better generalization.
    """
    parent_desc = parent_primitive.get("description", "Unknown")
    parent_code = parent_primitive.get("code", "")
    
    prompt = f"""Task: {task_description}

I have an algorithm that may be overfitting to specific instances:
Description: {parent_desc}
Code:
```python
{parent_code}
```

Please analyze this algorithm and:
1. Identify components that might be OVERFITTING to in-distribution instances
   (e.g., hardcoded values, very specific conditions, complex nested logic)
2. SIMPLIFY these components to improve generalization to new instances
3. Remove unnecessary complexity while keeping the core idea

Common overfitting patterns to look for:
- Magic numbers that only work for specific problem sizes
- Too many conditional branches
- Over-complicated mathematical expressions
- Redundant computations

Requirements:
1. Simplify the algorithm while preserving its core logic
2. Make it more robust to different input sizes and distributions
3. The function must be named `{func_name}`
4. Input: {', '.join(func_inputs)}
5. Output: {', '.join(func_outputs)}

Provide:
{{A description of what overfitting components you identified and how you simplified them}}
```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    # Your simplified, more general code here
    ...
```

Do not give additional explanations."""

    return prompt


