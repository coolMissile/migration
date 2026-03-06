#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive simplification prompt - simplify complex primitives."""


class PrimitiveSimplifyPrompt:
    """Prompt for simplifying a complex primitive.
    
    This operator takes a potentially over-engineered primitive and
    distills it to its essential core, removing unnecessary complexity.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        primitive,
    ) -> str:
        """Generate primitive simplification prompt.
        
        Args:
            problem_type: Type of problem.
            primitive: The primitive to simplify.
        
        Returns:
            Prompt string for LLM.
        """
        prompt = f"""You are an expert algorithm designer performing SIMPLIFICATION.

=== PRIMITIVE TO SIMPLIFY ===
Name: {primitive.name}
Description: {primitive.description}
Fitness: {primitive.fitness:.4f}

Code:
```python
{primitive.code}
```

=== YOUR TASK ===
SIMPLIFY this primitive while preserving its core effectiveness.

=== SIMPLIFICATION PRINCIPLES ===
1. OCCAM'S RAZOR: Simpler is often better
2. IDENTIFY the essential computation
3. REMOVE redundant or marginal operations
4. STREAMLINE the code flow
5. Fewer operations = faster execution = scales better

=== WHAT TO CONSIDER REMOVING ===
- Overly complex normalization
- Redundant safety checks
- Multiple similar terms that could be one
- Complex conditionals that rarely trigger
- Operations with minimal impact on result

=== OUTPUT FORMAT ===

STEP 1: Analyze complexity:
{{Complexity Analysis: [WHAT SEEMS UNNECESSARY], Core: [THE ESSENTIAL COMPUTATION], Simplification: [WHAT TO REMOVE]}}

STEP 2: Implement the simplified primitive:
{{Primitive: [NAME], Function: [WHAT IT DOES NOW], Simplified: [HOW IT'S SIMPLER]}}

```python
def simplified_primitive_name(...):
    '''Brief docstring - simplified version'''
    # Your simplified implementation (aim for fewer lines)
    ...
```

Provide ONLY the analysis, description, and code. No other explanations."""

        return prompt


