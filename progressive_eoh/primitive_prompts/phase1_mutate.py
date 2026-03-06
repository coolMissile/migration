#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive mutation prompt - modify primitive structure."""


class PrimitiveMutatePrompt:
    """Prompt for mutating an existing primitive.
    
    This operator modifies the core logic of a primitive while
    keeping its general purpose. Changes should be structural,
    not just parameter tweaks.
    """
    
    MUTATION_STRATEGIES = [
        "replace_operation: Change mathematical operations (e.g., multiply → divide, log → exp)",
        "change_order: Reorder computation steps",
        "add_feature: Add a new computational element",
        "remove_feature: Simplify by removing an element",
        "change_normalization: Alter how values are normalized/scaled",
        "invert_logic: Flip the approach (e.g., maximize → minimize)",
        "add_condition: Make behavior conditional on input properties",
        "change_aggregation: Alter how multiple values are combined",
    ]
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        parent_primitive,
        mutation_hint: str = None,
    ) -> str:
        """Generate primitive mutation prompt."""
        strategies_text = "\n".join([f"  - {s}" for s in cls.MUTATION_STRATEGIES])
        
        mutation_direction = ""
        if mutation_hint:
            mutation_direction = f"\nTRY THIS: {mutation_hint}\n"
        
        prompt = f"""You are mutating an algorithm to potentially improve it.

=== PARENT ALGORITHM ===
Name: {parent_primitive.name}
Description: {parent_primitive.description}
Fitness: {parent_primitive.fitness:.4f} (lower is better)

Code:
```python
{parent_primitive.code}
```

=== YOUR TASK ===
Create a MUTATED version. Change the STRUCTURE/LOGIC, not just numbers.
{mutation_direction}
=== MUTATION STRATEGIES ===
{strategies_text}

=== REQUIREMENTS ===
1. Keep the SAME function signature
2. Change the core computation approach
3. Use numpy efficiently
4. Aim for better fitness

=== OUTPUT FORMAT ===

{{Primitive: [NAME], Mutation: [WHAT CHANGED], Rationale: [WHY BETTER]}}

```python
import numpy as np

# Your mutated implementation with SAME function signature
...
```"""

        return prompt

