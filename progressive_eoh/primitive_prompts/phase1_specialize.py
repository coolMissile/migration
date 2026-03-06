#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive specialization prompt - create specialized variants."""


class PrimitiveSpecializePrompt:
    """Prompt for creating a specialized variant of a primitive.
    
    This operator takes a general primitive and creates a version
    optimized for a specific scenario or characteristic.
    """
    
    SPECIALIZATION_TARGETS = {
        "tsp": [
            "clustered instances (cities form groups)",
            "uniform random instances (evenly distributed)",
            "large-scale instances (many cities)",
            "dense instances (many nearby cities)",
            "sparse instances (cities far apart)",
        ],
        "bpp": [
            "items with similar sizes",
            "items with high variance in sizes",
            "few large items, many small items",
            "tight capacity constraints",
            "relaxed capacity constraints",
        ],
        "fssp": [
            "many jobs, few machines",
            "few jobs, many machines",
            "jobs with similar processing times",
            "jobs with high variance in times",
            "bottleneck machines present",
        ],
        "cvrp": [
            "clustered customers",
            "uniform customer distribution",
            "high-demand customers",
            "tight vehicle capacity",
            "many vehicles needed",
        ],
    }
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        primitive,
        specialization_target: str = None,
    ) -> str:
        """Generate primitive specialization prompt.
        
        Args:
            problem_type: Type of problem.
            primitive: The primitive to specialize.
            specialization_target: Specific scenario to optimize for.
        
        Returns:
            Prompt string for LLM.
        """
        targets = cls.SPECIALIZATION_TARGETS.get(problem_type, [])
        targets_text = "\n".join([f"  - {t}" for t in targets])
        
        target_direction = ""
        if specialization_target:
            target_direction = f"\nSPECIALIZE FOR: {specialization_target}\n"
        else:
            target_direction = f"""
POSSIBLE SPECIALIZATIONS:
{targets_text}

Choose one that could benefit from specialized handling.
"""
        
        prompt = f"""You are an expert algorithm designer performing SPECIALIZATION.

=== GENERAL PRIMITIVE ===
Name: {primitive.name}
Description: {primitive.description}
Fitness: {primitive.fitness:.4f}

Code:
```python
{primitive.code}
```
{target_direction}
=== YOUR TASK ===
Create a SPECIALIZED variant of this primitive optimized for the target scenario.

=== SPECIALIZATION STRATEGIES ===
1. ADD domain-specific optimizations
2. TUNE implicit parameters for the scenario
3. ADD conditional logic for the specific case
4. EXPLOIT known properties of the scenario
5. TRADE generality for performance

=== OUTPUT FORMAT ===

STEP 1: Describe specialization:
{{Primitive: [NAME], Specialized for: [TARGET SCENARIO], Optimization: [WHAT MAKES IT BETTER FOR THIS CASE]}}

STEP 2: Implement the specialized primitive:

```python
def specialized_primitive_name(...):
    '''Brief docstring - specialized for [scenario]'''
    # Your specialized implementation
    ...
```

Provide ONLY the description and code. No other explanations."""

        return prompt


