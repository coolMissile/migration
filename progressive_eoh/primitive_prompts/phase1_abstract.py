#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive abstraction prompt - extract general patterns."""


class PrimitiveAbstractPrompt:
    """Prompt for abstracting patterns from multiple primitives.
    
    This operator analyzes primitives that performed well at different
    scales and extracts a generalized version that works universally.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        primitives: list,
        scale_info: dict = None,
    ) -> str:
        """Generate primitive abstraction prompt.
        
        Args:
            problem_type: Type of problem.
            primitives: List of primitives to analyze.
            scale_info: Optional dict mapping primitive to scale/context.
        
        Returns:
            Prompt string for LLM.
        """
        primitives_text = ""
        for i, prim in enumerate(primitives):
            scale_note = ""
            if scale_info and prim.primitive_id in scale_info:
                scale_note = f" (Best at scale: {scale_info[prim.primitive_id]})"
            
            primitives_text += f"""
--- Primitive {i+1}{scale_note} ---
Name: {prim.name}
Description: {prim.description}
Fitness: {prim.fitness:.4f}

Code:
```python
{prim.code}
```
"""
        
        prompt = f"""You are an expert algorithm designer performing ABSTRACTION to find general patterns.

=== PRIMITIVES TO ANALYZE ===
{primitives_text}

=== YOUR TASK ===
Extract the COMMON PATTERNS from these primitives and create a GENERALIZED version that:
1. Captures the shared effective mechanism
2. Works well at ANY scale
3. Is more robust than any individual primitive

=== ABSTRACTION STRATEGIES ===
1. IDENTIFY: What computation do all primitives share?
2. PARAMETERIZE: What varies? Can it be made adaptive?
3. NORMALIZE: How to make values scale-invariant?
4. SIMPLIFY: What is the essential core?

=== OUTPUT FORMAT ===

STEP 1: Analyze the patterns:
{{Analysis: [COMMON PATTERN IDENTIFIED], Differences: [WHAT VARIES], Generalization: [HOW TO UNIFY]}}

STEP 2: Implement the generalized primitive:
{{Primitive: [NAME], Function: [WHAT IT COMPUTES], Advantage: [WHY IT'S MORE GENERAL]}}

```python
def generalized_primitive_name(...):
    '''Brief docstring - generalized from multiple specialized versions'''
    # Your generalized implementation
    ...
```

Provide ONLY the analysis, description, and code. No other explanations."""

        return prompt


