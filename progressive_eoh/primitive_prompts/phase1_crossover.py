#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive crossover prompt - combine ideas from two primitives."""


class PrimitiveCrossoverPrompt:
    """Prompt for crossing over two primitives.
    
    This operator fuses the core ideas from two different primitives
    to create a new one that combines their strengths.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        primitive_a,
        primitive_b,
    ) -> str:
        """Generate primitive crossover prompt."""
        prompt = f"""Combine two algorithms into a better one.

=== ALGORITHM A (fitness: {primitive_a.fitness:.4f}) ===
{primitive_a.description}

```python
{primitive_a.code}
```

=== ALGORITHM B (fitness: {primitive_b.fitness:.4f}) ===
{primitive_b.description}

```python
{primitive_b.code}
```

=== YOUR TASK ===
Create a NEW algorithm combining the best ideas from both.

=== COMBINATION STRATEGIES ===
1. BLEND: Merge formulas
2. CASCADE: Output of A feeds B
3. SELECTIVE: Best elements from each
4. WEIGHTED: Weighted combination
5. ADAPTIVE: Switch based on input

=== OUTPUT FORMAT ===

{{Primitive: [NAME], From A: [IDEA], From B: [IDEA], Combined: [HOW]}}

```python
import numpy as np

# Combined algorithm with SAME function signature as parents
...
```"""

        return prompt

