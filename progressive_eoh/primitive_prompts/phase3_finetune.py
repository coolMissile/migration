#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hard finetune prompt - fine-tune parameters for hard instances."""


class HardFinetunePrompt:
    """Prompt for fine-tuning algorithm parameters for hard instances.
    
    This operator adjusts numerical parameters and thresholds
    to optimize performance on hard instances.
    """
    
    @classmethod
    def get_prompt(
        cls,
        problem_type: str,
        combination,
        func_name: str,
        func_inputs: list,
        func_outputs: list,
        hard_stats: dict = None,
        performance_history: list = None,
        input_output_info: str = "",
    ) -> str:
        """Generate hard finetune prompt.
        
        Args:
            problem_type: Type of problem.
            combination: The combination to fine-tune.
            func_name: Name of the function.
            func_inputs: Input parameter names.
            func_outputs: Output names.
            hard_stats: Statistics about hard instances.
            performance_history: Past performance data.
            input_output_info: Data format information.
        
        Returns:
            Prompt string for LLM.
        """
        stats_text = ""
        if hard_stats:
            stats_text = f"""
=== HARD INSTANCE STATISTICS ===
Scale: {hard_stats.get('scale_min', '?')} - {hard_stats.get('scale_max', '?')} (avg: {hard_stats.get('scale_avg', '?')})
Value ranges: {hard_stats.get('value_ranges', 'unknown')}
Density: {hard_stats.get('density', 'unknown')}
"""
        
        history_text = ""
        if performance_history:
            history_text = "\n=== PERFORMANCE HISTORY ===\n"
            for entry in performance_history[-5:]:
                history_text += f"  - {entry}\n"
        
        io_info_text = ""
        if input_output_info:
            io_info_text = f"""
=== CRITICAL: INPUT/OUTPUT FORMAT ===
{input_output_info}
"""
        
        prompt = f"""You are an expert algorithm designer performing PARAMETER FINE-TUNING.

=== CURRENT ALGORITHM ===
Description: {combination.description}
Fitness: {combination.fitness:.4f}

Code:
```python
{combination.code}
```
{stats_text}{history_text}{io_info_text}
=== YOUR TASK ===
FINE-TUNE the numerical parameters to optimize for hard instances.

=== PARAMETERS TO CONSIDER ===
1. WEIGHTS: How different components are balanced
2. THRESHOLDS: Cutoff values for decisions
3. TEMPERATURE: Controls randomness/greediness
4. SCALING FACTORS: How values are normalized
5. EXPONENTS: Powers in formulas
6. EPSILON VALUES: Numerical stability constants

=== FINE-TUNING STRATEGIES ===
1. ANALYZE current parameter values
2. Consider how hard instances differ from small ones
3. Adjust parameters to better fit hard instance characteristics:
   - Larger scale → may need different normalization
   - More uniform → may need sharper distinctions
   - Higher variance → may need more robust parameters

=== OUTPUT FORMAT ===

STEP 1: Parameter analysis:
{{Current Parameters: [LIST KEY PARAMS], Adjustments: [WHAT AND WHY], Expected Impact: [HOW IT HELPS]}}

STEP 2: Implement fine-tuned version:

```python
import numpy as np

def {func_name}({', '.join(func_inputs)}):
    '''
    Fine-tuned algorithm for hard instances.
    Tuned parameters: [list adjusted params]
    '''
    # Fine-tuned implementation
    # Key parameter changes:
    # - param1: old_value -> new_value (reason)
    # - param2: old_value -> new_value (reason)
    
    return {func_outputs[0] if func_outputs else 'result'}
```

Provide ONLY the analysis and code. No other explanations."""

        return prompt

