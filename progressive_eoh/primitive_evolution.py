#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Primitive evolution operators - implements all evolutionary operators."""

import random
import re
from typing import Any, Dict, List, Optional, Tuple

from .cfg import (
    LLM_API_ENDPOINT as API_ENDPOINT,
    LLM_API_KEY as API_KEY,
    LLM_MODEL as MODEL,
)
from .primitives.base import Primitive, PrimitiveLibrary
from .primitives.combination import Combination, CombinationPopulation

# Import prompts
from .primitive_prompts.phase1_discover import PrimitiveDiscoverPrompt
from .primitive_prompts.phase1_mutate import PrimitiveMutatePrompt
from .primitive_prompts.phase1_crossover import PrimitiveCrossoverPrompt
from .primitive_prompts.phase1_abstract import PrimitiveAbstractPrompt
from .primitive_prompts.phase1_simplify import PrimitiveSimplifyPrompt
from .primitive_prompts.phase1_specialize import PrimitiveSpecializePrompt
from .primitive_prompts.phase1_param_tune import get_param_tune_prompt
from .primitive_prompts.phase1_select_best import get_select_best_prompt
from .primitive_prompts.phase1_generalize import get_generalize_prompt

from .primitive_prompts.phase2_design import CombinationDesignPrompt
from .primitive_prompts.phase2_restructure import CombinationRestructurePrompt
from .primitive_prompts.phase2_substitute import CombinationSubstitutePrompt

from .primitive_prompts.phase3_ensemble import HardEnsemblePrompt
from .primitive_prompts.phase3_adaptive import HardAdaptivePrompt
from .primitive_prompts.phase3_specialize import HardSpecializePrompt
from .primitive_prompts.phase3_repair import HardRepairPrompt
from .primitive_prompts.phase3_finetune import HardFinetunePrompt

# Import LLM interface
# try:
#     from eoh.llm.interface_LLM import InterfaceLLM
# except ImportError:
#     from EoH.eoh.src.eoh.llm.interface_LLM import InterfaceLLM

import requests

class InterfaceLLM:
    """Interface for interacting with the LLM API."""

    def __init__(self, api_endpoint: str, api_key: str, model: str, debug_mode: bool = False, llm_use_local: bool = False, llm_local_url: str = None):
        self.api_endpoint = api_endpoint
        self.api_key = api_key
        self.model = model
        self.n_trial = 5
        self.llm_use_local = llm_use_local
        self.llm_local_url = llm_local_url
        self.debug_mode = debug_mode

    def get_response(self, prompt_content):
            payload_explanation = {
            "model": self.model,
            "messages": [
                # {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt_content}
                ],
            }
            headers = {
            "Authorization": "Bearer " + self.api_key,
            "User-Agent": "Apifox/1.0.0 (https://apifox.com)",
            "Content-Type": "application/json",
            "x-api2d-no-cache": "1"
            }

            response = None
            n_trial = 1
            while True:
                n_trial += 1
                if n_trial > self.n_trial:
                    return response
                try:
                    res = requests.post(self.api_endpoint, headers=headers, json=payload_explanation)
                    json_data = res.json()
                    response = json_data["choices"][0]["message"]["content"] 
                    break
                except:
                    print("Error in API. Restarting the process...")
                    exit(0)
                    continue
            return response


class PrimitiveEvolution:
    """Implements all primitive evolution operators."""
    
    def __init__(
        self,
        problem_type: str,
        task_description: str,
        func_name: str,
        func_inputs: List[str],
        func_outputs: List[str],
        input_output_info: str = "",
        debug_mode: bool = False,
    ):
        """Initialize primitive evolution.
        
        Args:
            problem_type: Type of problem (tsp, bpp, fssp, cvrp).
            task_description: Description of the problem.
            func_name: Name of the function to generate.
            func_inputs: List of input parameter names.
            func_outputs: List of output names.
            input_output_info: Additional I/O information.
            debug_mode: Whether to print debug info.
        """
        self.problem_type = problem_type
        self.task_description = task_description
        self.func_name = func_name
        self.func_inputs = func_inputs
        self.func_outputs = func_outputs
        self.input_output_info = input_output_info
        self.debug_mode = debug_mode
        
        # LLM interface
        self.llm = InterfaceLLM(
            API_ENDPOINT, API_KEY, MODEL,
            llm_use_local=False,
            llm_local_url=None,
            debug_mode=debug_mode,
        )
        
        # Function signature for primitives
        self.func_signature = f"def primitive({', '.join(func_inputs)})"
    
    # ========== Phase 1: Primitive Discovery ==========
    
    def primitive_discover(
        self,
        existing_primitives: List[Primitive] = None,
        diversity_hint: str = None,
    ) -> Optional[Tuple[str, str, str]]:
        """Discover a new primitive from scratch.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveDiscoverPrompt.get_prompt(
            problem_type=self.problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            existing_primitives=existing_primitives,
            diversity_hint=diversity_hint,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_mutate(
        self,
        parent: Primitive,
        mutation_hint: str = None,
    ) -> Optional[Tuple[str, str, str]]:
        """Mutate a primitive's structure.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveMutatePrompt.get_prompt(
            problem_type=self.problem_type,
            parent_primitive=parent,
            mutation_hint=mutation_hint,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_crossover(
        self,
        parent_a: Primitive,
        parent_b: Primitive,
    ) -> Optional[Tuple[str, str, str]]:
        """Crossover two primitives.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveCrossoverPrompt.get_prompt(
            problem_type=self.problem_type,
            primitive_a=parent_a,
            primitive_b=parent_b,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_abstract(
        self,
        primitives: List[Primitive],
        scale_info: Dict[str, int] = None,
    ) -> Optional[Tuple[str, str, str]]:
        """Abstract patterns from multiple primitives.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveAbstractPrompt.get_prompt(
            problem_type=self.problem_type,
            primitives=primitives,
            scale_info=scale_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_simplify(
        self,
        primitive: Primitive,
    ) -> Optional[Tuple[str, str, str]]:
        """Simplify a complex primitive.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveSimplifyPrompt.get_prompt(
            problem_type=self.problem_type,
            primitive=primitive,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_specialize(
        self,
        primitive: Primitive,
        specialization_target: str = None,
    ) -> Optional[Tuple[str, str, str]]:
        """Create a specialized variant of a primitive.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        prompt = PrimitiveSpecializePrompt.get_prompt(
            problem_type=self.problem_type,
            primitive=primitive,
            specialization_target=specialization_target,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_param_tune(
        self,
        parent: Primitive,
    ) -> Optional[Tuple[str, str, str]]:
        """Tune parameters of a primitive (similar to EoH's m2).
        
        Identifies key parameters and creates a variant with different settings.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        parent_dict = {
            "description": parent.description,
            "code": parent.code,
            "fitness": parent.fitness,
        }
        
        prompt = get_param_tune_prompt(
            problem_type=self.problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            parent_primitive=parent_dict,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_select_best(
        self,
        primitives: List[Primitive],
    ) -> Optional[Tuple[str, str, str]]:
        """Select best parts from multiple primitives (similar to EoH's e2).
        
        Analyzes multiple algorithms and combines the best components.
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        primitives_dicts = [
            {
                "description": p.description,
                "code": p.code,
                "fitness": p.fitness,
            }
            for p in primitives
        ]
        
        prompt = get_select_best_prompt(
            problem_type=self.problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            primitives=primitives_dicts,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    def primitive_generalize(
        self,
        parent: Primitive,
    ) -> Optional[Tuple[str, str, str]]:
        """Generalize a primitive by simplifying overfitting components (similar to EoH's m3).
        
        Returns:
            Tuple of (name, description, code) or None if failed.
        """
        parent_dict = {
            "description": parent.description,
            "code": parent.code,
            "fitness": parent.fitness,
        }
        
        prompt = get_generalize_prompt(
            problem_type=self.problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            parent_primitive=parent_dict,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_primitive_response(response)
    
    # ========== Phase 2: Combination Evolution ==========
    
    def combination_design(
        self,
        primitives: List[Primitive],
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Design a combination of primitives.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = CombinationDesignPrompt.get_prompt(
            problem_type=self.problem_type,
            task_description=self.task_description,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            primitives=primitives,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response, primitives)
    
    def combination_restructure(
        self,
        combination: Combination,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Restructure a combination.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = CombinationRestructurePrompt.get_prompt(
            problem_type=self.problem_type,
            current_combination=combination,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    def combination_substitute(
        self,
        combination: Combination,
        primitive_to_replace: str,
        candidates: List[Primitive],
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Substitute a primitive in a combination.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = CombinationSubstitutePrompt.get_prompt(
            problem_type=self.problem_type,
            current_combination=combination,
            primitive_to_replace=primitive_to_replace,
            candidate_primitives=candidates,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response, candidates)
    
    # ========== Phase 3: Hard Instance Optimization ==========
    
    def hard_ensemble(
        self,
        combinations: List[Combination],
        hard_stats: Dict[str, Any] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Create an ensemble of algorithms.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = HardEnsemblePrompt.get_prompt(
            problem_type=self.problem_type,
            combinations=combinations,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            hard_instance_stats=hard_stats,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    def hard_adaptive(
        self,
        combination: Combination,
        scale_range: Tuple[int, int] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Add scale-adaptive mechanisms.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = HardAdaptivePrompt.get_prompt(
            problem_type=self.problem_type,
            combination=combination,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            scale_range=scale_range,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    def hard_specialize(
        self,
        combination: Combination,
        large_scale_properties: Dict[str, Any] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Specialize for large-scale problems.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = HardSpecializePrompt.get_prompt(
            problem_type=self.problem_type,
            combination=combination,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            large_scale_properties=large_scale_properties,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    def hard_repair(
        self,
        combination: Combination,
        failure_info: Dict[str, Any] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Repair algorithm failures.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = HardRepairPrompt.get_prompt(
            problem_type=self.problem_type,
            combination=combination,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            failure_info=failure_info,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    def hard_finetune(
        self,
        combination: Combination,
        hard_stats: Dict[str, Any] = None,
        performance_history: List[str] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Fine-tune parameters for hard instances.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        prompt = HardFinetunePrompt.get_prompt(
            problem_type=self.problem_type,
            combination=combination,
            func_name=self.func_name,
            func_inputs=self.func_inputs,
            func_outputs=self.func_outputs,
            hard_stats=hard_stats,
            performance_history=performance_history,
            input_output_info=self.input_output_info,
        )
        
        response = self.llm.get_response(prompt)
        return self._parse_combination_response(response)
    
    # ========== Response Parsing ==========
    
    def _parse_primitive_response(
        self, 
        response: str
    ) -> Optional[Tuple[str, str, str]]:
        """Parse LLM response for primitive.
        
        Returns:
            Tuple of (name, description, code) or None.
        """
        if not response:
            return None
        
        try:
            # Extract description from braces
            desc_match = re.search(r'\{([^}]+)\}', response)
            description = desc_match.group(1) if desc_match else ""
            
            # Extract name from description
            name_match = re.search(r'Primitive:\s*([^,\}]+)', description)
            name = name_match.group(1).strip() if name_match else "unnamed_primitive"
            
            # Extract code
            code_match = re.search(r'```python\s*(.*?)```', response, re.DOTALL)
            code = code_match.group(1).strip() if code_match else None
            
            if not code:
                return None
            
            # Clean up name
            name = re.sub(r'[^\w]', '_', name.lower())
            
            return (name, description, code)
            
        except Exception as e:
            if self.debug_mode:
                print(f"Parse error: {e}")
            return None
    
    def _parse_combination_response(
        self,
        response: str,
        available_primitives: List[Primitive] = None,
    ) -> Optional[Tuple[str, str, str, List[str]]]:
        """Parse LLM response for combination.
        
        Returns:
            Tuple of (description, code, strategy, primitives_used) or None.
        """
        if not response:
            return None
        
        try:
            # Extract description from braces
            desc_match = re.search(r'\{([^}]+)\}', response)
            description = desc_match.group(1) if desc_match else ""
            
            # Extract strategy
            strategy_match = re.search(r'Strategy:\s*([^,\}]+)', description)
            strategy = strategy_match.group(1).strip() if strategy_match else "unknown"
            
            # Extract code
            code_match = re.search(r'```python\s*(.*?)```', response, re.DOTALL)
            code = code_match.group(1).strip() if code_match else None
            
            if not code:
                return None
            
            # Try to identify which primitives were used
            primitives_used = []
            if available_primitives:
                for prim in available_primitives:
                    if prim.name in code or prim.name in response:
                        primitives_used.append(prim.name)
            
            return (description, code, strategy, primitives_used)
            
        except Exception as e:
            if self.debug_mode:
                print(f"Parse error: {e}")
            return None

