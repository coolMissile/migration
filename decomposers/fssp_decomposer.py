#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task decomposer for Flow Shop Scheduling Problem (FSSP).

Decomposition strategy:
- Dimension reduction: Reduce number of machines or jobs
- Focus on critical machines first, then expand
"""

import random
from typing import Any, Dict, List

import numpy as np

from .base import TaskDecomposer, SubProblem


class FSSPDecomposer(TaskDecomposer):
    """Decomposer for Flow Shop Scheduling Problem.
    
    FSSP instance format:
    {
        "name": str,
        "n_jobs": int,
        "n_machines": int,
        "processing_times": np.ndarray,  # (n_jobs, n_machines)
        "level": str,
    }
    """
    
    def __init__(self, scale_levels: List[int] = None):
        """Initialize FSSP decomposer.
        
        Args:
            scale_levels: Target number of jobs for each scale.
                         Default: [20, 50, 100] jobs (hard instances: 20-100).
        """
        if scale_levels is None:
            scale_levels = [20, 50, 100]  # Better coverage for hard instances
        super().__init__(scale_levels)
    
    def get_instance_scale(self, instance: Dict[str, Any]) -> int:
        """Get scale as number of jobs (primary dimension)."""
        return instance.get("n_jobs", 0)
    
    def decompose(
        self,
        instance: Dict[str, Any],
        target_scale: int,
    ) -> List[SubProblem]:
        """Decompose FSSP instance by reducing jobs and/or machines.
        
        Strategy:
        1. First reduce to 2-3 machines (learn basic scheduling skills)
        2. Then reduce number of jobs
        """
        # Support both 'tasks' and 'processing_times' keys
        processing_times = np.array(instance.get("processing_times", instance.get("tasks")))
        n_jobs, n_machines = processing_times.shape
        
        if n_jobs <= target_scale:
            return [SubProblem(
                data=instance,
                scale=n_jobs,
                parent_instance=instance,
                decomposition_info={"method": "no_decomposition"}
            )]
        
        # Strategy: Create multiple sub-problems with different job subsets
        n_subproblems = max(1, n_jobs // target_scale)
        
        # Sort jobs by total processing time to ensure diversity
        total_times = processing_times.sum(axis=1)
        sorted_job_indices = np.argsort(total_times)
        
        sub_problems = []
        for sub_idx in range(n_subproblems):
            # Select jobs by strided sampling for diversity
            selected_jobs = []
            for i in range(target_scale):
                job_idx = (sub_idx + i * n_subproblems) % n_jobs
                if sorted_job_indices[job_idx] not in selected_jobs:
                    selected_jobs.append(sorted_job_indices[job_idx])
                if len(selected_jobs) >= target_scale:
                    break
            
            # Ensure we have enough jobs
            while len(selected_jobs) < min(target_scale, n_jobs):
                remaining = [j for j in range(n_jobs) if j not in selected_jobs]
                if remaining:
                    selected_jobs.append(random.choice(remaining))
                else:
                    break
            
            selected_jobs = sorted(selected_jobs)
            sub_processing_times = processing_times[selected_jobs]
            
            # Optionally reduce machines for very early stages
            target_machines = n_machines
            if target_scale <= self.scale_levels[0]:
                # For smallest scale, also reduce machines
                target_machines = min(n_machines, 3)
                if target_machines < n_machines:
                    # Select machines with highest variance (most impact)
                    machine_variance = processing_times.var(axis=0)
                    selected_machines = np.argsort(machine_variance)[-target_machines:]
                    selected_machines = sorted(selected_machines)
                    sub_processing_times = sub_processing_times[:, selected_machines]
            
            sub_instance = {
                "name": f"{instance['name']}_sub{sub_idx}",
                "n_jobs": len(selected_jobs),
                "n_machines": sub_processing_times.shape[1],
                "tasks": sub_processing_times,  # Use 'tasks' to match actual instance format
                "level": instance.get("level", "unknown"),
            }
            
            sub_problems.append(SubProblem(
                data=sub_instance,
                scale=len(selected_jobs),
                parent_instance=instance,
                decomposition_info={
                    "method": "job_sampling",
                    "sub_index": sub_idx,
                    "selected_jobs": selected_jobs,
                    "n_machines_reduced": target_machines < n_machines,
                }
            ))
        
        return sub_problems
    
    def create_simplified_instance(
        self,
        instance: Dict[str, Any],
        target_scale: int,
        reduce_machines: bool = False,
    ) -> Dict[str, Any]:
        """Create a single simplified instance.
        
        Args:
            instance: Original FSSP instance.
            target_scale: Target number of jobs.
            reduce_machines: Whether to also reduce machine count.
        """
        # Support both 'tasks' and 'processing_times' keys
        processing_times = np.array(instance.get("processing_times", instance.get("tasks")))
        n_jobs, n_machines = processing_times.shape
        
        if n_jobs <= target_scale:
            return instance
        
        # Sample jobs with stratified sampling by total processing time
        total_times = processing_times.sum(axis=1)
        sorted_indices = np.argsort(total_times)
        
        # Stratified sampling
        selected_jobs = []
        stride = n_jobs / target_scale
        for i in range(target_scale):
            idx = min(int(i * stride), n_jobs - 1)
            selected_jobs.append(sorted_indices[idx])
        
        selected_jobs = sorted(set(selected_jobs))
        
        # Pad if needed
        while len(selected_jobs) < target_scale:
            remaining = [j for j in range(n_jobs) if j not in selected_jobs]
            if remaining:
                selected_jobs.append(random.choice(remaining))
            else:
                break
        
        selected_jobs = sorted(selected_jobs)[:target_scale]
        sub_processing_times = processing_times[selected_jobs]
        
        # Optionally reduce machines
        target_machines = n_machines
        if reduce_machines:
            target_machines = min(n_machines, 3)
            machine_variance = processing_times.var(axis=0)
            selected_machines = np.argsort(machine_variance)[-target_machines:]
            selected_machines = sorted(selected_machines)
            sub_processing_times = sub_processing_times[:, selected_machines]
        
        return {
            "name": f"{instance['name']}_simplified_{target_scale}",
            "n_jobs": len(selected_jobs),
            "n_machines": sub_processing_times.shape[1],
            "tasks": sub_processing_times,  # Use 'tasks' to match actual instance format
            "level": instance.get("level", "unknown"),
        }

