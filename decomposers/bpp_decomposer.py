#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task decomposer for Bin Packing Problem (BPP).

Decomposition strategy:
- Scale reduction: Divide items into groups, each group becomes a sub-problem
- Maintains relative item size distribution within each group
"""

import random
from typing import Any, Dict, List

from .base import TaskDecomposer, SubProblem


class BPPDecomposer(TaskDecomposer):
    """Decomposer for Bin Packing Problem.
    
    BPP instance format:
    {
        "name": str,
        "capacity": int,
        "num_items": int,
        "items": List[int]  # item sizes
    }
    """
    
    def __init__(self, scale_levels: List[int] = None):
        """Initialize BPP decomposer.
        
        Args:
            scale_levels: Target number of items for each scale.
                         Default: [100, 150, 250] items (hard instances: 250).
        """
        if scale_levels is None:
            scale_levels = [100, 150, 250]  # Better coverage for hard instances
        super().__init__(scale_levels)
    
    def get_instance_scale(self, instance: Dict[str, Any]) -> int:
        """Get scale as number of items."""
        return instance.get("num_items", len(instance.get("items", [])))
    
    def decompose(
        self,
        instance: Dict[str, Any],
        target_scale: int,
    ) -> List[SubProblem]:
        """Decompose BPP instance by grouping items.
        
        Strategy:
        1. Sort items by size
        2. Divide into groups of target_scale items
        3. Each group maintains diversity by interleaving from sorted list
        """
        items = instance["items"]
        capacity = instance["capacity"]
        n_items = len(items)
        
        if n_items <= target_scale:
            # Instance is already small enough
            return [SubProblem(
                data=instance,
                scale=n_items,
                parent_instance=instance,
                decomposition_info={"method": "no_decomposition"}
            )]
        
        # Sort items and interleave to ensure size diversity in each group
        sorted_items = sorted(items)
        n_groups = max(1, n_items // target_scale)
        
        groups = [[] for _ in range(n_groups)]
        for i, item in enumerate(sorted_items):
            groups[i % n_groups].append(item)
        
        sub_problems = []
        for idx, group_items in enumerate(groups):
            if len(group_items) < 10:  # Skip very small groups
                continue
            
            sub_instance = {
                "name": f"{instance['name']}_sub{idx}",
                "capacity": capacity,
                "num_items": len(group_items),
                "items": group_items,
            }
            
            sub_problems.append(SubProblem(
                data=sub_instance,
                scale=len(group_items),
                parent_instance=instance,
                decomposition_info={
                    "method": "item_grouping",
                    "group_index": idx,
                    "n_groups": n_groups,
                }
            ))
        
        return sub_problems
    
    def create_simplified_instance(
        self,
        instance: Dict[str, Any],
        target_scale: int,
    ) -> Dict[str, Any]:
        """Create a single simplified instance by random sampling.
        
        This is useful for creating training instances at a specific scale.
        """
        items = instance["items"]
        capacity = instance["capacity"]
        n_items = len(items)
        
        if n_items <= target_scale:
            return instance
        
        # Sample items with stratified sampling to maintain size distribution
        sorted_items = sorted(items)
        
        # Divide into bins and sample proportionally
        n_bins = min(10, n_items // 5)
        bin_size = n_items // n_bins
        
        sampled_items = []
        samples_per_bin = target_scale // n_bins
        
        for i in range(n_bins):
            start = i * bin_size
            end = start + bin_size if i < n_bins - 1 else n_items
            bin_items = sorted_items[start:end]
            
            n_sample = min(samples_per_bin, len(bin_items))
            if i == n_bins - 1:
                # Last bin gets remaining quota
                n_sample = target_scale - len(sampled_items)
            
            sampled_items.extend(random.sample(bin_items, min(n_sample, len(bin_items))))
        
        return {
            "name": f"{instance['name']}_simplified_{target_scale}",
            "capacity": capacity,
            "num_items": len(sampled_items),
            "items": sampled_items,
        }

