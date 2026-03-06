#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare fixed instance sets for fair evaluation.

This script:
1. Selects and fixes Hard instances for each problem (20 or all if fewer)
2. Uses decomposers to generate Easy/Mid instances FROM these Hard instances
3. Saves everything to JSON files for reproducibility

The key guarantee: Phase 3 (Hard) uses IDENTICAL instances as Baseline.
"""

import json
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)

# Import decomposers
import sys
sys.path.insert(0, str(Path(__file__).parent))

from decomposers import BPPDecomposer, TSPDecomposer, FSSPDecomposer, CVRPDecomposer
from progressive_eoh.problems import BPPProblem, TSPProblem, FSSPProblem, CVRPProblem

OUTPUT_DIR = Path(__file__).parent / "fixed_instances"


def prepare_tsp_instances():
    """Prepare fixed TSP instances."""
    print("\n" + "="*50)
    print("Preparing TSP instances")
    print("="*50)
    
    # Load all instances
    problem = TSPProblem(eval_mode="hard_only")
    hard_instances = problem.instances_by_difficulty["hard"]
    
    print(f"Total hard instances available: {len(hard_instances)}")
    
    # Fix 20 hard instances (or all if fewer)
    n_hard = min(20, len(hard_instances))
    fixed_hard = random.sample(hard_instances, n_hard) if len(hard_instances) > n_hard else hard_instances
    
    print(f"Fixed hard instances: {n_hard}")
    for inst in fixed_hard:
        print(f"  - {inst['name']}: {inst['n_cities']} cities")
    
    # Decompose to Easy (50 cities) and Mid (150 cities)
    decomposer = TSPDecomposer(scale_levels=[50, 150, 300])
    
    easy_instances = []
    mid_instances = []
    
    for hard_inst in fixed_hard:
        # Generate 3 easy instances per hard
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 50)
            simplified['name'] = f"{hard_inst['name']}_easy_{i}"
            easy_instances.append(simplified)
        
        # Generate 3 mid instances per hard
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 150)
            simplified['name'] = f"{hard_inst['name']}_mid_{i}"
            mid_instances.append(simplified)
    
    print(f"Generated easy instances: {len(easy_instances)}")
    print(f"Generated mid instances: {len(mid_instances)}")
    
    # Save
    output_path = OUTPUT_DIR / "tsp"
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy arrays to lists for JSON
    def convert_instance(inst):
        return {
            "name": inst["name"],
            "coordinates": inst["coordinates"].tolist() if hasattr(inst["coordinates"], 'tolist') else inst["coordinates"],
            "distances": inst["distances"].tolist() if hasattr(inst["distances"], 'tolist') else inst["distances"],
            "n_cities": inst["n_cities"],
            "level": inst.get("level", "hard"),
        }
    
    with open(output_path / "hard.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in fixed_hard], f)
    
    with open(output_path / "easy.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in easy_instances], f)
    
    with open(output_path / "mid.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in mid_instances], f)
    
    print(f"Saved to {output_path}")
    return len(fixed_hard), len(easy_instances), len(mid_instances)


def prepare_bpp_instances():
    """Prepare fixed BPP instances."""
    print("\n" + "="*50)
    print("Preparing BPP instances")
    print("="*50)
    
    problem = BPPProblem(eval_mode="hard_only")
    hard_instances = problem.instances_by_difficulty["hard"]
    
    print(f"Total hard instances available: {len(hard_instances)}")
    
    n_hard = min(20, len(hard_instances))
    fixed_hard = random.sample(hard_instances, n_hard) if len(hard_instances) > n_hard else hard_instances
    
    print(f"Fixed hard instances: {n_hard}")
    for inst in fixed_hard:
        print(f"  - {inst['name']}: {inst['num_items']} items")
    
    decomposer = BPPDecomposer(scale_levels=[100, 150, 300])
    
    easy_instances = []
    mid_instances = []
    
    for hard_inst in fixed_hard:
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 1000)
            simplified['name'] = f"{hard_inst['name']}_easy_{i}"
            easy_instances.append(simplified)
        
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 5000)
            simplified['name'] = f"{hard_inst['name']}_mid_{i}"
            mid_instances.append(simplified)
    
    print(f"Generated easy instances: {len(easy_instances)}")
    print(f"Generated mid instances: {len(mid_instances)}")
    
    output_path = OUTPUT_DIR / "bpp"
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / "hard.json", 'w') as f:
        json.dump(fixed_hard, f)
    
    with open(output_path / "easy.json", 'w') as f:
        json.dump(easy_instances, f)
    
    with open(output_path / "mid.json", 'w') as f:
        json.dump(mid_instances, f)
    
    print(f"Saved to {output_path}")
    return len(fixed_hard), len(easy_instances), len(mid_instances)


def prepare_fssp_instances():
    """Prepare fixed FSSP instances."""
    print("\n" + "="*50)
    print("Preparing FSSP instances")
    print("="*50)
    
    problem = FSSPProblem(eval_mode="hard_only")
    hard_instances = problem.instances_by_difficulty["hard"]
    
    print(f"Total hard instances available: {len(hard_instances)}")
    
    # FSSP only has 10 hard instances, use all
    fixed_hard = hard_instances
    n_hard = len(fixed_hard)
    
    print(f"Fixed hard instances: {n_hard}")
    for inst in fixed_hard:
        print(f"  - {inst['name']}: {inst['n_jobs']} jobs x {inst['n_machines']} machines")
    
    decomposer = FSSPDecomposer(scale_levels=[15, 30, 50])
    
    easy_instances = []
    mid_instances = []
    
    for hard_inst in fixed_hard:
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 15)
            simplified['name'] = f"{hard_inst['name']}_easy_{i}"
            easy_instances.append(simplified)
        
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 30)
            simplified['name'] = f"{hard_inst['name']}_mid_{i}"
            mid_instances.append(simplified)
    
    print(f"Generated easy instances: {len(easy_instances)}")
    print(f"Generated mid instances: {len(mid_instances)}")
    
    output_path = OUTPUT_DIR / "fssp"
    output_path.mkdir(parents=True, exist_ok=True)
    
    def convert_instance(inst):
        return {
            "name": inst["name"],
            "tasks": inst["tasks"].tolist() if hasattr(inst["tasks"], 'tolist') else inst["tasks"],
            "n_jobs": inst["n_jobs"],
            "n_machines": inst["n_machines"],
        }
    
    with open(output_path / "hard.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in fixed_hard], f)
    
    with open(output_path / "easy.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in easy_instances], f)
    
    with open(output_path / "mid.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in mid_instances], f)
    
    print(f"Saved to {output_path}")
    return len(fixed_hard), len(easy_instances), len(mid_instances)


def prepare_cvrp_instances():
    """Prepare fixed CVRP instances."""
    print("\n" + "="*50)
    print("Preparing CVRP instances")
    print("="*50)
    
    problem = CVRPProblem(eval_mode="hard_only")
    hard_instances = problem.instances_by_difficulty["hard"]
    
    print(f"Total hard instances available: {len(hard_instances)}")
    
    n_hard = min(20, len(hard_instances))
    fixed_hard = random.sample(hard_instances, n_hard) if len(hard_instances) > n_hard else hard_instances
    
    print(f"Fixed hard instances: {n_hard}")
    for inst in fixed_hard[:5]:
        print(f"  - {inst['name']}: {inst['n_customers']} customers")
    if len(fixed_hard) > 5:
        print(f"  ... and {len(fixed_hard) - 5} more")
    
    decomposer = CVRPDecomposer(scale_levels=[20, 50, 100])
    
    easy_instances = []
    mid_instances = []
    
    for hard_inst in fixed_hard:
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 20)
            simplified['name'] = f"{hard_inst['name']}_easy_{i}"
            easy_instances.append(simplified)
        
        for i in range(3):
            simplified = decomposer.create_simplified_instance(hard_inst, 50)
            simplified['name'] = f"{hard_inst['name']}_mid_{i}"
            mid_instances.append(simplified)
    
    print(f"Generated easy instances: {len(easy_instances)}")
    print(f"Generated mid instances: {len(mid_instances)}")
    
    output_path = OUTPUT_DIR / "cvrp"
    output_path.mkdir(parents=True, exist_ok=True)
    
    def convert_instance(inst):
        return {
            "name": inst["name"],
            "demands": inst["demands"].tolist() if hasattr(inst["demands"], 'tolist') else inst["demands"],
            "coordinates": inst["coordinates"].tolist() if hasattr(inst["coordinates"], 'tolist') else inst["coordinates"],
            "capacity": inst["capacity"],
            "n_customers": inst["n_customers"],
        }
    
    with open(output_path / "hard.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in fixed_hard], f)
    
    with open(output_path / "easy.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in easy_instances], f)
    
    with open(output_path / "mid.json", 'w') as f:
        json.dump([convert_instance(inst) for inst in mid_instances], f)
    
    print(f"Saved to {output_path}")
    return len(fixed_hard), len(easy_instances), len(mid_instances)


def main():
    """Prepare all fixed instance sets."""
    print("="*60)
    print("PREPARING FIXED INSTANCE SETS")
    print("="*60)
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Prepare each problem type
    results['tsp'] = prepare_tsp_instances()
    results['bpp'] = prepare_bpp_instances()
    results['fssp'] = prepare_fssp_instances()
    results['cvrp'] = prepare_cvrp_instances()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"{'Problem':<10} {'Hard':<10} {'Easy':<10} {'Mid':<10}")
    print("-"*40)
    for problem, (hard, easy, mid) in results.items():
        print(f"{problem.upper():<10} {hard:<10} {easy:<10} {mid:<10}")
    
    # Save metadata
    metadata = {
        "seed": 42,
        "instances": {
            problem: {"hard": hard, "easy": easy, "mid": mid}
            for problem, (hard, easy, mid) in results.items()
        }
    }
    
    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nAll instances saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    results = {}
    results['tsp'] = prepare_tsp_instances()
    for problem, (hard, easy, mid) in results.items():
        print(f"{problem.upper():<10} {hard:<10} {easy:<10} {mid:<10}")

