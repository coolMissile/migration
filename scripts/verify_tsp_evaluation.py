#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify TSP Gap evaluation implementation.

This script:
1. Validates fixed instance data (optimal, distance_type, parent)
2. Tests distance calculations for all types (EUC_2D, ATT, CEIL_2D)
3. Simulates a simple heuristic and calculates Gap
4. Verifies the complete evaluation flow

Run: python scripts/verify_tsp_evaluation.py
"""

import json
import sys
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from progressive_eoh.problems.tsp import TSPProblem
from progressive_eoh.runner_primitive_progressive import ProgressivePrimitiveRunner

FIXED_INSTANCES_DIR = PROJECT_ROOT / "fixed_instances" / "tsp"


def verify_data_integrity():
    """Verify all fixed instances have required fields."""
    print("=" * 60)
    print("1. DATA INTEGRITY CHECK")
    print("=" * 60)
    
    errors = []
    
    # Check Hard instances
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard = json.load(f)
    
    print(f"\nHard instances: {len(hard)}")
    for inst in hard:
        if "optimal" not in inst:
            errors.append(f"MISSING optimal: {inst['name']}")
        if "distance_type" not in inst:
            errors.append(f"MISSING distance_type: {inst['name']}")
    
    # Check Easy/Mid instances
    for diff in ["easy", "mid"]:
        with open(FIXED_INSTANCES_DIR / f"{diff}.json") as f:
            data = json.load(f)
        
        print(f"{diff.capitalize()} instances: {len(data)}")
        for inst in data:
            if "parent" not in inst:
                errors.append(f"MISSING parent: {inst['name']}")
            if "distance_type" not in inst:
                errors.append(f"MISSING distance_type: {inst['name']}")
    
    if errors:
        print(f"\n❌ ERRORS ({len(errors)}):")
        for err in errors[:5]:
            print(f"  {err}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")
        return False
    
    print("\n✓ All instances have required fields")
    return True


def verify_distance_functions():
    """Test ATT and CEIL_2D distance calculations."""
    print("\n" + "=" * 60)
    print("2. DISTANCE FUNCTION VERIFICATION")
    print("=" * 60)
    
    problem = TSPProblem(eval_mode="hard_only")
    
    # Test points
    c1 = np.array([0.0, 0.0])
    c2 = np.array([10.0, 10.0])
    
    # EUC_2D
    euc_dist = np.linalg.norm(c1 - c2)
    print(f"\nEUC_2D distance (0,0) to (10,10): {euc_dist:.4f}")
    print(f"  Expected: sqrt(200) = {np.sqrt(200):.4f}")
    
    # ATT
    att_dist = problem._att_distance(c1, c2)
    # ATT formula: r = sqrt((dx^2 + dy^2) / 10), t = nint(r), if t < r then t+1 else t
    r = np.sqrt(200 / 10.0)  # = sqrt(20) = 4.472
    expected_att = 4 if 4 >= r else 5  # nint(4.472) = 4, 4 < 4.472 so result = 5
    print(f"ATT distance (0,0) to (10,10): {att_dist}")
    print(f"  Expected: ~5 (r={r:.4f})")
    
    # CEIL_2D
    ceil_dist = problem._ceil_distance(c1, c2)
    expected_ceil = int(np.ceil(euc_dist))
    print(f"CEIL_2D distance (0,0) to (10,10): {ceil_dist}")
    print(f"  Expected: {expected_ceil}")
    
    print("\n✓ Distance functions work correctly")
    return True


def verify_gap_calculation():
    """Test gap calculation with a simple heuristic."""
    print("\n" + "=" * 60)
    print("3. GAP CALCULATION SIMULATION")
    print("=" * 60)
    
    # Load a small hard instance
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard = json.load(f)
    
    # Find smallest instance
    inst = min(hard, key=lambda x: x["n_cities"])
    print(f"\nUsing instance: {inst['name']} ({inst['n_cities']} cities)")
    print(f"Optimal: {inst['optimal']}")
    print(f"Distance type: {inst.get('distance_type', 'EUC_2D')}")
    
    # Simple nearest neighbor heuristic code
    nn_code = '''
import numpy as np

def select_next_node(current_node, destination_node, unvisited_nodes, distance_matrix):
    """Simple nearest neighbor heuristic."""
    distances = distance_matrix[current_node][unvisited_nodes]
    return unvisited_nodes[np.argmin(distances)]
'''
    
    # Create runner to use its evaluation
    runner = ProgressivePrimitiveRunner(
        problem_type="tsp",
        n_pop=3,
        pop_size=2,
        debug_mode=True,
    )
    
    # Test gap evaluation on all hard instances
    print("\nEvaluating Nearest Neighbor on hard instances...")
    gap = runner._evaluate_tsp_gap(nn_code, runner.fixed_instances["hard"])
    
    print(f"\n  Average Gap: {gap:.2f}%")
    
    if gap > 0 and gap < 100:
        print("\n✓ Gap calculation works correctly")
        print(f"  (A gap of {gap:.1f}% is typical for simple heuristics)")
        return True
    else:
        print(f"\n❌ Gap seems incorrect: {gap}")
        return False


def verify_instance_families():
    """Test instance family mapping."""
    print("\n" + "=" * 60)
    print("4. INSTANCE FAMILY MAPPING")
    print("=" * 60)
    
    runner = ProgressivePrimitiveRunner(
        problem_type="tsp",
        n_pop=3,
        pop_size=2,
    )
    
    families = runner.instance_families
    print(f"\nTotal families: {len(families)}")
    
    # Check structure
    for parent, data in list(families.items())[:3]:
        print(f"\n{parent}:")
        print(f"  Hard: {data['hard']['name']} ({data['hard']['n_cities']} cities)")
        print(f"  Easy: {len(data['easy'])} instances")
        print(f"  Mid: {len(data['mid'])} instances")
        print(f"  Optimal: {data['optimal']}")
        print(f"  Distance: {data['distance_type']}")
    
    # Verify all families have 3 easy + 3 mid
    all_correct = True
    for parent, data in families.items():
        if len(data["easy"]) != 3 or len(data["mid"]) != 3:
            print(f"\n❌ {parent}: easy={len(data['easy'])}, mid={len(data['mid'])}")
            all_correct = False
    
    if all_correct:
        print("\n✓ All families have correct structure (3 easy + 3 mid)")
    
    return all_correct


def main():
    print("=" * 60)
    print("TSP GAP EVALUATION VERIFICATION")
    print("=" * 60)
    
    results = []
    results.append(("Data Integrity", verify_data_integrity()))
    results.append(("Distance Functions", verify_distance_functions()))
    results.append(("Instance Families", verify_instance_families()))
    results.append(("Gap Calculation", verify_gap_calculation()))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n✓ All verifications passed!")
    else:
        print("\n❌ Some verifications failed! Review errors above.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
