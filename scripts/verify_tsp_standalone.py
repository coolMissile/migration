#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone TSP Gap evaluation verification (no external dependencies).

This script verifies the complete data flow without importing the full framework.

Run: python scripts/verify_tsp_standalone.py
"""

import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
FIXED_INSTANCES_DIR = PROJECT_ROOT / "fixed_instances" / "tsp"


# =============================================
# Distance Functions (copied from tsp.py)
# =============================================

def att_distance(c1, c2):
    """ATT pseudo-Euclidean distance."""
    dx, dy = c1[0] - c2[0], c1[1] - c2[1]
    r = np.sqrt((dx * dx + dy * dy) / 10.0)
    t = int(r + 0.5)
    return t + 1 if t < r else t

def ceil_distance(c1, c2):
    """CEIL_2D distance."""
    return int(np.ceil(np.linalg.norm(np.array(c1) - np.array(c2))))

def geo_distance(c1, c2):
    """GEO geographic distance (TSPLIB format)."""
    PI = 3.141592
    RRR = 6378.388
    
    def to_radians(coord):
        deg = int(coord)
        minute = coord - deg
        return PI * (deg + 5.0 * minute / 3.0) / 180.0
    
    lat1 = to_radians(c1[0])
    lon1 = to_radians(c1[1])
    lat2 = to_radians(c2[0])
    lon2 = to_radians(c2[1])
    
    q1 = np.cos(lon1 - lon2)
    q2 = np.cos(lat1 - lat2)
    q3 = np.cos(lat1 + lat2)
    
    return int(RRR * np.arccos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)

def euc_distance(c1, c2):
    """Standard Euclidean distance."""
    return np.linalg.norm(np.array(c1) - np.array(c2))

def tour_cost(coords, route, distance_type="EUC_2D"):
    """Calculate total tour distance."""
    n = len(route)
    cost = 0.0
    for i in range(n):
        c1 = coords[route[i]]
        c2 = coords[route[(i + 1) % n]]
        if distance_type == "ATT":
            cost += att_distance(c1, c2)
        elif distance_type == "CEIL_2D":
            cost += ceil_distance(c1, c2)
        elif distance_type == "GEO":
            cost += geo_distance(c1, c2)
        else:
            cost += euc_distance(c1, c2)
    return cost



# =============================================
# Verification Functions
# =============================================

def verify_data():
    """Check all fixed instances have required fields."""
    print("=" * 60)
    print("1. DATA INTEGRITY")
    print("=" * 60)
    
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard = json.load(f)
    
    print(f"\nHard: {len(hard)} instances")
    
    missing_optimal = [h["name"] for h in hard if "optimal" not in h]
    missing_dt = [h["name"] for h in hard if "distance_type" not in h]
    
    if missing_optimal:
        print(f"  ❌ Missing 'optimal': {missing_optimal[:3]}")
        return False
    if missing_dt:
        print(f"  ❌ Missing 'distance_type': {missing_dt[:3]}")
        return False
    
    # Show distance type distribution
    dt_counts = {}
    for h in hard:
        dt = h.get("distance_type", "EUC_2D")
        dt_counts[dt] = dt_counts.get(dt, 0) + 1
    
    print(f"  Distance types: {dt_counts}")
    
    # Check easy/mid have parent
    for diff in ["easy", "mid"]:
        with open(FIXED_INSTANCES_DIR / f"{diff}.json") as f:
            data = json.load(f)
        missing = [d["name"] for d in data if "parent" not in d]
        if missing:
            print(f"  ❌ {diff.capitalize()}: missing 'parent' for {len(missing)} instances")
            return False
        print(f"  {diff.capitalize()}: {len(data)} instances (all have 'parent')")
    
    print("\n✓ Data integrity OK")
    return True


def verify_distance_calc():
    """Test distance calculations on a real instance."""
    print("\n" + "=" * 60)
    print("2. DISTANCE CALCULATION")
    print("=" * 60)
    
    # Test points
    c1, c2 = [0.0, 0.0], [100.0, 100.0]
    
    euc = euc_distance(c1, c2)
    att = att_distance(c1, c2)
    ceil = ceil_distance(c1, c2)
    
    print(f"\nTest: (0,0) to (100,100)")
    print(f"  EUC_2D:  {euc:.4f} (expected: ~141.42)")
    print(f"  ATT:     {att} (expected: 45)")
    print(f"  CEIL_2D: {ceil} (expected: 142)")
    
    # Verify approximate expected values
    if abs(euc - 141.42) > 1:
        print("  ❌ EUC_2D calculation error")
        return False
    
    print("\n✓ Distance calculations OK")
    return True


def verify_gap_calculation():
    """Test gap calculation with Nearest Neighbor heuristic."""
    print("\n" + "=" * 60)
    print("3. GAP CALCULATION (Simulation)")
    print("=" * 60)
    
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard_instances = json.load(f)
    
    # Find smallest instance (fastest to test)
    smallest = min(hard_instances, key=lambda x: x["n_cities"])
    print(f"\nTesting on: {smallest['name']} ({smallest['n_cities']} cities)")
    print(f"  Optimal: {smallest['optimal']}")
    print(f"  Distance type: {smallest.get('distance_type', 'EUC_2D')}")
    
    coords = np.array(smallest["coordinates"])
    distance_matrix = np.array(smallest["distances"])
    distance_type = smallest.get("distance_type", "EUC_2D")
    optimal = smallest["optimal"]
    n = len(coords)
    
    # Simple Nearest Neighbor construction
    route = [0]
    visited = {0}
    current = 0
    
    for _ in range(n - 1):
        # Find nearest unvisited
        best_next = None
        best_dist = float('inf')
        for j in range(n):
            if j not in visited and distance_matrix[current][j] < best_dist:
                best_dist = distance_matrix[current][j]
                best_next = j
        route.append(best_next)
        visited.add(best_next)
        current = best_next
    
    # Calculate tour cost
    cost = tour_cost(coords, route, distance_type)
    gap = (cost / optimal - 1) * 100
    
    print(f"\nNearest Neighbor result:")
    print(f"  Tour cost: {cost:.2f}")
    print(f"  Gap: {gap:.2f}%")
    
    if gap < 0:
        print(f"\n⚠️  Gap < 0 (better than optimal?) - check distance calculation!")
        # This could happen if using wrong distance type
        return False
    elif gap > 200:
        print(f"\n⚠️  Gap too large (> 200%) - something might be wrong")
        return False
    
    print(f"\n✓ Gap calculation OK (expected range: 10-50% for NN)")
    return True


def verify_all_instances_gap():
    """Calculate gap for all hard instances."""
    print("\n" + "=" * 60)
    print("4. ALL INSTANCES GAP CHECK")
    print("=" * 60)
    
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard_instances = json.load(f)
    
    print(f"\nRunning Nearest Neighbor on all {len(hard_instances)} hard instances...")
    
    gaps = []
    special_results = []
    
    for inst in hard_instances:
        coords = np.array(inst["coordinates"])
        distance_matrix = np.array(inst["distances"])
        distance_type = inst.get("distance_type", "EUC_2D")
        optimal = inst["optimal"]
        n = len(coords)
        
        # Nearest Neighbor
        route = [0]
        visited = {0}
        current = 0
        for _ in range(n - 1):
            best_next = None
            best_dist = float('inf')
            for j in range(n):
                if j not in visited and distance_matrix[current][j] < best_dist:
                    best_dist = distance_matrix[current][j]
                    best_next = j
            route.append(best_next)
            visited.add(best_next)
            current = best_next
        
        cost = tour_cost(coords, route, distance_type)
        gap = (cost / optimal - 1) * 100
        gaps.append(gap)
        
        base_name = inst["name"].split("_")[-1]
        if distance_type != "EUC_2D":
            special_results.append((base_name, distance_type, gap))
    
    avg_gap = np.mean(gaps)
    min_gap = np.min(gaps)
    max_gap = np.max(gaps)
    
    print(f"\nGap statistics:")
    print(f"  Average: {avg_gap:.2f}%")
    print(f"  Min: {min_gap:.2f}%")
    print(f"  Max: {max_gap:.2f}%")
    
    if special_results:
        print(f"\nSpecial distance type instances:")
        for name, dt, gap in special_results:
            print(f"  {name} ({dt}): {gap:.2f}%")
    
    # Sanity check
    if min_gap < -5:
        print(f"\n❌ Some gaps are negative - distance calculation mismatch!")
        return False
    
    print("\n✓ All instances evaluated successfully")
    return True


def main():
    print("=" * 60)
    print("TSP GAP EVALUATION - STANDALONE VERIFICATION")
    print("=" * 60)
    
    tests = [
        ("Data Integrity", verify_data),
        ("Distance Calculation", verify_distance_calc),
        ("Gap Calculation", verify_gap_calculation),
        ("All Instances Gap", verify_all_instances_gap),
    ]
    
    results = []
    for name, fn in tests:
        try:
            passed = fn()
            results.append((name, passed))
        except Exception as e:
            print(f"\n❌ {name} crashed: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "✓ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
