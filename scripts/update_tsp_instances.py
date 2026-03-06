#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Update existing fixed TSP instances with optimal solutions and distance types.

This script adds:
- `optimal`: TSPLIB optimal tour length for Hard instances
- `distance_type`: "EUC_2D", "ATT", or "CEIL_2D"
- `parent`: Parent Hard instance name (for Easy/Mid only)

Run: python scripts/update_tsp_instances.py
"""

import json
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.tsplib_optimal import TSPLIB_OPTIMAL, get_optimal

# Distance type mapping for special instances
# Based on TSPLIB EDGE_WEIGHT_TYPE
DISTANCE_TYPES = {
    # ATT: pseudo-Euclidean
    "att532": "ATT",
    "att48": "ATT",
    # CEIL_2D: ceiling of Euclidean
    "dsj1000": "CEIL_2D",
    # GEO: geographic distance (latitude/longitude)
    "gr202": "GEO",
    "gr229": "GEO",
    "gr666": "GEO",
    "ali535": "GEO",
    # All others default to EUC_2D
}


FIXED_INSTANCES_DIR = PROJECT_ROOT / "fixed_instances" / "tsp"


def get_base_name(instance_name: str) -> str:
    """Extract base TSPLIB name from instance name.
    
    Examples:
        TSP_level_5_p654 -> p654
        TSP_level_5_p654_easy_0 -> p654
    """
    parts = instance_name.split("_")
    # Hard: TSP_level_X_name -> name is parts[3]
    # Easy/Mid: TSP_level_X_name_easy_0 -> name is parts[3]
    if len(parts) >= 4:
        return parts[3]
    return instance_name


def get_parent_name(instance_name: str) -> str:
    """Get parent Hard instance name from Easy/Mid instance.
    
    Example: TSP_level_5_p654_easy_0 -> TSP_level_5_p654
    """
    parts = instance_name.rsplit("_", 2)
    if len(parts) >= 3 and parts[1] in ("easy", "mid"):
        return parts[0]
    return None


def update_hard_instances():
    """Update Hard instances with optimal and distance_type."""
    path = FIXED_INSTANCES_DIR / "hard.json"
    with open(path) as f:
        instances = json.load(f)
    
    updated = 0
    for inst in instances:
        base_name = get_base_name(inst["name"])
        
        # Add optimal solution
        optimal = get_optimal(base_name)
        if optimal:
            inst["optimal"] = optimal
            updated += 1
        else:
            print(f"WARNING: No optimal found for {inst['name']} (base: {base_name})")
        
        # Add distance type
        inst["distance_type"] = DISTANCE_TYPES.get(base_name, "EUC_2D")
    
    # Save back
    with open(path, "w") as f:
        json.dump(instances, f)
    
    print(f"Updated {updated}/{len(instances)} Hard instances")
    return instances


def update_decomposed_instances(difficulty: str, hard_instances: list):
    """Update Easy/Mid instances with parent reference and distance_type."""
    path = FIXED_INSTANCES_DIR / f"{difficulty}.json"
    with open(path) as f:
        instances = json.load(f)
    
    # Build lookup for hard instances
    hard_lookup = {inst["name"]: inst for inst in hard_instances}
    
    for inst in instances:
        parent_name = get_parent_name(inst["name"])
        if parent_name:
            inst["parent"] = parent_name
            
            # Inherit distance_type from parent
            if parent_name in hard_lookup:
                inst["distance_type"] = hard_lookup[parent_name].get("distance_type", "EUC_2D")
            else:
                inst["distance_type"] = "EUC_2D"
        else:
            print(f"WARNING: Could not determine parent for {inst['name']}")
    
    with open(path, "w") as f:
        json.dump(instances, f)
    
    print(f"Updated {len(instances)} {difficulty.capitalize()} instances")


def verify_updates():
    """Verify the updates were applied correctly."""
    print("\n=== Verification ===")
    
    # Check Hard instances
    with open(FIXED_INSTANCES_DIR / "hard.json") as f:
        hard = json.load(f)
    
    print(f"\nHard instances ({len(hard)}):")
    special_count = 0
    for inst in hard[:5]:
        opt = inst.get("optimal", "MISSING")
        dt = inst.get("distance_type", "MISSING")
        print(f"  {inst['name']}: optimal={opt}, type={dt}")
        if dt != "EUC_2D":
            special_count += 1
    print(f"  ... (showing 5/{len(hard)})")
    
    # Count special distance types
    for inst in hard:
        if inst.get("distance_type") != "EUC_2D":
            special_count += 1
    print(f"\nSpecial distance types: {special_count} (ATT/CEIL_2D)")
    
    # Check Easy/Mid
    for diff in ["easy", "mid"]:
        with open(FIXED_INSTANCES_DIR / f"{diff}.json") as f:
            data = json.load(f)
        sample = data[0]
        print(f"\n{diff.capitalize()} sample: {sample['name']}")
        print(f"  parent={sample.get('parent', 'MISSING')}, type={sample.get('distance_type', 'MISSING')}")


def main():
    print("=" * 50)
    print("Updating TSP Fixed Instances")
    print("=" * 50)
    
    # Update Hard first (we need optimal values)
    hard_instances = update_hard_instances()
    
    # Update Easy and Mid with parent references
    update_decomposed_instances("easy", hard_instances)
    update_decomposed_instances("mid", hard_instances)
    
    # Verify
    verify_updates()
    
    print("\n✓ Done!")


if __name__ == "__main__":
    main()
