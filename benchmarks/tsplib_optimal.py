#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TSPLIB Optimal Solutions

Contains known optimal tour lengths for TSPLIB benchmark instances.
Source: http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
        http://elib.zib.de/pub/mp-testdata/tsp/tsplib/tsp/

Note: Some values are for EUC_2D distance type, which uses sqrt((x1-x2)^2 + (y1-y2)^2).
      Our implementation also uses Euclidean distance, so these should be comparable.
"""

# TSPLIB Optimal Tour Lengths
# Format: "instance_name": optimal_tour_length
TSPLIB_OPTIMAL = {
    # Level 0: <= 30 cities
    "burma14": 3323,
    "ulysses16": 6859,
    "ulysses22": 7013,
    
    # Level 1: 31-60 cities
    "att48": 10628,  # Note: ATT distance type (pseudo-Euclidean), actual Euclidean may differ
    "berlin52": 7542,
    "eil51": 426,
    
    # Level 2: 61-100 cities
    "eil76": 538,
    "gr96": 55209,
    "kroA100": 21282,
    "kroB100": 22141,
    "kroC100": 20749,
    "kroD100": 21294,
    "kroE100": 22068,
    "pr76": 108159,
    "rat99": 1211,
    "rd100": 7910,
    "st70": 675,
    
    # Level 3: 101-200 cities
    "bier127": 118282,
    "ch130": 6110,
    "ch150": 6528,
    "d198": 15780,
    "eil101": 629,
    "gr137": 69853,
    "kroA150": 26524,
    "kroA200": 29368,
    "kroB150": 26130,
    "kroB200": 29437,
    "lin105": 14379,
    "pr107": 44303,
    "pr124": 59030,
    "pr136": 96772,
    "pr144": 58537,
    "pr152": 73682,
    "rat195": 2323,
    "u159": 42080,
    
    # Level 4: 201-500 cities
    "a280": 2579,
    "d493": 35002,
    "fl417": 11861,
    "gil262": 2378,
    "gr202": 40160,
    "gr229": 134602,
    "gr431": 171414,
    "lin318": 42029,
    "linhp318": 41345,
    "pcb442": 50778,
    "pr226": 80369,
    "pr264": 49135,
    "pr299": 48191,
    "pr439": 107217,
    "rd400": 15281,
    "ts225": 126643,
    "tsp225": 3916,
    
    # Level 5: 501-1000 cities
    "ali535": 202339,
    "att532": 27686,  # ATT distance type
    "d657": 48912,
    "dsj1000": 18659688,  # CEIL_2D distance type
    "gr666": 294358,
    "p654": 34643,
    "rat575": 6773,
    "rat783": 8806,
    "u574": 36905,
    "u724": 41910,
}


def get_optimal(instance_name: str) -> int | None:
    """Get optimal tour length for a TSPLIB instance.
    
    Args:
        instance_name: Name of the instance (e.g., 'berlin52', 'kroA100')
        
    Returns:
        Optimal tour length if known, None otherwise
    """
    # Handle various naming conventions
    name = instance_name.lower()
    
    # Try direct match
    if name in TSPLIB_OPTIMAL:
        return TSPLIB_OPTIMAL[name]
    
    # Try case-insensitive match
    for key, value in TSPLIB_OPTIMAL.items():
        if key.lower() == name:
            return value
    
    return None


def calculate_gap(tour_length: float, optimal: int) -> float:
    """Calculate optimality gap as percentage.
    
    Args:
        tour_length: Obtained tour length
        optimal: Optimal tour length
        
    Returns:
        Gap percentage: (tour_length / optimal - 1) * 100
        E.g., a tour of 8000 with optimal 7542 gives gap = 6.07%
    """
    return (tour_length / optimal - 1) * 100


if __name__ == "__main__":
    # Print summary
    print("TSPLIB Optimal Solutions Summary")
    print("=" * 50)
    print(f"Total instances with known optimal: {len(TSPLIB_OPTIMAL)}")
    
    for level in range(6):
        level_instances = []
        for name in TSPLIB_OPTIMAL:
            # Rough level estimation based on city count in name
            import re
            match = re.search(r'\d+', name)
            if match:
                n = int(match.group())
                if level == 0 and n <= 30:
                    level_instances.append(name)
                elif level == 1 and 31 <= n <= 60:
                    level_instances.append(name)
                elif level == 2 and 61 <= n <= 100:
                    level_instances.append(name)
                elif level == 3 and 101 <= n <= 200:
                    level_instances.append(name)
                elif level == 4 and 201 <= n <= 500:
                    level_instances.append(name)
                elif level == 5 and n > 500:
                    level_instances.append(name)
        print(f"\nLevel {level}: {len(level_instances)} instances")
        for name in level_instances[:5]:
            print(f"  {name}: {TSPLIB_OPTIMAL[name]}")
        if len(level_instances) > 5:
            print(f"  ... and {len(level_instances) - 5} more")
