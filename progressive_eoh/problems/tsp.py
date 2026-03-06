#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TSP Constructive Heuristic Problem with progressive learning support."""

import pickle
import sys
import types
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from ..cfg import BENCHMARK_ROOT
from ..prompts.tsp_prompts import TSPPrompts
from .base import ProgressiveProblem


class TSPProblem(ProgressiveProblem):
    """TSP constructive heuristic problem with difficulty-stratified instances.

    Difficulty levels based on city count:
        - easy: level_0, level_1, level_2 (17 instances, <=100 cities)
        - mid: level_3 (18 instances, 101-200 cities)
        - hard: level_4, level_5 (27 instances, >200 cities)

    Both eval_mode="curriculum" and eval_mode="hard_only" use the same
    difficulty classification, but hard_only evaluates only on hard instances.
    """

    def __init__(self, neighbor_size: int = 50, **kwargs):
        self.neighbor_size = neighbor_size
        self._prompts = TSPPrompts()
        super().__init__(**kwargs)

    @property
    def prompts(self) -> TSPPrompts:
        return self._prompts

    def _load_instances(self) -> None:
        """Load TSP instances from pickle files and categorize by difficulty."""
        tsp_root = BENCHMARK_ROOT / "TSP"

        for level_dir in sorted(tsp_root.iterdir()):
            if not level_dir.is_dir():
                continue

            level_name = level_dir.name  # e.g., "TSP_level_0"
            level_num = int(level_name.split("_")[-1])

            for pkl_file in level_dir.glob("*.pkl"):
                with open(pkl_file, "rb") as f:
                    coordinates, distances = pickle.load(f)
                instance = {
                    "name": f"{level_name}_{pkl_file.stem}",
                    "coordinates": coordinates,
                    "distances": distances,
                    "n_cities": len(coordinates),
                    "level": level_name,
                }
                self.instances_all.append(instance)

                # Categorize by difficulty
                difficulty = self._get_difficulty(level_num)
                self.instances_by_difficulty[difficulty].append(instance)

    def _get_difficulty(self, level_num: int) -> str:
        """Map level number to difficulty category.

        Adjusted for balanced distribution:
            - easy: level_0, level_1, level_2 (17 instances, <=100 cities)
            - mid: level_3 (18 instances, 101-200 cities)
            - hard: level_4, level_5 (27 instances, >200 cities)
        """
        if level_num <= 2:
            return "easy"
        elif level_num == 3:
            return "mid"
        else:
            return "hard"

    def _evaluate_on_instances(
        self,
        code_string: str,
        instances: List[Dict],
    ) -> Optional[float]:
        """Evaluate TSP heuristic on instances."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module

                distances = []
                for inst in instances:
                    tour_dist = self._run_greedy_tsp(inst, heuristic_module)
                    if tour_dist is not None:
                        distances.append(tour_dist)

                if not distances:
                    return None

                return float(np.mean(distances))

        except Exception:
            return None

    def _run_greedy_tsp(self, instance: Dict, alg: Any) -> Optional[float]:
        """Run greedy TSP construction with given heuristic."""
        coordinates = instance["coordinates"]
        distance_matrix = instance["distances"]
        n_cities = instance["n_cities"]

        neighbor_matrix = self._generate_neighborhood_matrix(coordinates)

        current_node = 0
        destination_node = 0
        route = np.zeros(n_cities, dtype=np.int32)

        for i in range(1, n_cities - 1):
            near_nodes = neighbor_matrix[current_node][1:]
            mask = ~np.isin(near_nodes, route[:i])
            unvisited = near_nodes[mask]

            unvisited_size = min(self.neighbor_size, len(unvisited))
            unvisited = unvisited[:unvisited_size]

            if len(unvisited) == 0:
                return None

            next_node = alg.select_next_node(
                current_node, destination_node, unvisited, distance_matrix
            )

            if next_node in route[:i]:
                return None

            current_node = next_node
            route[i] = current_node

        # Find last unvisited node
        mask = ~np.isin(np.arange(n_cities), route[: n_cities - 1])
        last_node = np.arange(n_cities)[mask][0]
        route[n_cities - 1] = last_node

        distance_type = instance.get("distance_type", "EUC_2D")
        return self._tour_cost(coordinates, route, distance_type)

    def _generate_neighborhood_matrix(self, coords: np.ndarray) -> np.ndarray:
        """Generate neighborhood matrix sorted by distance."""
        distances = np.linalg.norm(coords[:, np.newaxis] - coords, axis=2)
        return np.argsort(distances, axis=1)

    def _att_distance(self, c1: np.ndarray, c2: np.ndarray) -> float:
        """ATT pseudo-Euclidean distance (TSPLIB type).
        
        Used by att48, att532, etc.
        """
        dx, dy = c1[0] - c2[0], c1[1] - c2[1]
        r = np.sqrt((dx * dx + dy * dy) / 10.0)
        t = int(r + 0.5)
        return t + 1 if t < r else t

    def _ceil_distance(self, c1: np.ndarray, c2: np.ndarray) -> float:
        """CEIL_2D distance (TSPLIB type).
        
        Used by dsj1000, etc.
        """
        return int(np.ceil(np.linalg.norm(c1 - c2)))

    def _geo_distance(self, c1: np.ndarray, c2: np.ndarray) -> float:
        """GEO geographic distance (TSPLIB type).
        
        Used by gr202, gr229, gr666, ali535.
        Coordinates are in degrees (latitude, longitude format).
        
        Formula from TSPLIB documentation:
        - Convert degrees to radians using PI * (deg + 5.0 * min / 3.0) / 180.0
        - Use spherical distance formula with Earth radius RRR = 6378.388 km
        """
        PI = 3.141592
        RRR = 6378.388
        
        # Convert to radians (TSPLIB format: XX.YY where XX is degrees, YY is minutes)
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

    def _tour_cost(self, coords: np.ndarray, route: np.ndarray, distance_type: str = "EUC_2D") -> float:
        """Calculate total tour distance with specified distance type.
        
        Args:
            coords: City coordinates
            route: Tour route as array of city indices
            distance_type: "EUC_2D", "ATT", "CEIL_2D", or "GEO"
        """
        n = len(route)
        cost = 0.0
        
        for i in range(n):
            c1 = coords[int(route[i])]
            c2 = coords[int(route[(i + 1) % n])]
            
            if distance_type == "ATT":
                cost += self._att_distance(c1, c2)
            elif distance_type == "CEIL_2D":
                cost += self._ceil_distance(c1, c2)
            elif distance_type == "GEO":
                cost += self._geo_distance(c1, c2)
            else:  # EUC_2D (default)
                cost += np.linalg.norm(c1 - c2)
        
        return cost


    def calculate_gap(self, tour_cost: float, optimal: float) -> float:
        """Calculate optimality gap as percentage.
        
        Gap = (tour_cost / optimal - 1) * 100
        E.g., a tour of 8000 with optimal 7542 gives gap = 6.07%
        """
        if optimal <= 0:
            return float('inf')
        return (tour_cost / optimal - 1) * 100
