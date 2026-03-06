#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task decomposer for Capacitated Vehicle Routing Problem (CVRP).

Decomposition strategies:
1. Scale reduction: Partition customers into geographic regions
2. Constraint relaxation: Remove capacity constraints to create TSP-like sub-problems
"""

import random
from typing import Any, Dict, List, Optional

import numpy as np

from .base import TaskDecomposer, SubProblem


class CVRPDecomposer(TaskDecomposer):
    """Decomposer for Capacitated Vehicle Routing Problem.
    
    CVRP instance format:
    {
        "demands": np.ndarray,      # (n,) demand per node, depot=0
        "coordinates": np.ndarray,  # (n, 2) node coordinates
        "capacity": int,            # vehicle capacity
        "n_customers": int,         # number of customers (excluding depot)
    }
    """
    
    def __init__(self, scale_levels: List[int] = None):
        """Initialize CVRP decomposer.
        
        Args:
            scale_levels: Target number of customers for each scale.
                         Default: [20, 50, 100] customers.
        """
        if scale_levels is None:
            scale_levels = [20, 50, 100]
        super().__init__(scale_levels)
    
    def get_instance_scale(self, instance: Dict[str, Any]) -> int:
        """Get scale as number of customers (excluding depot)."""
        return instance.get("n_customers", len(instance.get("demands", [])) - 1)
    
    def decompose(
        self,
        instance: Dict[str, Any],
        target_scale: int,
        relax_capacity: bool = False,
    ) -> List[SubProblem]:
        """Decompose CVRP instance.
        
        Strategies:
        1. Geographic clustering: Partition customers by location
        2. Capacity relaxation: Create TSP-like sub-problems (optional)
        
        Args:
            instance: CVRP instance.
            target_scale: Target number of customers per sub-problem.
            relax_capacity: If True, create TSP-like problems without capacity.
        """
        coordinates = np.array(instance["coordinates"])
        demands = np.array(instance["demands"])
        capacity = instance["capacity"]
        
        # coordinates[0] is depot, customers are coordinates[1:]
        n_total = len(coordinates)
        n_customers = n_total - 1
        
        if n_customers <= target_scale:
            return [SubProblem(
                data=instance,
                scale=n_customers,
                parent_instance=instance,
                decomposition_info={"method": "no_decomposition"}
            )]
        
        # Cluster customers by location (excluding depot)
        customer_coords = coordinates[1:]
        n_clusters = max(2, n_customers // target_scale)
        
        cluster_labels = self._kmeans_cluster(customer_coords, n_clusters)
        
        sub_problems = []
        depot_coord = coordinates[0]
        depot_demand = demands[0]  # Should be 0
        
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) < 5:
                continue
            
            # Build sub-problem with depot + cluster customers
            # Customer indices are 0-based in cluster_indices, but 1-based in original
            original_customer_indices = cluster_indices + 1  # +1 because depot is at 0
            
            sub_coords = np.vstack([
                depot_coord.reshape(1, -1),
                customer_coords[cluster_indices]
            ])
            sub_demands = np.concatenate([
                [depot_demand],
                demands[original_customer_indices]
            ])
            
            sub_instance = {
                "name": f"{instance.get('name', 'cvrp')}_cluster{cluster_id}",
                "coordinates": sub_coords,
                "demands": sub_demands,
                "capacity": capacity if not relax_capacity else float('inf'),
                "n_customers": len(cluster_indices),
            }
            
            sub_problems.append(SubProblem(
                data=sub_instance,
                scale=len(cluster_indices),
                parent_instance=instance,
                decomposition_info={
                    "method": "geographic_clustering",
                    "cluster_id": cluster_id,
                    "n_clusters": n_clusters,
                    "capacity_relaxed": relax_capacity,
                    "original_indices": original_customer_indices.tolist(),
                }
            ))
        
        return sub_problems
    
    def create_simplified_instance(
        self,
        instance: Dict[str, Any],
        target_scale: int,
        relax_capacity: bool = False,
    ) -> Dict[str, Any]:
        """Create a single simplified instance.
        
        Uses angular sampling around depot for good spatial coverage.
        """
        coordinates = np.array(instance["coordinates"])
        demands = np.array(instance["demands"])
        capacity = instance["capacity"]
        
        n_customers = len(coordinates) - 1
        
        if n_customers <= target_scale:
            return instance
        
        depot = coordinates[0]
        customer_coords = coordinates[1:]
        customer_demands = demands[1:]
        
        # Angular sampling: sort customers by angle from depot, then sample evenly
        angles = np.arctan2(
            customer_coords[:, 1] - depot[1],
            customer_coords[:, 0] - depot[0]
        )
        sorted_indices = np.argsort(angles)
        
        # Sample evenly by angle
        stride = n_customers / target_scale
        selected = []
        for i in range(target_scale):
            idx = int(i * stride) % n_customers
            selected.append(sorted_indices[idx])
        
        selected = sorted(set(selected))
        
        # Pad if needed
        while len(selected) < target_scale:
            remaining = [j for j in range(n_customers) if j not in selected]
            if remaining:
                selected.append(random.choice(remaining))
            else:
                break
        
        selected = sorted(selected)[:target_scale]
        
        sub_coords = np.vstack([
            depot.reshape(1, -1),
            customer_coords[selected]
        ])
        sub_demands = np.concatenate([
            [demands[0]],
            customer_demands[selected]
        ])
        
        return {
            "name": f"{instance.get('name', 'cvrp')}_simplified_{target_scale}",
            "coordinates": sub_coords,
            "demands": sub_demands,
            "capacity": capacity if not relax_capacity else float('inf'),
            "n_customers": len(selected),
        }
    
    def create_tsp_from_cvrp(self, instance: Dict[str, Any]) -> Dict[str, Any]:
        """Convert CVRP to TSP by removing capacity constraint.
        
        This is useful for learning distance-based skills that transfer to CVRP.
        """
        coordinates = np.array(instance["coordinates"])
        n = len(coordinates)
        
        # Compute distance matrix
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i, j] = np.linalg.norm(coordinates[i] - coordinates[j])
        
        return {
            "name": f"{instance.get('name', 'cvrp')}_as_tsp",
            "coordinates": coordinates,
            "distances": distances,
            "n_cities": n,
            "level": "derived",
        }
    
    def _kmeans_cluster(
        self,
        points: np.ndarray,
        n_clusters: int,
        max_iter: int = 100,
    ) -> np.ndarray:
        """Simple K-means clustering."""
        n_points = len(points)
        
        # Initialize centroids randomly
        centroid_indices = random.sample(range(n_points), min(n_clusters, n_points))
        centroids = points[centroid_indices].copy()
        
        labels = np.zeros(n_points, dtype=int)
        
        for _ in range(max_iter):
            # Assign points to nearest centroid
            new_labels = np.zeros(n_points, dtype=int)
            for i, point in enumerate(points):
                distances = np.linalg.norm(centroids - point, axis=1)
                new_labels[i] = np.argmin(distances)
            
            # Check convergence
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            
            # Update centroids
            for k in range(n_clusters):
                cluster_points = points[labels == k]
                if len(cluster_points) > 0:
                    centroids[k] = cluster_points.mean(axis=0)
        
        return labels

