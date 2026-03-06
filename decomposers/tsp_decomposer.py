#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task decomposer for Traveling Salesman Problem (TSP).

Decomposition strategy:
- Spatial clustering: Use K-means to partition cities into clusters
- Each cluster becomes a sub-TSP
- Maintains geographic locality for meaningful skill learning
"""

import random
from typing import Any, Dict, List, Tuple

import numpy as np

from .base import TaskDecomposer, SubProblem


class TSPDecomposer(TaskDecomposer):
    """Decomposer for Traveling Salesman Problem.
    
    TSP instance format:
    {
        "name": str,
        "coordinates": np.ndarray,  # (n, 2) city coordinates
        "distances": np.ndarray,    # (n, n) distance matrix
        "n_cities": int,
        "level": str,
    }
    """
    
    def __init__(self, scale_levels: List[int] = None):
        """Initialize TSP decomposer.
        
        Args:
            scale_levels: Target number of cities for each scale.
                         Default: [50, 100, 200] cities (hard instances: 202-1000).
        """
        if scale_levels is None:
            scale_levels = [50, 100, 200]  # Better coverage for hard instances
        super().__init__(scale_levels)
    
    def get_instance_scale(self, instance: Dict[str, Any]) -> int:
        """Get scale as number of cities."""
        return instance.get("n_cities", len(instance.get("coordinates", [])))
    
    def decompose(
        self,
        instance: Dict[str, Any],
        target_scale: int,
    ) -> List[SubProblem]:
        """Decompose TSP instance by spatial clustering.
        
        Strategy:
        1. Apply K-means clustering to city coordinates
        2. Each cluster becomes a sub-TSP
        3. Recompute distance matrix for each cluster
        """
        coordinates = np.array(instance["coordinates"])
        n_cities = len(coordinates)
        
        if n_cities <= target_scale:
            return [SubProblem(
                data=instance,
                scale=n_cities,
                parent_instance=instance,
                decomposition_info={"method": "no_decomposition"}
            )]
        
        # Number of clusters
        n_clusters = max(2, n_cities // target_scale)
        
        # Simple K-means clustering
        cluster_labels = self._kmeans_cluster(coordinates, n_clusters)
        
        sub_problems = []
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]
            
            if len(cluster_indices) < 5:  # Skip very small clusters
                continue
            
            cluster_coords = coordinates[cluster_indices]
            
            # Compute distance matrix for cluster
            cluster_distances = self._compute_distances(cluster_coords)
            
            sub_instance = {
                "name": f"{instance['name']}_cluster{cluster_id}",
                "coordinates": cluster_coords,
                "distances": cluster_distances,
                "n_cities": len(cluster_indices),
                "level": instance.get("level", "unknown"),
            }
            
            sub_problems.append(SubProblem(
                data=sub_instance,
                scale=len(cluster_indices),
                parent_instance=instance,
                decomposition_info={
                    "method": "spatial_clustering",
                    "cluster_id": cluster_id,
                    "n_clusters": n_clusters,
                    "original_indices": cluster_indices.tolist(),
                }
            ))
        
        return sub_problems
    
    def create_simplified_instance(
        self,
        instance: Dict[str, Any],
        target_scale: int,
    ) -> Dict[str, Any]:
        """Create a single simplified instance by sampling cities.
        
        Uses farthest-point sampling to maintain spatial coverage.
        """
        coordinates = np.array(instance["coordinates"])
        n_cities = len(coordinates)
        
        if n_cities <= target_scale:
            return instance
        
        # Farthest-point sampling for good spatial coverage
        selected_indices = self._farthest_point_sampling(coordinates, target_scale)
        selected_coords = coordinates[selected_indices]
        selected_distances = self._compute_distances(selected_coords)
        
        return {
            "name": f"{instance['name']}_simplified_{target_scale}",
            "coordinates": selected_coords,
            "distances": selected_distances,
            "n_cities": target_scale,
            "level": instance.get("level", "unknown"),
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
    
    def _farthest_point_sampling(
        self,
        points: np.ndarray,
        n_samples: int,
    ) -> List[int]:
        """Select points using farthest-point sampling."""
        n_points = len(points)
        selected = [random.randint(0, n_points - 1)]
        
        while len(selected) < n_samples:
            # Compute distance to nearest selected point for each unselected point
            min_distances = np.full(n_points, np.inf)
            for idx in selected:
                distances = np.linalg.norm(points - points[idx], axis=1)
                min_distances = np.minimum(min_distances, distances)
            
            # Mark selected points
            min_distances[selected] = -1
            
            # Select farthest point
            farthest = np.argmax(min_distances)
            selected.append(farthest)
        
        return selected
    
    def _compute_distances(self, coordinates: np.ndarray) -> np.ndarray:
        """Compute pairwise distance matrix."""
        n = len(coordinates)
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    distances[i, j] = np.linalg.norm(coordinates[i] - coordinates[j])
        return distances

