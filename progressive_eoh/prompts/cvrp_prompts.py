#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt configuration for Capacitated Vehicle Routing Problem (CVRP)."""


class CVRPPrompts:
    """Prompts for CVRP heuristic generation.
    
    Based on the ACO-based evaluation from cvrp_transfer_package.
    The LLM generates a heuristic matrix that guides ACO solution construction.
    """
    
    def __init__(self):
        self.prompt_task = (
            "I need help designing a heuristic function for the Capacitated Vehicle "
            "Routing Problem (CVRP) solved via Ant Colony Optimization (ACO). "
            "CVRP requires finding the shortest set of routes that visit all customers "
            "and return to the depot, subject to vehicle capacity constraints. "
            "The heuristic function provides prior indicators of how promising it is "
            "to include each edge in a solution, guiding the ACO construction process. "
            "The goal is to minimize the total route length."
        )
        self.prompt_func_name = "heuristics"
        self.prompt_func_inputs = ["distance_matrix", "coordinates", "demands", "capacity"]
        self.prompt_func_outputs = ["heuristic_matrix"]
        self.prompt_inout_inf = (
            "'distance_matrix' is a numpy array of shape (n, n) containing pairwise "
            "distances between all nodes. 'coordinates' is a numpy array of shape "
            "(n, 2) with Euclidean coordinates of all nodes. 'demands' is a numpy "
            "array of shape (n,) with the demand of each node (depot demand = 0). "
            "'capacity' is an integer representing the vehicle capacity. "
            "The output 'heuristic_matrix' should be a numpy array of shape (n, n) "
            "where higher values indicate more promising edges for the ACO solver. "
            "The depot node is indexed by 0."
        )
        self.prompt_other_inf = (
            "Note that all inputs are numpy arrays or integers. The heuristic should "
            "consider: distance (shorter is better), demand patterns (efficient "
            "capacity utilization), and geographic structure (clustered customers). "
            "A simple baseline is 1/distance, but more sophisticated heuristics "
            "can significantly improve performance. The function should be robust "
            "and handle edge cases properly."
        )
    
    def get_task(self) -> str:
        return self.prompt_task
    
    def get_func_name(self) -> str:
        return self.prompt_func_name
    
    def get_func_inputs(self) -> list:
        return self.prompt_func_inputs
    
    def get_func_outputs(self) -> list:
        return self.prompt_func_outputs
    
    def get_inout_inf(self) -> str:
        return self.prompt_inout_inf
    
    def get_other_inf(self) -> str:
        return self.prompt_other_inf


