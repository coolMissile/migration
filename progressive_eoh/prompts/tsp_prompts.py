#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt configuration for TSP Constructive Heuristic."""


class TSPPrompts:
    """Prompts for TSP node selection heuristic generation.
    
    Compatible with original EoH prompt interface.
    """
    
    def __init__(self):
        self.prompt_task = (
            "I need help designing a novel heuristic function to select the next "
            "node to visit in a greedy construction for the Traveling Salesman "
            "Problem (TSP). The function should select from a set of unvisited "
            "neighbor nodes based on the current node, destination node, and "
            "distance matrix. The goal is to minimize the total tour length."
        )
        self.prompt_func_name = "select_next_node"
        self.prompt_func_inputs = [
            "current_node",
            "destination_node",
            "unvisited_nodes",
            "distance_matrix",
        ]
        self.prompt_func_outputs = ["next_node"]
        self.prompt_inout_inf = (
            "'current_node' is the index of the current city (int). "
            "'destination_node' is the index of the final destination (int). "
            "'unvisited_nodes' is a numpy array of indices of unvisited cities. "
            "'distance_matrix' is a 2D numpy array where distance_matrix[i][j] "
            "is the distance from city i to city j. "
            "The output 'next_node' should be a single integer index from "
            "unvisited_nodes."
        )
        self.prompt_other_inf = (
            "The function should return exactly one node index from the "
            "unvisited_nodes array. Consider using distance information and "
            "potentially other geometric features to make the selection. "
            "The heuristic should balance greedy shortest-distance selection "
            "with global tour quality considerations."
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



