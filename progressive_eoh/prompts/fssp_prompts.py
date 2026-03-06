#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt configuration for Flow Shop Scheduling Problem."""


class FSSPPrompts:
    """Prompts for FSSP perturbation heuristic generation.
    
    Compatible with original EoH prompt interface.
    """
    
    def __init__(self):
        self.prompt_task = (
            "I need help designing a novel function for Guided Local Search (GLS) "
            "perturbation in the Flow Shop Scheduling Problem (FSSP). The function "
            "should analyze the current job sequence and processing times to "
            "identify which jobs should be perturbed to escape local optima. "
            "The goal is to minimize the makespan (total completion time)."
        )
        self.prompt_func_name = "get_matrix_and_jobs"
        self.prompt_func_inputs = [
            "sequence",
            "tasks",
            "n_machines",
            "n_jobs",
        ]
        self.prompt_func_outputs = ["perturbed_tasks", "jobs_to_perturb"]
        self.prompt_inout_inf = (
            "'sequence' is the current job order as a list of job indices. "
            "'tasks' is a 2D numpy array where tasks[i][j] is the processing "
            "time of job i on machine j. "
            "'n_machines' is the number of machines (int). "
            "'n_jobs' is the number of jobs (int). "
            "Output 'perturbed_tasks' should be a modified tasks matrix. "
            "Output 'jobs_to_perturb' should be a list of job indices to focus "
            "local search on (length > 1)."
        )
        self.prompt_other_inf = (
            "The function should identify critical jobs that contribute most to "
            "the makespan and return them in jobs_to_perturb. The perturbed_tasks "
            "matrix can be modified to guide the search. Ensure jobs_to_perturb "
            "contains at least 2 job indices."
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



