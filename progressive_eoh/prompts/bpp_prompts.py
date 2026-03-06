#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prompt configuration for Online Bin Packing Problem."""


class BPPPrompts:
    """Prompts for bin packing heuristic generation.
    
    Compatible with original EoH prompt interface.
    """
    
    def __init__(self):
        self.prompt_task = (
            "I need help designing a novel score function that scoring a set of "
            "bins to assign an item. In each step, the item will be assigned to "
            "the bin with the maximum score. If the rest capacity of a bin equals "
            "the maximum capacity, it will not be used. The final goal is to "
            "minimize the number of used bins."
        )
        self.prompt_func_name = "score"
        self.prompt_func_inputs = ["item", "bins"]
        self.prompt_func_outputs = ["scores"]
        self.prompt_inout_inf = (
            "CRITICAL DATA FORMAT:\n"
            "- 'item': int - the size of current item to place\n"
            "- 'bins': numpy array of REMAINING CAPACITIES (NOT a list of dicts!)\n"
            "  Example: bins = np.array([100, 80, 50, 30]) means 4 bins with remaining capacities\n"
            "  Access remaining capacity directly: bins[i] NOT bins[i]['capacity']\n"
            "- 'scores': numpy array - one score per bin, same length as 'bins'\n"
            "  Higher scores = better bins for assignment"
        )
        self.prompt_other_inf = (
            "Note that 'item' is of type int, while 'bins' and 'scores' are both "
            "Numpy arrays. The novel function should be sufficiently complex in "
            "order to achieve better performance. It is important to ensure "
            "self-consistency."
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


