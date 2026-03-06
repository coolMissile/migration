#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Problem definitions for progressive EoH."""

from .base import ProgressiveProblem
from .bpp import BPPProblem
from .tsp import TSPProblem
from .fssp import FSSPProblem
from .cvrp import CVRPProblem

__all__ = [
    "ProgressiveProblem",
    "BPPProblem",
    "TSPProblem",
    "FSSPProblem",
    "CVRPProblem",
]


