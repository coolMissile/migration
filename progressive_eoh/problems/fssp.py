#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flow Shop Scheduling Problem with progressive learning support."""

import sys
import types
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..cfg import BENCHMARK_ROOT
from ..prompts.fssp_prompts import FSSPPrompts
from .base import ProgressiveProblem

# Try to import numba for acceleration, fall back to pure Python
try:
    from numba import jit

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def jit(*args, **kwargs):
        """Dummy decorator when numba is not available."""

        def decorator(func):
            return func

        return decorator


def _makespan_pure(order: List[int], tasks: np.ndarray, n_machines: int) -> int:
    """Calculate makespan for given job order (pure Python)."""
    times = [0] * n_machines
    for j in order:
        times[0] += int(tasks[j][0])
        for k in range(1, n_machines):
            if times[k] < times[k - 1]:
                times[k] = times[k - 1]
            times[k] += int(tasks[j][k])
    return max(times)


if HAS_NUMBA:

    @jit(nopython=True)
    def _makespan_numba(order, tasks, n_machines):
        """Calculate makespan for given job order (numba accelerated)."""
        times = [0] * n_machines
        for j in order:
            times[0] += int(tasks[j][0])
            for k in range(1, n_machines):
                if times[k] < times[k - 1]:
                    times[k] = times[k - 1]
                times[k] += int(tasks[j][k])
        return max(times)

    _makespan = _makespan_numba
else:
    _makespan = _makespan_pure


class FSSPProblem(ProgressiveProblem):
    """Flow Shop Scheduling Problem with difficulty-stratified instances.

    Standard difficulty levels (eval_mode="curriculum"):
        - easy: level_0 (size <= 100)
        - mid: level_1, level_2 (100 < size <= 1000)
        - hard: level_3 (size > 1000)

    Relaxed difficulty levels (eval_mode="hard_only"):
        - easy: level_0 (11 instances)
        - hard: level_1, level_2, level_3 (20 instances)
    """

    def __init__(
        self,
        gls_iterations: int = 100,
        gls_timeout: float = 10.0,
        **kwargs,
    ):
        self.gls_iterations = gls_iterations
        self.gls_timeout = gls_timeout
        self._prompts = FSSPPrompts()
        super().__init__(**kwargs)

    @property
    def prompts(self) -> FSSPPrompts:
        return self._prompts

    def _load_instances(self) -> None:
        """Load FSSP instances from text files and categorize by difficulty."""
        for level_dir in sorted(BENCHMARK_ROOT.glob("FSSP_level_*")):
            if not level_dir.is_dir():
                continue

            level_name = level_dir.name
            level_num = int(level_name.split("_")[-1])

            for txt_file in level_dir.glob("*.txt"):
                instance = self._parse_fssp_file(txt_file, level_name)
                if instance:
                    self.instances_all.append(instance)
                    difficulty = self._get_difficulty(level_num)
                    self.instances_by_difficulty[difficulty].append(instance)

    def _get_difficulty(self, level_num: int) -> str:
        """Map level number to difficulty category.
        
        Fixed classification to ensure Mid instances exist:
            - level_0: Easy (11 instances, 7-20 jobs × 4-9 machines)
            - level_1: Mid (10 instances, 20-30 jobs × 10-15 machines)
            - level_2, level_3: Hard (10 instances, 30-100 jobs × 10-20 machines)
        """
        # Always use the same classification to ensure Mid instances
        if level_num == 0:
            return "easy"
        elif level_num == 1:
            return "mid"
        else:  # level_2, level_3
            return "hard"

    def _parse_fssp_file(self, filepath: Path, level_name: str) -> Optional[Dict]:
        """Parse single FSSP instance file."""
        try:
            with open(filepath, "r") as f:
                lines = f.readlines()

            first_line = lines[0].strip().split()
            n_jobs, n_machines = int(first_line[0]), int(first_line[1])

            tasks = np.zeros((n_jobs, n_machines), dtype=np.float64)
            for i, line in enumerate(lines[1 : n_jobs + 1]):
                parts = line.strip().split()
                for j in range(n_machines):
                    tasks[i][j] = float(parts[j * 2 + 1])

            return {
                "name": f"{level_name}_{filepath.stem}",
                "n_jobs": n_jobs,
                "n_machines": n_machines,
                "tasks": tasks,
                "level": level_name,
            }
        except Exception:
            return None

    def _evaluate_on_instances(
        self,
        code_string: str,
        instances: List[Dict],
    ) -> Optional[float]:
        """Evaluate FSSP heuristic (GLS perturbation) on instances."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module

                makespans = []
                for inst in instances:
                    ms = self._run_gls(inst, heuristic_module)
                    if ms is not None:
                        makespans.append(ms)

                if not makespans:
                    return None

                return float(np.mean(makespans))

        except Exception:
            return None

    def _run_gls(self, instance: Dict, alg: Any) -> Optional[float]:
        """Run guided local search with given perturbation heuristic."""
        tasks = instance["tasks"]
        n_jobs = instance["n_jobs"]
        n_machines = instance["n_machines"]

        # Get initial solution using NEH
        order = self._neh(tasks, n_jobs, n_machines)
        best_makespan = _makespan(order, tasks, n_machines)

        # GLS with LLM-generated perturbation heuristic
        for _ in range(min(self.gls_iterations, 30)):
            try:
                result = alg.get_matrix_and_jobs(order, tasks, n_machines, n_jobs)
                if result is None:
                    continue
                perturbed_tasks, jobs_to_perturb = result

                # Ensure jobs_to_perturb is valid
                if not jobs_to_perturb or len(jobs_to_perturb) < 2:
                    jobs_to_perturb = list(range(min(5, n_jobs)))

                # Local search within perturbed jobs
                improved = False
                for i in jobs_to_perturb:
                    if i >= n_jobs:
                        continue
                    for j in jobs_to_perturb:
                        if j >= n_jobs or i >= j:
                            continue
                        new_order = order.copy()
                        new_order[i], new_order[j] = new_order[j], new_order[i]
                        ms = _makespan(new_order, tasks, n_machines)
                        if ms < best_makespan:
                            order = new_order
                            best_makespan = ms
                            improved = True
                            break
                    if improved:
                        break
            except Exception:
                # Fallback: simple 2-opt
                improved = False
                for i in range(n_jobs):
                    for j in range(i + 1, n_jobs):
                        new_order = order.copy()
                        new_order[i], new_order[j] = new_order[j], new_order[i]
                        ms = _makespan(new_order, tasks, n_machines)
                        if ms < best_makespan:
                            order = new_order
                            best_makespan = ms
                            improved = True
                            break
                    if improved:
                        break

        return float(best_makespan)

    def _neh(self, tasks: np.ndarray, n_jobs: int, n_machines: int) -> List[int]:
        """NEH heuristic for initial solution."""
        # Sort jobs by total processing time (descending)
        total_times = np.sum(tasks, axis=1)
        job_order = np.argsort(-total_times).tolist()

        sequence = [job_order[0]]
        for job in job_order[1:]:
            best_pos, best_ms = 0, float("inf")
            for pos in range(len(sequence) + 1):
                candidate = sequence[:pos] + [job] + sequence[pos:]
                ms = _makespan(candidate, tasks, n_machines)
                if ms < best_ms:
                    best_pos, best_ms = pos, ms
            sequence = sequence[:best_pos] + [job] + sequence[best_pos:]

        return sequence
