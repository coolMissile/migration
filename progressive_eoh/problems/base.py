#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Base class for progressive learning problems."""

import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..cfg import EC_N_POP, EVAL_BUDGET_PER_GEN
from ..curriculum import CurriculumScheduler


class ProgressiveProblem(ABC):
    """Base class for problems supporting curriculum learning.

    Supports separate control of training sampling and final evaluation:
        - training_mode: How to sample instances during evolution
        - eval_mode: Which instances to use for final evaluation

    Subclasses must implement:
        - _load_instances(): Load and categorize instances by difficulty
        - _evaluate_on_instances(): Run evaluation on given instances
        - prompts: Property returning the prompt configuration
    """

    def __init__(
        self,
        n_pop: int = EC_N_POP,
        curriculum_mode: str = "none",
        eval_budget: int = EVAL_BUDGET_PER_GEN,
        training_mode: str = "curriculum",
        eval_mode: str = "full",
    ):
        """Initialize progressive problem.

        Args:
            n_pop: Total evolution generations (for scheduler).
            curriculum_mode: "none" for baseline, or scheduler mode ("easy2hard", "linear").
            eval_budget: Number of instances to evaluate per generation.
            training_mode: "curriculum" (follow curriculum_mode) or "hard_only" (only hard instances).
            eval_mode: "full" (all instances) or "hard_only" (only hard instances) for final evaluation.
        """
        self.n_pop = n_pop
        self.curriculum_mode = curriculum_mode
        self.eval_budget = eval_budget
        self.training_mode = training_mode
        self.eval_mode = eval_mode
        self._current_generation = 0

        # Initialize curriculum scheduler (only used when training_mode="curriculum")
        if curriculum_mode == "none" or training_mode == "hard_only":
            self.curriculum = None
        else:
            self.curriculum = CurriculumScheduler(n_pop, mode=curriculum_mode)

        # Load instances (subclass implements this)
        self.instances_all: List[Any] = []
        self.instances_by_difficulty: Dict[str, List[Any]] = {
            "easy": [],
            "mid": [],
            "hard": [],
        }
        self._load_instances()

        # Print stats
        self._print_stats()

    def _print_stats(self) -> None:
        """Print instance statistics after loading."""
        stats = self.get_difficulty_stats()
        print(f"\nLoaded {stats['total']} instances:")
        print(f"  Easy: {stats['easy']}, Mid: {stats['mid']}, Hard: {stats['hard']}")
        print(f"Curriculum mode: {self.curriculum_mode}")
        print(f"Training mode: {self.training_mode}")
        if self.training_mode == "hard_only":
            print(f"*** TRAINING: HARD instances only ({stats['hard']} instances) ***")
        if self.eval_mode == "hard_only":
            print(f"*** FINAL EVAL: HARD instances only ({stats['hard']} instances) ***")
        print()

    @abstractmethod
    def _load_instances(self) -> None:
        """Load instances and populate instances_all and instances_by_difficulty."""
        pass

    @abstractmethod
    def _evaluate_on_instances(
        self,
        code_string: str,
        instances: List[Any],
    ) -> Optional[float]:
        """Evaluate code on given instances.

        Args:
            code_string: Generated algorithm code.
            instances: List of instances to evaluate on.

        Returns:
            Fitness value or None if evaluation failed.
        """
        pass

    @property
    @abstractmethod
    def prompts(self) -> Any:
        """Return prompt configuration for this problem."""
        pass

    def set_generation(self, pop_idx: int) -> None:
        """Set current generation index for curriculum scheduling.

        Args:
            pop_idx: Current generation (0-based).
        """
        self._current_generation = pop_idx

    def get_eval_instances(self) -> List[Any]:
        """Get instances for training/fitness evaluation based on training_mode.

        This is used during evolution to compute fitness.

        Returns:
            List of instances to use for evaluation.
        """
        if self.training_mode == "hard_only":
            # Hard-only training: always sample from hard instances
            hard_instances = self.instances_by_difficulty["hard"]
            if len(hard_instances) <= self.eval_budget:
                return hard_instances
            return random.sample(hard_instances, self.eval_budget)

        # Curriculum training mode
        if self.curriculum is None:
            # No curriculum (baseline): sample uniformly from all instances
            if len(self.instances_all) <= self.eval_budget:
                return self.instances_all
            return random.sample(self.instances_all, self.eval_budget)

        # Curriculum mode: sample by difficulty distribution
        return self.curriculum.sample_instances(
            self._current_generation,
            self.instances_by_difficulty,
            self.eval_budget,
        )

    def evaluate(self, code_string: str) -> Optional[float]:
        """Evaluate generated code on current instance set (for fitness).

        Args:
            code_string: Generated algorithm code.

        Returns:
            Fitness value or None if evaluation failed.
        """
        instances = self.get_eval_instances()
        return self._evaluate_on_instances(code_string, instances)

    def evaluate_full(self, code_string: str) -> Optional[float]:
        """Evaluate on full benchmark (for final comparison).

        Behavior depends on eval_mode:
            - "full": evaluate on all instances
            - "hard_only": evaluate on all hard instances

        Args:
            code_string: Generated algorithm code.

        Returns:
            Fitness value on benchmark.
        """
        if self.eval_mode == "hard_only":
            # Evaluate on all hard instances
            return self._evaluate_on_instances(
                code_string,
                self.instances_by_difficulty["hard"],
            )
        # Evaluate on all instances
        return self._evaluate_on_instances(code_string, self.instances_all)

    def get_difficulty_stats(self) -> Dict[str, int]:
        """Get instance counts by difficulty level."""
        return {
            "easy": len(self.instances_by_difficulty["easy"]),
            "mid": len(self.instances_by_difficulty["mid"]),
            "hard": len(self.instances_by_difficulty["hard"]),
            "total": len(self.instances_all),
        }
