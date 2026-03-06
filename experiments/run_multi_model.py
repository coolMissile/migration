#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Model Experiment Runner

Run all 8 experiments (4 baseline + 4 progressive) with configurable LLM model.
Output to results/v6_{model_name}/
"""

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
PROBLEMS = ["bpp", "tsp", "fssp", "cvrp"]

# Experiment configuration (matches v5)
BASELINE_GENS = 15
PROGRESSIVE_PHASE1 = 5
PROGRESSIVE_PHASE2 = 5
PROGRESSIVE_PHASE3 = 15


def run_experiment(
    problem: str,
    experiment_type: str,  # "baseline" or "progressive"
    model: str,
    output_dir: Path,
    log_file: Path,
):
    """Run a single experiment and capture output."""
    print(f"\n{'='*60}")
    print(f"Running {problem.upper()} {experiment_type} with {model}")
    print(f"{'='*60}")
    
    # Set environment variable for model
    env = os.environ.copy()
    env["EOH_LLM_MODEL"] = model
    
    # Build command
    if experiment_type == "baseline":
        cmd = [
            sys.executable, "-m", "progressive_eoh.runner_primitive",
            "--problem", problem,
            "--n-pop", str(BASELINE_GENS),
            "--pop-size", "8",
            "--output-dir", str(output_dir / f"{problem}_baseline"),
        ]
    else:  # progressive
        cmd = [
            sys.executable, "-m", "progressive_eoh.runner_primitive_progressive",
            "--problem", problem,
            "--pop-size", "8",
            "--phase1-gens", str(PROGRESSIVE_PHASE1),
            "--phase2-gens", str(PROGRESSIVE_PHASE2),
            "--phase3-gens", str(PROGRESSIVE_PHASE3),
            "--output-dir", str(output_dir / f"{problem}_progressive"),
        ]
    
    print(f"Command: {' '.join(cmd)}")
    print(f"Log: {log_file}")
    
    # Run and capture output
    with open(log_file, 'w') as f:
        f.write(f"# {problem.upper()} {experiment_type}\n")
        f.write(f"# Model: {model}\n")
        f.write(f"# Started: {datetime.now().isoformat()}\n")
        f.write(f"# Command: {' '.join(cmd)}\n")
        f.write("=" * 60 + "\n\n")
        f.flush()
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=PROJECT_ROOT,
            env=env,
        )
        
        for line in process.stdout:
            print(line, end='')
            f.write(line)
            f.flush()
        
        process.wait()
        
        f.write(f"\n\n# Finished: {datetime.now().isoformat()}\n")
        f.write(f"# Exit code: {process.returncode}\n")
    
    return process.returncode == 0


def run_all_experiments(
    model: str, 
    output_base: str = None,
    problems: list = None,
    baseline_only: bool = False,
    progressive_only: bool = False,
):
    """Run experiments for a given model."""
    # Sanitize model name for directory
    model_safe = model.replace("/", "_").replace(":", "_")
    
    if output_base:
        output_dir = Path(output_base)
    else:
        output_dir = PROJECT_ROOT / "results" / f"v6_{model_safe}"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if problems is None:
        problems = PROBLEMS
    
    print(f"\n{'#'*60}")
    print(f"# Multi-Model Experiment Runner")
    print(f"# Model: {model}")
    print(f"# Output: {output_dir}")
    print(f"# Problems: {problems}")
    print(f"{'#'*60}")
    
    results = {}
    
    for problem in problems:
        # Baseline
        if not progressive_only:
            log_file = output_dir / f"{problem}_baseline.log"
            success = run_experiment(problem, "baseline", model, output_dir, log_file)
            results[f"{problem}_baseline"] = success
        
        # Progressive
        if not baseline_only:
            log_file = output_dir / f"{problem}_progressive.log"
            success = run_experiment(problem, "progressive", model, output_dir, log_file)
            results[f"{problem}_progressive"] = success
    
    # Summary
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    for name, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {name}: {status}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Multi-Model Experiment Runner")
    parser.add_argument(
        "--model", 
        required=True,
        help="LLM model name (e.g., gpt-3.5-turbo, deepseek-v3, qwen-max-2025-01-25)"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: results/v6_{model_name})"
    )
    parser.add_argument(
        "--problems",
        nargs="+",
        default=None,
        choices=PROBLEMS,
        help="Run only specific problems (default: all)"
    )
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run only baseline experiments"
    )
    parser.add_argument(
        "--progressive-only",
        action="store_true",
        help="Run only progressive experiments"
    )
    
    args = parser.parse_args()
    
    run_all_experiments(
        model=args.model,
        output_base=args.output_dir,
        problems=args.problems,
        baseline_only=args.baseline_only,
        progressive_only=args.progressive_only,
    )


if __name__ == "__main__":
    main()

