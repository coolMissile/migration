#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check status of running multi-model experiments."""

import re
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MODELS = ["gpt-3.5-turbo", "deepseek-v3", "qwen-max-2025-01-25"]
PROBLEMS = ["bpp", "tsp", "fssp", "cvrp"]


def count_generations(log_path: Path) -> int:
    """Count completed generations in a log file."""
    if not log_path.exists():
        return 0
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    matches = re.findall(r'Gen (\d+)', content)
    return max(map(int, matches)) if matches else 0


def check_status():
    """Check status of all experiments."""
    print("=" * 70)
    print("MULTI-MODEL EXPERIMENT STATUS")
    print("=" * 70)
    
    for model in MODELS:
        model_safe = model.replace("/", "_").replace(":", "_")
        results_dir = PROJECT_ROOT / "results" / f"v6_{model_safe}"
        
        print(f"\n{model}")
        print("-" * 40)
        
        if not results_dir.exists():
            print("  Not started")
            continue
        
        for problem in PROBLEMS:
            baseline_log = results_dir / f"{problem}_baseline.log"
            prog_log = results_dir / f"{problem}_progressive.log"
            
            baseline_gens = count_generations(baseline_log)
            prog_gens = count_generations(prog_log)
            
            baseline_status = f"{baseline_gens}/15" if baseline_gens > 0 else "Not started"
            prog_status = f"{prog_gens}/25" if prog_gens > 0 else "Not started"
            
            # Check if finished
            if baseline_log.exists():
                with open(baseline_log, 'r') as f:
                    content = f.read()
                if "Exit code: 0" in content or "FINAL" in content:
                    baseline_status = "Done"
            
            if prog_log.exists():
                with open(prog_log, 'r') as f:
                    content = f.read()
                if "Exit code: 0" in content or "FINAL" in content:
                    prog_status = "Done"
            
            print(f"  {problem.upper()}: Baseline {baseline_status}, Progressive {prog_status}")
    
    # Check running processes
    print("\n" + "=" * 70)
    print("RUNNING PROCESSES")
    print("=" * 70)
    result = subprocess.run(
        ["pgrep", "-af", "runner_primitive"],
        capture_output=True, text=True
    )
    if result.stdout:
        for line in result.stdout.strip().split("\n")[:10]:
            print(f"  {line[-80:]}")
    else:
        print("  No experiments currently running")


if __name__ == "__main__":
    check_status()

