#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Result Tables for Multi-Model Experiments

Extract final fitness values and calculate gap% relative to baseline.
Output markdown tables and CSV.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def extract_final_fitness(log_path: Path) -> Optional[float]:
    """Extract final fitness from experiment log."""
    if not log_path.exists():
        return None
    
    with open(log_path, 'r') as f:
        content = f.read()
    
    # Look for "Final fitness:" line
    match = re.search(r'Final fitness:\s*([\d.]+)', content)
    if match:
        return float(match.group(1))
    
    # Fallback: look for last "best_comb" value
    matches = re.findall(r'best_comb.*?:\s*([\d.]+)', content)
    if matches:
        return float(matches[-1])
    
    return None


def extract_best_fitness_per_gen(log_path: Path) -> List[Optional[float]]:
    """Extract per-generation best fitness from log."""
    fitness_per_gen = {}
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    current_gen = None
    for line in lines:
        if 'Gen ' in line and '---' in line:
            match = re.search(r'Gen (\d+)', line)
            if match:
                current_gen = int(match.group(1))
                continue
        
        if current_gen is not None:
            if line.strip().startswith('[') and ']' in line:
                if 'inf' in line.lower():
                    continue
                
                match = re.search(r'([\d.]+)\s*$', line.strip())
                if match:
                    try:
                        fitness = float(match.group(1))
                        if current_gen not in fitness_per_gen or fitness < fitness_per_gen[current_gen]:
                            fitness_per_gen[current_gen] = fitness
                    except:
                        continue
    
    if not fitness_per_gen:
        return []
    
    max_gen = max(fitness_per_gen.keys())
    return [fitness_per_gen.get(g) for g in range(1, max_gen + 1)]


def collect_results(results_dir: Path) -> Dict:
    """Collect all results from a results directory."""
    problems = ['bpp', 'tsp', 'fssp', 'cvrp']
    results = {}
    
    for problem in problems:
        results[problem] = {
            'baseline': {
                'final': extract_final_fitness(results_dir / f"{problem}_baseline.log"),
                'per_gen': extract_best_fitness_per_gen(results_dir / f"{problem}_baseline.log"),
            },
            'progressive': {
                'final': extract_final_fitness(results_dir / f"{problem}_progressive.log"),
                'per_gen': extract_best_fitness_per_gen(results_dir / f"{problem}_progressive.log"),
            }
        }
    
    return results


def generate_markdown_table(results: Dict, model_name: str) -> str:
    """Generate markdown table from results."""
    lines = [
        f"# {model_name} Results",
        "",
        "| Problem | Baseline | Progressive | Improvement |",
        "|---------|----------|-------------|-------------|",
    ]
    
    for problem in ['bpp', 'tsp', 'fssp', 'cvrp']:
        baseline = results[problem]['baseline']['final']
        progressive = results[problem]['progressive']['final']
        
        baseline_str = f"{baseline:,.2f}" if baseline else "N/A"
        progressive_str = f"{progressive:,.2f}" if progressive else "N/A"
        
        if baseline and progressive:
            improvement = (baseline - progressive) / baseline * 100
            sign = "+" if improvement > 0 else ""
            improvement_str = f"{sign}{improvement:.1f}%"
        else:
            improvement_str = "N/A"
        
        lines.append(f"| {problem.upper()} | {baseline_str} | {progressive_str} | {improvement_str} |")
    
    return "\n".join(lines)


def generate_csv(results: Dict, model_name: str) -> str:
    """Generate CSV from results."""
    lines = ["problem,method,final_fitness,model"]
    
    for problem in ['bpp', 'tsp', 'fssp', 'cvrp']:
        baseline = results[problem]['baseline']['final']
        progressive = results[problem]['progressive']['final']
        
        baseline_str = f"{baseline:.6f}" if baseline else ""
        progressive_str = f"{progressive:.6f}" if progressive else ""
        
        lines.append(f"{problem},baseline,{baseline_str},{model_name}")
        lines.append(f"{problem},progressive,{progressive_str},{model_name}")
    
    return "\n".join(lines)


def generate_tables(results_dir: str, model_name: str = None):
    """Generate tables for a results directory."""
    results_path = Path(results_dir)
    
    if not model_name:
        # Try to extract model name from directory
        model_name = results_path.name.replace("v6_", "")
    
    results = collect_results(results_path)
    
    # Generate markdown
    md_content = generate_markdown_table(results, model_name)
    md_path = results_path / "summary.md"
    with open(md_path, 'w') as f:
        f.write(md_content)
    print(f"Markdown saved to: {md_path}")
    
    # Generate CSV
    csv_content = generate_csv(results, model_name)
    csv_path = results_path / "summary.csv"
    with open(csv_path, 'w') as f:
        f.write(csv_content)
    print(f"CSV saved to: {csv_path}")
    
    # Print summary
    print(f"\n{md_content}")
    
    return results


def generate_cross_model_table(model_dirs: List[str]):
    """Generate cross-model comparison table."""
    all_results = {}
    
    for model_dir in model_dirs:
        model_path = Path(model_dir)
        model_name = model_path.name.replace("v6_", "")
        all_results[model_name] = collect_results(model_path)
    
    models = list(all_results.keys())
    
    # Generate markdown table
    header = "| Problem | Method | " + " | ".join(models) + " |"
    separator = "|---------|--------|" + "|".join(["----------"] * len(models)) + "|"
    
    lines = [
        "# Cross-Model Comparison",
        "",
        header,
        separator,
    ]
    
    for problem in ['bpp', 'tsp', 'fssp', 'cvrp']:
        for method in ['baseline', 'progressive']:
            row = f"| {problem.upper()} | {method.capitalize()} |"
            for model in models:
                fitness = all_results[model][problem][method]['final']
                row += f" {fitness:,.2f} |" if fitness else " N/A |"
            lines.append(row)
    
    print("\n".join(lines))
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Generate Result Tables")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing experiment results"
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Model name for table headers"
    )
    
    args = parser.parse_args()
    generate_tables(args.results_dir, args.model_name)


if __name__ == "__main__":
    main()

