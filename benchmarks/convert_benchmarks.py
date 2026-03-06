#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark converter for EoH framework.

Converts TSP, FSSP, and BPP benchmarks to EoH-compatible formats with difficulty levels.
"""

import os
import re
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np

# Difficulty thresholds
BPP_DIFFICULTY_THRESHOLDS = [100, 200, 500, 1000]
FSSP_DIFFICULTY_THRESHOLDS = [100, 300, 1000]
TSP_DIFFICULTY_THRESHOLDS = [30, 60, 100, 200, 500]
TSP_MAX_DIMENSION = 1000  # Skip instances larger than this to avoid memory issues

BENCHMARK_ROOT = Path(__file__).parent
OUTPUT_DIR = BENCHMARK_ROOT / "eoh_format"


class BPPConverter:
    """Converts OR-Library BPP format to EoH dictionary format."""

    def __init__(self, bpp_dir: Path):
        self.bpp_dir = bpp_dir
        self.instances: Dict[str, Dict] = {}

    def parse_binpack_file(self, filepath: Path) -> List[Dict[str, Any]]:
        """Parse OR-Library binpack file format."""
        instances = []
        with open(filepath, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]

        idx = 0
        num_instances = int(lines[idx])
        idx += 1

        for _ in range(num_instances):
            name = lines[idx].strip()
            idx += 1
            parts = lines[idx].split()
            capacity, num_items = int(parts[0]), int(parts[1])
            idx += 1

            items = []
            for _ in range(num_items):
                items.append(int(lines[idx]))
                idx += 1

            instances.append({
                'name': name,
                'capacity': capacity,
                'num_items': num_items,
                'items': items
            })
        return instances

    def _get_difficulty_level(self, num_items: int) -> int:
        """Determine difficulty level based on item count."""
        for i, threshold in enumerate(BPP_DIFFICULTY_THRESHOLDS):
            if num_items <= threshold:
                return i
        return len(BPP_DIFFICULTY_THRESHOLDS)

    def convert(self) -> Dict[str, Dict]:
        """Convert all BPP files to EoH format with difficulty levels."""
        all_instances = []
        for txt_file in self.bpp_dir.glob("*.txt"):
            all_instances.extend(self.parse_binpack_file(txt_file))

        datasets: Dict[str, Dict] = {}
        for inst in all_instances:
            level = self._get_difficulty_level(inst['num_items'])
            level_key = f"BPP_level_{level}"

            if level_key not in datasets:
                datasets[level_key] = {}

            test_idx = len(datasets[level_key])
            datasets[level_key][f"test_{test_idx}"] = {
                'capacity': inst['capacity'],
                'num_items': inst['num_items'],
                'items': inst['items']
            }

        return datasets


class FSSPConverter:
    """Converts OR-Library flowshop format to EoH text file format."""

    def __init__(self, fssp_dir: Path):
        self.fssp_dir = fssp_dir

    def parse_flowshop_file(self, filepath: Path) -> List[Dict[str, Any]]:
        """Parse OR-Library flowshop file format."""
        instances = []
        with open(filepath, 'r') as f:
            content = f.read()

        pattern = r'instance\s+(\w+)\s*\n\s*\+{10,}\s*\n\s*[^\n]*\n\s*(\d+)\s+(\d+)\s*\n((?:\s*\d+\s+\d+.*\n?)+)'
        matches = re.findall(pattern, content, re.MULTILINE)

        for match in matches:
            name, n_jobs, n_machines = match[0], int(match[1]), int(match[2])
            job_lines = match[3].strip().split('\n')

            tasks = []
            for line in job_lines:
                parts = list(map(int, line.split()))
                times = [parts[i * 2 + 1] for i in range(n_machines)]
                tasks.append(times)

            if len(tasks) == n_jobs:
                instances.append({
                    'name': name,
                    'n_jobs': n_jobs,
                    'n_machines': n_machines,
                    'tasks': tasks
                })
        return instances

    def _get_difficulty_level(self, n_jobs: int, n_machines: int) -> int:
        """Determine difficulty level based on problem size."""
        size = n_jobs * n_machines
        for i, threshold in enumerate(FSSP_DIFFICULTY_THRESHOLDS):
            if size <= threshold:
                return i
        return len(FSSP_DIFFICULTY_THRESHOLDS)

    def _write_instance_file(self, inst: Dict, output_path: Path) -> None:
        """Write single FSSP instance to EoH format file."""
        with open(output_path, 'w') as f:
            f.write(f"{inst['n_jobs']} {inst['n_machines']}\n")
            for job_idx, times in enumerate(inst['tasks']):
                line = ' '.join(f"{m} {t}" for m, t in enumerate(times))
                f.write(line + '\n')

    def convert(self, output_base: Path) -> Dict[str, List[str]]:
        """Convert all FSSP files to EoH format with difficulty levels."""
        all_instances = []
        for txt_file in self.fssp_dir.glob("*.txt"):
            all_instances.extend(self.parse_flowshop_file(txt_file))

        level_files: Dict[str, List[str]] = {}
        for inst in all_instances:
            level = self._get_difficulty_level(inst['n_jobs'], inst['n_machines'])
            level_dir = output_base / f"FSSP_level_{level}"
            level_dir.mkdir(parents=True, exist_ok=True)

            level_key = f"FSSP_level_{level}"
            if level_key not in level_files:
                level_files[level_key] = []

            file_idx = len(level_files[level_key]) + 1
            output_path = level_dir / f"{file_idx}.txt"
            self._write_instance_file(inst, output_path)
            level_files[level_key].append(str(output_path))

        return level_files


class TSPConverter:
    """Converts TSPLIB format to EoH numpy array format."""

    def __init__(self, tsp_dir: Path):
        self.tsp_dir = tsp_dir

    def parse_tsp_file(self, filepath: Path) -> Optional[Dict[str, Any]]:
        """Parse TSPLIB format file."""
        with open(filepath, 'r') as f:
            content = f.read()

        dim_match = re.search(r'DIMENSION\s*:\s*(\d+)', content)
        if not dim_match:
            return None
        dimension = int(dim_match.group(1))

        coord_match = re.search(r'NODE_COORD_SECTION\s*\n([\s\S]*?)(?:EOF|$)', content)
        if not coord_match:
            return None

        coords = []
        for line in coord_match.group(1).strip().split('\n'):
            parts = line.split()
            if len(parts) >= 3:
                coords.append([float(parts[1]), float(parts[2])])

        if len(coords) != dimension:
            return None

        coordinates = np.array(coords, dtype=np.float32)
        distances = np.linalg.norm(
            coordinates[:, np.newaxis] - coordinates, axis=2
        ).astype(np.float32)

        return {
            'name': filepath.stem,
            'dimension': dimension,
            'coordinates': coordinates,
            'distances': distances
        }

    def _get_difficulty_level(self, dimension: int) -> int:
        """Determine difficulty level based on city count."""
        for i, threshold in enumerate(TSP_DIFFICULTY_THRESHOLDS):
            if dimension <= threshold:
                return i
        return len(TSP_DIFFICULTY_THRESHOLDS)

    def convert_to_files(self, output_dir: Path) -> Dict[str, int]:
        """Convert TSP files one by one to avoid memory accumulation."""
        output_dir.mkdir(parents=True, exist_ok=True)
        level_counts: Dict[str, int] = {}

        for tsp_file in sorted(self.tsp_dir.glob("*.tsp")):
            inst = self.parse_tsp_file(tsp_file)
            if inst is None:
                continue
            if inst['dimension'] > TSP_MAX_DIMENSION:
                continue

            level = self._get_difficulty_level(inst['dimension'])
            level_key = f"TSP_level_{level}"
            level_dir = output_dir / level_key
            level_dir.mkdir(parents=True, exist_ok=True)

            if level_key not in level_counts:
                level_counts[level_key] = 0
            level_counts[level_key] += 1

            # Save each instance individually
            out_file = level_dir / f"{inst['name']}.pkl"
            with open(out_file, 'wb') as f:
                pickle.dump((inst['coordinates'], inst['distances']), f)

            # Clear memory
            del inst

        return level_counts


def main() -> None:
    """Main entry point for benchmark conversion."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Convert BPP
    print("Converting BPP...")
    bpp_converter = BPPConverter(BENCHMARK_ROOT / "BPP")
    bpp_data = bpp_converter.convert()
    with open(OUTPUT_DIR / "bpp_benchmark.pkl", 'wb') as f:
        pickle.dump(bpp_data, f)
    _print_summary("BPP", bpp_data)

    # Convert FSSP
    print("\nConverting FSSP...")
    fssp_converter = FSSPConverter(BENCHMARK_ROOT / "FSSP")
    fssp_files = fssp_converter.convert(OUTPUT_DIR)
    _print_summary("FSSP", fssp_files)

    # Convert TSP (one by one to avoid memory issues)
    print("\nConverting TSP...")
    tsp_dir = BENCHMARK_ROOT / "TSP" / "tsplib95-master" / "archives" / "problems" / "tsp"
    tsp_converter = TSPConverter(tsp_dir)
    tsp_counts = tsp_converter.convert_to_files(OUTPUT_DIR / "TSP")
    _print_summary("TSP", {k: [None] * v for k, v in tsp_counts.items()})

    print(f"\nOutput saved to: {OUTPUT_DIR}")


def _print_summary(name: str, data: Dict) -> None:
    """Print conversion summary for a problem type."""
    print(f"  {name} difficulty levels:")
    for level, instances in sorted(data.items()):
        count = len(instances)
        print(f"    {level}: {count} instances")


if __name__ == "__main__":
    main()
