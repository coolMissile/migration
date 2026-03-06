#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Online Bin Packing Problem implementation with progressive learning support."""

import pickle
import sys
import types
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from progressive_eoh.cfg import BENCHMARK_ROOT
from progressive_eoh.prompts.bpp_prompts import BPPPrompts
from progressive_eoh.problems.base import ProgressiveProblem


class BPPProblem(ProgressiveProblem):
    """Online Bin Packing Problem with difficulty-stratified instances.

    Standard difficulty levels (eval_mode="curriculum"):
        - easy: num_items <= 200
        - mid: 201 <= num_items <= 350
        - hard: num_items > 350

    Relaxed difficulty levels (eval_mode="hard_only"):
        - easy: num_items <= 150 (20 instances)
        - hard: num_items >= 250 (first 20 instances)
        - mid: remaining instances
    """

    def __init__(self, **kwargs):
        self._prompts = BPPPrompts()
        super().__init__(**kwargs)

    @property
    def prompts(self) -> BPPPrompts:
        return self._prompts

    def _load_instances(self) -> None:
        """Load BPP instances from pickle file and categorize by difficulty."""
        bpp_path = BENCHMARK_ROOT / "zzh.pkl"

        with open(bpp_path, "rb") as f:
            raw_data = pickle.load(f)

        if self.eval_mode == "hard_only":
            self._load_instances_relaxed(raw_data)
        else:
            self._load_instances_standard(raw_data)

    def _load_instances_standard(self, raw_data: Dict) -> None:
        """Load instances with standard difficulty criteria."""
        for level_key, instances in raw_data.items():
            for inst_key, inst_data in instances.items():
                instance = {
                    "name": f"{level_key}_{inst_key}",
                    "capacity": inst_data["capacity"],
                    "num_items": inst_data["num_items"],
                    "items": inst_data["items"],
                }
                self.instances_all.append(instance)

                # Categorize by difficulty
                difficulty = self._get_difficulty_standard(inst_data["num_items"])
                self.instances_by_difficulty[difficulty].append(instance)

    def _load_instances_relaxed(self, raw_data: Dict) -> None:
        """Load instances with relaxed hard criteria for hard-only evaluation."""
        hard_count = 0
        for level_key, instances in raw_data.items():
            for inst_key, inst_data in instances.items():
                instance = {
                    "name": f"{level_key}_{inst_key}",
                    "capacity": inst_data["capacity"],
                    "num_items": inst_data["num_items"],
                    "items": inst_data["items"],
                }
                self.instances_all.append(instance)

                # Relaxed criteria: 20 easy, 20 hard, rest mid
                num_items = inst_data["num_items"]
                if num_items <= 150:
                    difficulty = "easy"
                elif num_items >= 250 and hard_count < 20:
                    difficulty = "hard"
                    hard_count += 1
                else:
                    difficulty = "mid"

                self.instances_by_difficulty[difficulty].append(instance)

    def _get_difficulty_standard(self, num_items: int) -> str:
        """Map item count to difficulty level (standard criteria)."""
        if num_items <= 200:
            return "easy"
        elif num_items <= 350:
            return "mid"
        else:
            return "hard"

    def _evaluate_on_instances(
        self,
        code_string: str,
        instances: List[Dict],
    ) -> Optional[float]:
        """Evaluate bin packing heuristic on instances."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # Create module from code
                heuristic_module = types.ModuleType("heuristic_module")
                exec(code_string, heuristic_module.__dict__)
                sys.modules[heuristic_module.__name__] = heuristic_module

                # Evaluate on instances
                fitness_values = []
                for inst in instances:
                    num_bins = self._run_binpack(inst, heuristic_module)
                    lb = self._compute_lower_bound(inst)
                    if lb > 0:
                        fitness = (num_bins - lb) / lb
                        fitness_values.append(fitness)

                if not fitness_values:
                    return None

                return float(np.mean(fitness_values))

        except Exception:
            return None

    def _run_binpack(self, instance: Dict, alg: Any) -> int:
        """Run online bin packing with given heuristic."""
        capacity = instance["capacity"]
        items = np.array(instance["items"])
        num_items = instance["num_items"]

        # Initialize bins
        bins = np.array([capacity] * num_items, dtype=np.float64)

        for item in items:
            # Find valid bins
            valid_indices = np.nonzero((bins - item) >= 0)[0]

            # Score bins using heuristic
            priorities = alg.score(item, bins[valid_indices])

            # Place in best bin
            best_bin = valid_indices[np.argmax(priorities)]
            bins[best_bin] -= item

        # Count used bins
        num_bins_used = np.sum(bins != capacity)
        return int(num_bins_used)

    def _compute_lower_bound(self, instance: Dict) -> float:
        """Compute lower bound for bin packing instance."""
        total_size = sum(instance["items"])
        capacity = instance["capacity"]
        return np.ceil(total_size / capacity)




def generate_weibull_dataset_formatted(
    filename="weibull_data.pkl",
    num_instances=5,      # 生成多少个实例
    num_items=5000,       # 每个实例包含多少物品
    capacity=100,         # 箱子容量
    seed=2024             # 随机种子
):
    """
    使用用户指定的 Weibull(3) * 45 逻辑生成数据，
    并保存为指定的嵌套字典格式。
    """
    
    # 设置随机种子
    np.random.seed(seed)
    
    # 1. 定义最外层字典
    # 对应读取代码中的 raw_data
    raw_data = {}
    
    # 定义 level_key (对应读取代码中的 level_key)
    # 你可以根据需要修改这个名字，例如 "weibull_shape3_scale45"
    level_key = "weibull_dataset"
    raw_data[level_key] = {}
    
    print(f"开始生成数据: {num_instances} 个实例...")
    print(f"分布逻辑: np.random.weibull(3) * 45 (Capacity={capacity})")

    for i in range(num_instances):
        # --- 使用你提供的生成逻辑 ---
        
        # Generate random samples from Weibull(45, 3) distribution logic provided
        # 注意：np.random.weibull(a) 中 a 是形状参数(shape)
        # 这里 shape=3, 然后乘以 45 (scale)
        samples = np.random.weibull(3, num_items) * 45

        # Clip the samples at the specified limit (1 to capacity)
        samples = np.clip(samples, 1, capacity)

        # Round the item sizes to the nearest integer and convert to int
        items_array = np.round(samples).astype(int)
        
        # 转换为 Python List 以便序列化
        items_list = items_array.tolist()
        
        # ---------------------------

        # 2. 构建 inst_data 字典 (对应读取代码中的 inst_data)
        inst_data = {
            "capacity": capacity,
            "num_items": num_items,
            "items": items_list
        }
        
        # 3. 放入 instances 字典 (对应读取代码中的 inst_key)
        inst_key = f"instance_{i}"
        raw_data[level_key][inst_key] = inst_data

    # 4. 保存为 .pkl 文件
    with open(filename, 'wb') as f:
        pickle.dump(raw_data, f)
    
    print(f"成功保存文件至: {filename}")
    return raw_data

if __name__ == "__main__":
    pkl_filename = BENCHMARK_ROOT / "zzh.pkl"
    generate_weibull_dataset_formatted(
        filename=pkl_filename,
        num_instances=5,   # 通常测试集是 5 个实例
        num_items=10000,
        capacity=500,
        seed=2024
    )
    # print("\n--- 验证读取逻辑 ---")
    Problem = BPPProblem()
    code =  "def score(item, bins_remain_cap):\n    threshold = sum(bins_remain_cap) / len(bins_remain_cap) * 0.75  # Dynamic threshold for bin utilization\n    priority = []\n    \n    for i in range(len(bins_remain_cap)):\n        if bins_remain_cap[i] >= item:\n            utilization = threshold - bins_remain_cap[i] + item  # Utilization score based on threshold\n            priority.append(utilization)\n        else:\n            priority.append(float('-inf'))\n    \n    # Sort bins based on the computed priority score in descending order\n    sorted_priority = sorted(range(len(priority)), key=lambda k: priority[k], reverse=True)\n    return priority"
    instances_all = Problem.get_eval_instances()
    x = Problem.evaluate_full(code)
    print(x)
    # with open(pkl_filename, 'rb') as f:
    #     loaded_data = pickle.load(f)
    
    # instances_all = []
    
    # for level_key, instances in loaded_data.items():
    #     for inst_key, inst_data in instances.items():
    #         instance = {
    #             "name": f"{level_key}_{inst_key}",
    #             "capacity": inst_data["capacity"],
    #             "num_items": inst_data["num_items"],
    #             "items": inst_data["items"], # 这里通常很大，打印时注意
    #         }
    #         instances_all.append(instance)
            
    #         # 打印第一个实例的信息看看对不对
    #         if len(instances_all) == 1:
    #             print(f"成功读取第一个实例: {instance['name']}")
    #             print(f"Capacity: {instance['capacity']}")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   
    #             print(f"Num Items: {instance['num_items']}")
    #             print(f"前10个物品尺寸: {instance['items'][:10]}")

    # print(f"总共加载了 {len(instances_all)} 个实例。")




