import json
import numpy as np
import subprocess
import os
import tempfile
from scipy.spatial.distance import pdist, squareform
from tsp_gls import TSPGLSProblem
import sys

# ================= 配置区域 =================
# LKH 可执行文件路径 (请根据你的实际路径修改)
# 如果 LKH 在当前目录下，直接写 "./LKH" (Mac/Linux) 或 "LKH.exe" (Windows)
LKH_PATH = "/Users/hao/research/code/LKH-3.0.13/LKH" 
NUM_INSTANCES = 10
# 输出文件夹
OUTPUT_DIR = "/Users/hao/research/code/migration/fixed_instances"
import warnings
import types
# 需要生成的规模列表
TARGET_SIZES = [200, 500, 1000, 2000]
# ===========================================

def generate_coordinates(n_cities):
    """生成 0-10000 范围内的随机坐标 (EUC_2D)"""
    return np.random.rand(n_cities, 2) * 10000

def compute_distance_matrix(coords):
    """
    计算完全的欧几里得距离矩阵。
    """
    dist_array = pdist(coords, metric='euclidean')
    dist_matrix = squareform(dist_array)
    return dist_matrix.tolist()

def solve_with_lkh(coords):
    """
    生成临时文件调用 LKH 求解，并解析最优解(Optimal Cost)。
    """
    n_cities = len(coords)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        tsp_file = os.path.join(temp_dir, "problem.tsp")
        par_file = os.path.join(temp_dir, "problem.par")
        tour_file = os.path.join(temp_dir, "problem.tour")
        
        # 1. 创建 .tsp 文件 (TSPLIB 格式)
        with open(tsp_file, 'w') as f:
            f.write(f"NAME: TSP{n_cities}\n")
            f.write("TYPE: TSP\n")
            f.write(f"DIMENSION: {n_cities}\n")
            f.write("EDGE_WEIGHT_TYPE: EUC_2D\n")
            f.write("NODE_COORD_SECTION\n")
            for i, (x, y) in enumerate(coords):
                f.write(f"{i+1} {x:.4f} {y:.4f}\n")
            f.write("EOF\n")
            
        # 2. 创建 .par 文件 (LKH 参数)
        with open(par_file, 'w') as f:
            f.write(f"PROBLEM_FILE = {tsp_file}\n")
            f.write(f"TOUR_FILE = {tour_file}\n")
            f.write("RUNS = 1\n")        # 运行次数
            f.write("PRECISION = 100\n") # 坐标精度
            f.write("TRACE_LEVEL = 0\n") 

        # 3. 调用 LKH
        if not os.path.exists(LKH_PATH):
            raise FileNotFoundError(f"LKH solver not found at: {LKH_PATH}")
            
        try:
            result = subprocess.run([LKH_PATH, par_file], capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as e:
            print(f"LKH Execution Error: {e.stderr}")
            return None

        # 4. 解析输出获取 Cost (修正版)
        optimal_cost = None
        for line in result.stdout.split('\n'):
            # LKH 输出示例可能是: "Cost.min = 106730, Cost.avg = 106730"
            if "Cost.min" in line:
                parts = line.split('=')
                if len(parts) > 1:
                    # 取第一个等号后面的部分: " 106730, Cost.avg "
                    val_part = parts[1].strip()
                    # 如果有逗号，取逗号前面的数字
                    if ',' in val_part:
                        val_part = val_part.split(',')[0]
                    
                    try:
                        optimal_cost = float(val_part.strip())
                        break
                    except ValueError:
                        print(f"Warning: Could not parse cost from line: {line}")
                        continue
        
        return optimal_cost


def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    for n in TARGET_SIZES:
        filename = f"TSP{n}.json"
        print(f"--- Processing {filename} ({NUM_INSTANCES} instances) ---")
        
        instance_list = [] # 用于存放当前规模的所有 instance
        
        for i in range(NUM_INSTANCES):
            print(f"  [Size {n}] Generating instance {i+1}/{NUM_INSTANCES}...")
            
            # 1. 生成坐标
            coords = generate_coordinates(n)
            
            # 2. 调用 LKH 求解
            optimal = solve_with_lkh(coords)
            
            if optimal is None:
                print(f"    WARNING: Solver failed for instance {i+1}, skipping.")
                continue

            # 3. 计算距离矩阵
            # 注意：TSP2000 算矩阵比较慢且占内存
            distances = compute_distance_matrix(coords)

            # 4. 构造对象
            inst_obj = {
                "name": f"TSP{n}_Random_{i}", # 给每个instance唯一名字
                "n_cities": n,
                "distance_type": "EUC_2D",
                "optimal": optimal,
                "coordinates": coords.tolist(),
                "distances": distances
            }
            instance_list.append(inst_obj)

        # 5. 全部生成完后，一次性写入 JSON
        output_path = os.path.join(OUTPUT_DIR, filename)
        print(f"  Saving {len(instance_list)} instances to {output_path}...")
        
        with open(output_path, 'w') as f:
            json.dump(instance_list, f) # 不缩进以节省空间

    print("\nAll instances generated successfully!")



class TSPGLS_k(TSPGLSProblem):
    def __init__(self):
        super().__init__()

    def _load_fixed_instances(self):
        """
        Load fixed instances from JSON files (e.g., TSP200.json).
        The data is loaded into self.instances with keys 'TSP200', 'TSP500', etc.
        """
        # 定义需要加载的规模列表
        target_sizes = [200, 500,1000, 2000]

        for size in target_sizes:
            dataset_key = f"TSP{size}"
            filename = f"/{dataset_key}.json"
            path = OUTPUT_DIR + filename

            if not os.path.exists(path):
                print(f"WARNING: File {path} not found. Skipping {dataset_key}.")
                continue
            
            # 初始化字典 Key
            self.instances[dataset_key] = []
            
            print(f"Loading {dataset_key} from {filename}...")

            try:
                with open(path, 'r') as f:
                    raw_instances = json.load(f)
            except Exception as e:
                print(f"ERROR: Failed to parse {filename}: {e}")
                continue
            
            for inst in raw_instances:
                # 1. 坐标转 numpy (float32节省内存)
                coords = np.array(inst["coordinates"], dtype=np.float32)
                
                # 2. 距离矩阵转 numpy
                # 生成脚本已经计算了完整的矩阵，这里直接读取
                distances = np.array(inst["distances"], dtype=np.float32)
                
                processed = {
                    "name": inst["name"],
                    "n_cities": inst["n_cities"],
                    "coordinates": coords,
                    "distances": distances,
                    "optimal": inst.get("optimal"),  # 最优解 Cost
                    "distance_type": inst.get("distance_type", "EUC_2D"),
                }
                
                self.instances[dataset_key].append(processed)
            
            print(f"  -> Successfully loaded {len(self.instances[dataset_key])} instances for {dataset_key}")
    def evaluate_all_hard(self, code_string: str,json_file_name=None):
        """Evaluate on ALL hard instances (no sampling)."""
        # try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            heuristic_module = types.ModuleType("heuristic_module")
            exec(code_string, heuristic_module.__dict__)
            sys.modules[heuristic_module.__name__] = heuristic_module
            
            gaps = []
            for inst in self.instances[json_file_name]:
                gap = self._solve_instance(inst, heuristic_module)
                for i in range(3):
                    tmp = self._solve_instance(inst, heuristic_module)
                    if tmp > gap:
                        gap = tmp
                if gap < float('inf'):
                    gaps.append(gap)
            
            if not gaps:
                return None
            
            return float(np.mean(gaps))
        # except Exception as e:
        #     print(f"Evaluation error: {e}")
        #     return None
        

DEFAULT_HEURISTIC = '''
import numpy as np
def update_edge_distance(edge_distance: np.ndarray, local_opt_tour: np.ndarray, edge_n_used: np.ndarray) -> np.ndarray:\n    \"\"\"\n    Design a novel algorithm to update the distance matrix.\n\n    Args:\n    edge_distance: A matrix of the distance.\n    local_opt_tour: An array of the local optimal tour of IDs.\n    edge_n_used: A matrix of the number of each edge used during permutation.\n\n    Return:\n    updated_edge_distance: A matrix of the updated distance.\n    \"\"\"\n    updated_edge_distance = edge_distance.copy()\n    perturbation_factor = 0.05  # Stochastic perturbation factor\n\n    for i in range(len(local_opt_tour) - 1):\n        edge = (local_opt_tour[i], local_opt_tour[i + 1])\n        updated_edge_distance[edge] *= 1.1  # Increase distance of used edges\n\n    # Apply a random perturbation to all edges\n    random_adjustment = np.random.uniform(-perturbation_factor, perturbation_factor, edge_distance.shape)\n    updated_edge_distance += random_adjustment\n    \n    # Ensure no distances become negative\n    updated_edge_distance = np.clip(updated_edge_distance, a_min=0, a_max=None)\n\n    return updated_edge_distance\n\n
'''


tsp = TSPGLS_k()
# print(tsp.instances.keys())
x = tsp.evaluate_all_hard(DEFAULT_HEURISTIC, json_file_name="TSP2000")
print(x)